"""Zero-shot prompt grid for IMDb sentiment, scored with 5-fold cross-validation.

Adapted from part3/utils/generate.py. Every prompt is one combination of three independent choices:

    framing   direct  "Classify this movie review as positive or negative." -> the model writes the label
              mcq     multiple-choice question with options A. Positive / B. Negative -> the model writes a letter
    role      none    no system message
              bot     system message "You are a bot that classifies the sentiment of movie reviews."
    quotes    none    Review: <text>
              triple  Review: \"\"\"<text>\"\"\"
              single  Review: "<text>"                  (not in the default grid; --quotes single)
    sep       space   "Review: <text>"
              newline "Review:\\n<text>"                (not in the default grid; --sep newline)

so the default grid has 2 x 2 x 2 = 8 configurations (quotes none/triple, sep space). Configurations with the
newline separator get a "_sep-newline" suffix; the space separator has none, so older outputs keep their names. Zero-shot prompting trains nothing, so the folds only partition
the 25,000 training reviews into the same five validation sets as Parts 1 and 2 (cross_validation_split, k=5,
seed 0); the spread over folds is the experimental uncertainty.

Each review is answered by greedy decoding (do_sample=False). Two predictions are stored:
    generated  the label parsed from the generated text (-1 when it names no label; counted as wrong)
    logprob    the label whose answer token has the higher probability at the first generated position
               (max over "Positive"/"positive" etc. for direct, "A"/"B" for mcq); always valid

Usage (from the repository root):
    python part3/utils/prompt_grid.py --model_name qwen3.5-0.8b                     # the full grid, all folds
    python part3/utils/prompt_grid.py --framing mcq --role bot --limit 32 --folds 0 # a quick check
    python part3/utils/prompt_grid.py --fraction 0.5                                # a shuffled half, same folds
    python part3/utils/prompt_grid.py --span 0.5 1                                  # the other half
    python part3/utils/merge_spans.py --kind zero-shot --parts frac-0.5 span-0.5-1  # the two halves -> full folds
    python part3/utils/prompt_grid.py --summarise_only                              # rebuild the CSVs

Outputs:
    part3/predictions/zero-shot/<model>/<config>_fold-<k>.jsonl   one line per review
    part3/results/zero-shot_<model>_folds.csv                      one row per configuration and fold
    part3/results/zero-shot_<model>_summary.csv                    mean and std over folds per configuration
"""

import argparse
import itertools
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]


def run_tag(model_name, start=0.0, end=1.0):
    """Output name for scoring ids[start*n:end*n] of every fold: the model name for whole folds,
    <model>_frac-<end> for a first share, <model>_span-<start>-<end> otherwise."""
    if (start, end) == (0.0, 1.0):
        return model_name
    if start == 0.0:
        return f"{model_name}_frac-{end:g}"
    return f"{model_name}_span-{start:g}-{end:g}"


def fold_span(ids, start, end):
    n = len(ids)
    return ids[round(n * start):round(n * end)]

MODELS = {
    "qwen3.5-0.8b": "Qwen/Qwen3.5-0.8B",
    "qwen3.5-2b": "Qwen/Qwen3.5-2B",
    "qwen3.5-4b": "Qwen/Qwen3.5-4B",
}

FRAMINGS = ["direct", "mcq"]
ROLES = ["none", "bot"]
QUOTES = ["none", "triple"]            # default grid
ALL_QUOTES = ["none", "triple", "single"]
SEPS = ["space", "newline"]
QUOTE_MARKS = {"none": "", "triple": '"""', "single": '"'}
SEP_TEXT = {"space": " ", "newline": "\n"}

ROLE_TEXT = "You are a bot that classifies the sentiment of movie reviews."

# IMDb labels: 0 = negative, 1 = positive. The mcq options list Positive first, as in TASK1.md.
MCQ_LETTER_TO_LABEL = {"A": 1, "B": 0}


# ---------------------------------------------------------------------------------------------------------------------
# Data: the same folds as Parts 1 and 2
# ---------------------------------------------------------------------------------------------------------------------

def cross_validation_split(pairs, k, seed=0):
    """Same shuffling and splitting as part1/experiment.py: cross_validation_split, so the folds are identical."""
    random.seed(seed)
    pairs = list(pairs)
    ids = list(range(len(pairs)))
    random.shuffle(ids)
    ids_parts = np.array_split(np.array(ids, dtype=object), k)
    return {i: [int(j) for j in ids_parts[i]] for i in range(k)}


def clean(text):
    # IMDb reviews contain HTML line breaks; show them to the model as plain line breaks
    return text.replace("<br />", "\n").replace("<br/>", "\n").strip()


# ---------------------------------------------------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------------------------------------------------

def config_name(framing, role, quotes, sep="space"):
    name = f"{framing}_role-{role}_quotes-{quotes}"
    return name if sep == "space" else f"{name}_sep-{sep}"


def parse_config_name(name):
    """(framing, role, quotes, sep) from a configuration name."""
    parts = name.split("_")
    sep = parts[3].removeprefix("sep-") if len(parts) > 3 else "space"
    return parts[0], parts[1].removeprefix("role-"), parts[2].removeprefix("quotes-"), sep


def build_messages(review, framing, role, quotes, sep="space"):
    mark = QUOTE_MARKS[quotes]
    shown = f"{mark}{review}{mark}"
    review_line = f"Review:{SEP_TEXT[sep]}{shown}"
    if framing == "direct":
        user = f"Classify this movie review as positive or negative.\n\n{review_line}\n\nAnswer:"
    elif framing == "mcq":
        user = (
            "What is the sentiment of this movie review? Pick a correct option.\n\n"
            f"{review_line}\n\n"
            "Options:\nA. Positive\nB. Negative\n\nAnswer:"
        )
    else:
        raise ValueError(framing)
    messages = []
    if role == "bot":
        messages.append({"role": "system", "content": ROLE_TEXT})
    messages.append({"role": "user", "content": user})
    return messages


def parse_answer(text, framing):
    """Label named by the generated text, or -1 when it names none."""
    t = text.strip()
    if framing == "mcq":
        m = re.match(r"^[\s\*\(\[\"']*(?:option\s+|answer:?\s*)?([AB])\b", t, flags=re.IGNORECASE)
        if m:
            return MCQ_LETTER_TO_LABEL[m.group(1).upper()]
        # an explanation first (larger models), ending with e.g. "Answer: **A. Positive**": take the last stated option
        stated = re.findall(r"\b([AB])\.\s*\**\s*(?:positive|negative)\b|answer\W{0,6}([AB])\b", t, flags=re.IGNORECASE)
        if stated:
            letter = next(x for x in stated[-1] if x)
            return MCQ_LETTER_TO_LABEL[letter.upper()]
    # direct framing, or an mcq answer that spells the option out: take the label word that appears first
    low = t.lower()
    pos, neg = low.find("positive"), low.find("negative")
    if pos == -1 and neg == -1:
        return -1
    if neg == -1 or (pos != -1 and pos < neg):
        return 1
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------------------------------

class Generation:
    def __init__(self, model_name, device, max_new_tokens=16, use_bf16=True):
        mid = MODELS[model_name]
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(mid)
        kwargs = {"dtype": torch.bfloat16} if use_bf16 and device.startswith("cuda") else {}
        self.model = AutoModelForCausalLM.from_pretrained(mid, **kwargs).to(device).eval()
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # left padding for batched generation with a decoder-only model
        self.tokenizer.padding_side = "left"
        self.label_tokens = {
            "direct": {1: self._first_tokens(["Positive", "positive", " Positive", " positive", "POSITIVE"]),
                       0: self._first_tokens(["Negative", "negative", " Negative", " negative", "NEGATIVE"])},
            "mcq": {1: self._first_tokens(["A", " A"]), 0: self._first_tokens(["B", " B"])},
        }

    def _first_tokens(self, words):
        return sorted({self.tokenizer.encode(w, add_special_tokens=False)[0] for w in words})

    def prompt_ids(self, messages):
        ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, enable_thinking=False
        )
        if isinstance(ids, dict) or hasattr(ids, "keys"):
            ids = ids["input_ids"]
        if len(ids) > 0 and isinstance(ids[0], list):
            ids = ids[0]
        return list(ids)

    @torch.inference_mode()
    def generate_batch(self, batch_ids, framing):
        padded = self.tokenizer.pad({"input_ids": batch_ids}, padding=True, return_tensors="pt")
        input_ids = padded["input_ids"].to(self.device)
        attention_mask = padded["attention_mask"].to(self.device)
        out = self.model.generate(
            input_ids,
            attention_mask=attention_mask,
            do_sample=False,
            max_new_tokens=self.max_new_tokens,
            num_beams=1,
            pad_token_id=self.tokenizer.pad_token_id,
            output_scores=True,
            return_dict_in_generate=True,
        )
        texts = self.tokenizer.batch_decode(out.sequences[:, input_ids.shape[-1]:], skip_special_tokens=True)
        # first generated position: compare the answer tokens of the two labels
        logp = torch.log_softmax(out.scores[0].float(), dim=-1)
        toks = self.label_tokens[framing]
        lp_pos = torch.logsumexp(logp[:, toks[1]], dim=-1)
        lp_neg = torch.logsumexp(logp[:, toks[0]], dim=-1)
        return texts, lp_pos.tolist(), lp_neg.tolist()


# ---------------------------------------------------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------------------------------------------------

def run_config(gen, texts, labels, fold_ids, framing, role, quotes, out_dir, batch_size, limit=None, sep="space"):
    name = config_name(framing, role, quotes, sep)
    rows = []
    for fold, ids in fold_ids.items():
        path = out_dir / f"{name}_fold-{fold}.jsonl"
        if path.exists() and limit is None:
            print(f"skip {path.name} (exists)")
            continue
        ids = ids[:limit] if limit else ids
        prompts = {i: gen.prompt_ids(build_messages(texts[i], framing, role, quotes, sep)) for i in ids}
        # longest first, so that padding is small and an out-of-memory error shows up at once
        order = sorted(ids, key=lambda i: -len(prompts[i]))
        results = {}
        start_time = time.time()
        for s in tqdm(range(0, len(order), batch_size), desc=f"{name} fold {fold}"):
            chunk = order[s:s + batch_size]
            gen_texts, lp_pos, lp_neg = gen.generate_batch([prompts[i] for i in chunk], framing)
            for i, t, p, n in zip(chunk, gen_texts, lp_pos, lp_neg):
                results[i] = {
                    "id": i,
                    "label": int(labels[i]),
                    "generated_string": t,
                    "predicted_label": parse_answer(t, framing),
                    "logprob_positive": p,
                    "logprob_negative": n,
                    "logprob_label": int(p > n),
                    "prompt_tokens": len(prompts[i]),
                }
        seconds = time.time() - start_time
        if limit is None:
            with open(path, "w") as f:
                for i in ids:
                    f.write(json.dumps(results[i]) + "\n")
        rows.append(score(name, framing, role, quotes, fold, [results[i] for i in ids], seconds, sep=sep))
        print(json.dumps(rows[-1]))
    return rows


def score(name, framing, role, quotes, fold, results, seconds=None, sep="space"):
    gold = [r["label"] for r in results]
    pred = [r["predicted_label"] for r in results]
    lp = [r["logprob_label"] for r in results]
    return {
        "config": name, "framing": framing, "role": role, "quotes": quotes, "sep": sep, "fold": fold,
        "n": len(results),
        "accuracy": accuracy_score(gold, pred),
        "macro_f1": f1_score(gold, pred, average="macro", labels=[0, 1]),
        "invalid_rate": float(np.mean([p == -1 for p in pred])),
        "predicted_positive_rate": float(np.mean([p == 1 for p in pred])),
        "logprob_accuracy": accuracy_score(gold, lp),
        "logprob_macro_f1": f1_score(gold, lp, average="macro"),
        "agreement_generated_logprob": float(np.mean([p == q for p, q in zip(pred, lp)])),
        "seconds": seconds,
    }


def summarise(model_name, out_dir):
    """Rebuild the per-fold and summary CSVs from every saved prediction file."""
    rows = []
    for path in sorted(out_dir.glob("*_fold-*.jsonl")):
        name, fold = path.stem.rsplit("_fold-", 1)
        framing, role, quotes, sep = parse_config_name(name)
        results = [json.loads(line) for line in open(path)]
        rows.append(score(name, framing, role, quotes, int(fold), results, sep=sep))
    if not rows:
        return None
    folds = pd.DataFrame(rows).drop(columns="seconds").sort_values(["config", "fold"])
    res = ROOT / "part3" / "results"
    res.mkdir(parents=True, exist_ok=True)
    folds.to_csv(res / f"zero-shot_{model_name}_folds.csv", index=False)
    metrics = ["accuracy", "macro_f1", "invalid_rate", "predicted_positive_rate",
               "logprob_accuracy", "logprob_macro_f1", "agreement_generated_logprob"]
    keys = ["config", "framing", "role", "quotes", "sep"]
    summary = folds.groupby(keys)[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.insert(0, "folds", folds.groupby(keys).size())
    summary = summary.reset_index().sort_values("accuracy_mean", ascending=False)
    summary.to_csv(res / f"zero-shot_{model_name}_summary.csv", index=False)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_name", default="qwen3.5-0.8b", choices=list(MODELS))
    p.add_argument("--framing", nargs="+", default=FRAMINGS, choices=FRAMINGS)
    p.add_argument("--role", nargs="+", default=ROLES, choices=ROLES)
    p.add_argument("--quotes", nargs="+", default=QUOTES, choices=ALL_QUOTES)
    p.add_argument("--sep", nargs="+", default=["space"], choices=SEPS, help="what follows 'Review:'")
    p.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--split_seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument("--limit", type=int, default=None, help="score only the first N reviews of each fold; saves nothing")
    p.add_argument("--fraction", type=float, default=1.0,
                   help="score only this share of each fold (its first ids, which cross_validation_split has "
                        "shuffled), e.g. 0.5 for a random half of the training data; saved under <model>_frac-<f>")
    p.add_argument("--span", nargs=2, type=float, default=None, metavar=("START", "END"),
                   help="score ids[START*n:END*n] of each fold instead (e.g. 0.5 1 for the second half); "
                        "saved under <model>_span-<START>-<END>")
    p.add_argument("--output_path", default=str(ROOT / "part3" / "predictions" / "zero-shot"))
    p.add_argument("--summarise_only", action="store_true")
    args = p.parse_args()

    start, end = args.span if args.span else (0.0, args.fraction)
    tag = run_tag(args.model_name, start, end)
    out_dir = Path(args.output_path) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.summarise_only:
        data = load_dataset("stanfordnlp/imdb", split="train")
        texts = [clean(t) for t in data["text"]]
        labels = np.array(data["label"])
        all_folds = cross_validation_split(list(zip(texts, labels)), k=args.k, seed=args.split_seed)
        fold_ids = {f: fold_span(all_folds[f], start, end) for f in args.folds}

        gen = Generation(args.model_name, device=args.device, max_new_tokens=args.max_new_tokens)
        for framing, role, quotes, sep in itertools.product(args.framing, args.role, args.quotes, args.sep):
            run_config(gen, texts, labels, fold_ids, framing, role, quotes, out_dir, args.batch_size, args.limit,
                       sep=sep)

    if args.limit is None:
        summary = summarise(tag, out_dir)
        if summary is not None:
            with pd.option_context("display.width", 200, "display.max_columns", 20):
                print(summary[["config", "folds", "accuracy_mean", "accuracy_std", "macro_f1_mean",
                               "invalid_rate_mean", "logprob_accuracy_mean"]].to_string(index=False))
