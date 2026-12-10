"""Prompted sentiment classification: shared generation, zero/few-shot grids and summaries.

The scoring, prompting, demonstration selection and seeded folds preserve the
original experiment protocol. Commands are dispatched by ``python run.py prompt``.
"""

ZERO_SHOT_HELP = """Zero-shot sentiment classification over instruction, formatting and decoding grids.
Generated-answer accuracy and immediate answer-token probability accuracy are
recorded separately. Seeded folds partition the official IMDb training split;
they do not constitute an independent test after prompt selection.
"""
FEW_SHOT_HELP = """Few-shot sentiment classification with controlled demonstrations.
Compare demonstrations per class, example order and random/hard/easy selection.
Demonstrations are sampled only from the other folds. Hard/easy selection needs
zero-shot prediction files from those folds (or explicit reused demonstrations).
"""
MERGE_HELP = """Merge disjoint prediction spans into complete folds.
Review IDs must exactly cover each fold with no duplicates, and few-shot
spans must have identical demonstrations. Rebuild summaries after merging.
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
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from src import ROOT
RESULTS_DIR = ROOT / ".local" / "runs" / "prompting" / "summaries"
PREDICTIONS_DIR = ROOT / ".local" / "runs" / "prompting"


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
INSTRS = ["pick", "letter", "keywords"]
INSTR_TEXT = {
    "pick": "Pick a correct option.",
    "letter": "Answer with one letter.",
    "keywords": ("First write the keywords from the review that make you think of a specific answer "
                 "(\"Keywords: ...\"), then pick a correct option (\"Answer: A\" or \"Answer: B\")."),
}

ROLE_TEXT = "You are a bot that classifies the sentiment of movie reviews."

# IMDb labels: 0 = negative, 1 = positive. The mcq options list Positive first, as in TASK1.md.
MCQ_LETTER_TO_LABEL = {"A": 1, "B": 0}


# ---------------------------------------------------------------------------------------------------------------------
# Seeded evaluation partitions; comparisons require matching example IDs
# ---------------------------------------------------------------------------------------------------------------------

def cross_validation_split(pairs, k, seed=0):
    """Seeded shuffle and k-way partition, preserving the original prompt-study IDs."""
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

def sampling_tag(sampling):
    """'greedy', or e.g. 't1-p0.9-k50' for {"temperature": 1, "top_p": 0.9, "top_k": 50}."""
    if not sampling:
        return "greedy"
    return f"t{sampling['temperature']:g}-p{sampling['top_p']:g}-k{sampling['top_k']}"


def config_name(framing, role, quotes, sep="space", instr="pick", sampling="greedy"):
    name = f"{framing}_role-{role}_quotes-{quotes}"
    if sep != "space":
        name += f"_sep-{sep}"
    if instr != "pick":
        name += f"_instr-{instr}"
    if sampling != "greedy":
        name += f"_sample-{sampling}"
    return name


def parse_config_name(name):
    """(framing, role, quotes, sep, instr, sampling) from a configuration name."""
    parts = name.split("_")
    extra = dict(part.split("-", 1) for part in parts[3:])
    return (parts[0], parts[1].removeprefix("role-"), parts[2].removeprefix("quotes-"),
            extra.get("sep", "space"), extra.get("instr", "pick"), extra.get("sample", "greedy"))


def build_messages(review, framing, role, quotes, sep="space", instr="pick"):
    mark = QUOTE_MARKS[quotes]
    shown = f"{mark}{review}{mark}"
    review_line = f"Review:{SEP_TEXT[sep]}{shown}"
    if framing == "direct":
        user = f"Classify this movie review as positive or negative.\n\n{review_line}\n\nAnswer:"
    elif framing == "mcq":
        user = (
            f"What is the sentiment of this movie review? {INSTR_TEXT[instr]}\n\n"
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


def parse_answer(text, framing, instr="pick"):
    """Label named by the generated text, or -1 when it names none."""
    t = text.strip()
    if framing == "mcq" and instr == "keywords":
        # keywords first, then "Answer: <letter>": the keywords may contain anything, so read only the stated answer
        stated = re.findall(r"answer\W{0,6}([AB])\b", t, flags=re.IGNORECASE)
        if stated:
            return MCQ_LETTER_TO_LABEL[stated[-1].upper()]
        rest = re.split(r"answer", t, flags=re.IGNORECASE)
        return parse_answer(rest[-1], framing) if len(rest) > 1 else -1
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
    def generate_batch(self, batch_ids, framing, sampling=None):
        """Greedy answers, or sampled ones when sampling = {"temperature", "top_p", "top_k"}. Every sampling setting
        is passed explicitly: Qwen3.5 ships no generation_config.json, so anything left out falls back to the
        transformers defaults (e.g. top_k=50)."""
        padded = self.tokenizer.pad({"input_ids": batch_ids}, padding=True, return_tensors="pt")
        input_ids = padded["input_ids"].to(self.device)
        attention_mask = padded["attention_mask"].to(self.device)
        decoding = dict(do_sample=True, **sampling) if sampling else dict(do_sample=False)
        out = self.model.generate(
            input_ids,
            attention_mask=attention_mask,
            **decoding,
            max_new_tokens=self.max_new_tokens,
            num_beams=1,
            pad_token_id=self.tokenizer.pad_token_id,
            output_logits=True,
            return_dict_in_generate=True,
        )
        texts = self.tokenizer.batch_decode(out.sequences[:, input_ids.shape[-1]:], skip_special_tokens=True)
        # first generated position: compare the answer tokens of the two labels. Raw logits, not the scores after
        # top-k / top-p filtering, which would set the tokens outside the kept set to -inf
        logp = torch.log_softmax(out.logits[0].float(), dim=-1)
        toks = self.label_tokens[framing]
        lp_pos = torch.logsumexp(logp[:, toks[1]], dim=-1)
        lp_neg = torch.logsumexp(logp[:, toks[0]], dim=-1)
        return texts, lp_pos.tolist(), lp_neg.tolist()


# ---------------------------------------------------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------------------------------------------------

def run_config(gen, texts, labels, fold_ids, framing, role, quotes, out_dir, batch_size, limit=None, sep="space",
               instr="pick", sampling=None, seed=0):
    tag = sampling_tag(sampling)
    name = config_name(framing, role, quotes, sep, instr, tag)
    rows = []
    for fold, ids in fold_ids.items():
        path = out_dir / f"{name}_fold-{fold}.jsonl"
        if path.exists() and limit is None:
            print(f"skip {path.name} (exists)")
            continue
        ids = ids[:limit] if limit else ids
        prompts = {i: gen.prompt_ids(build_messages(texts[i], framing, role, quotes, sep, instr)) for i in ids}
        # longest first, so that padding is small and an out-of-memory error shows up at once
        order = sorted(ids, key=lambda i: -len(prompts[i]))
        results = {}
        set_seed(seed + fold)  # sampled answers are reproducible for a given batch size
        start_time = time.time()
        for s in tqdm(range(0, len(order), batch_size), desc=f"{name} fold {fold}"):
            chunk = order[s:s + batch_size]
            gen_texts, lp_pos, lp_neg = gen.generate_batch([prompts[i] for i in chunk], framing, sampling)
            for i, t, p, n in zip(chunk, gen_texts, lp_pos, lp_neg):
                results[i] = {
                    "id": i,
                    "label": int(labels[i]),
                    "generated_string": t,
                    "predicted_label": parse_answer(t, framing, instr),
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
        rows.append(score(name, framing, role, quotes, fold, [results[i] for i in ids], seconds, sep=sep,
                          instr=instr, sampling=tag))
        print(json.dumps(rows[-1]))
    return rows


def score(name, framing, role, quotes, fold, results, seconds=None, sep="space", instr="pick", sampling="greedy"):
    gold = [r["label"] for r in results]
    pred = [r["predicted_label"] for r in results]
    lp = [r["logprob_label"] for r in results]
    return {
        "config": name, "framing": framing, "role": role, "quotes": quotes, "sep": sep, "instr": instr, "sampling": sampling,
        "fold": fold,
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


def summarise_zero_shot(model_name, out_dir):
    """Rebuild the per-fold and summary CSVs from every saved prediction file. Configurations already in the per-fold
    CSV but with no prediction files here (e.g. scored on another machine) keep their rows."""
    rows = []
    for path in sorted(out_dir.glob("*_fold-*.jsonl")):
        name, fold = path.stem.rsplit("_fold-", 1)
        framing, role, quotes, sep, instr, sampling = parse_config_name(name)
        results = [json.loads(line) for line in open(path)]
        rows.append(score(name, framing, role, quotes, int(fold), results, sep=sep, instr=instr, sampling=sampling))
    if not rows:
        return None
    folds = pd.DataFrame(rows).drop(columns="seconds")
    res = RESULTS_DIR
    res.mkdir(parents=True, exist_ok=True)
    old_path = res / f"zero-shot_{model_name}_folds.csv"
    if old_path.exists():
        old = pd.read_csv(old_path)
        old = old[~old["config"].isin(folds["config"])]
        if "instr" not in old.columns:
            old.insert(old.columns.get_loc("sep") + 1, "instr", "pick")
        if "sampling" not in old.columns:
            old.insert(old.columns.get_loc("instr") + 1, "sampling", "greedy")
        folds = pd.concat([old, folds], ignore_index=True)
    folds = folds.sort_values(["config", "fold"])
    folds.to_csv(res / f"zero-shot_{model_name}_folds.csv", index=False)
    metrics = ["accuracy", "macro_f1", "invalid_rate", "predicted_positive_rate",
               "logprob_accuracy", "logprob_macro_f1", "agreement_generated_logprob"]
    keys = ["config", "framing", "role", "quotes", "sep", "instr", "sampling"]
    summary = folds.groupby(keys)[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.insert(0, "folds", folds.groupby(keys).size())
    summary = summary.reset_index().sort_values("accuracy_mean", ascending=False)
    summary.to_csv(res / f"zero-shot_{model_name}_summary.csv", index=False)
    return summary


def zero_shot_main(argv=None):
    p = argparse.ArgumentParser(description=ZERO_SHOT_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_name", default="qwen3.5-0.8b", choices=list(MODELS))
    p.add_argument("--framing", nargs="+", default=FRAMINGS, choices=FRAMINGS)
    p.add_argument("--role", nargs="+", default=ROLES, choices=ROLES)
    p.add_argument("--quotes", nargs="+", default=QUOTES, choices=ALL_QUOTES)
    p.add_argument("--sep", nargs="+", default=["space"], choices=SEPS, help="what follows 'Review:'")
    p.add_argument("--instr", nargs="+", default=["pick"], choices=INSTRS,
                   help="mcq instruction: 'Pick a correct option.', 'Answer with one letter.' or keywords first")
    p.add_argument("--sample", action="store_true", help="sample the answers over the grid below instead of greedy")
    p.add_argument("--temperature", nargs="+", type=float, default=[1.0])
    p.add_argument("--top_p", nargs="+", type=float, default=[], help="top-p values, each run with top-k off")
    p.add_argument("--top_k", nargs="+", type=int, default=[], help="top-k values, each run with top-p off")
    p.add_argument("--seed", type=int, default=0, help="sampling seed; fold k uses seed + k")
    p.add_argument("--shard", nargs=2, type=int, default=(0, 1), metavar=("I", "N"),
                   help="run only every N-th (configuration, fold) job starting at job I, e.g. one GPU each")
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
    p.add_argument("--output_path", default=str(PREDICTIONS_DIR / "zero-shot"))
    p.add_argument("--summarise_only", action="store_true")
    args = p.parse_args(argv)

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
        # either top-p or top-k, never both: top_k=0 and top_p=1 switch the other one off
        truncations = [(p_, 0) for p_ in args.top_p] + [(1.0, k) for k in args.top_k] or [(1.0, 0)]
        samplings = [None] if not args.sample else [
            {"temperature": t, "top_p": p_, "top_k": k}
            for t, (p_, k) in itertools.product(args.temperature, truncations)]
        jobs = [
            (framing, role, quotes, sep, instr, sampling, fold)
            for framing, role, quotes, sep, instr, sampling in itertools.product(
                args.framing, args.role, args.quotes, args.sep, args.instr, samplings)
            if framing == "mcq" or instr == "pick"  # the instruction choice exists for multiple choice only
            for fold in fold_ids
        ]
        shard, n_shards = args.shard
        for framing, role, quotes, sep, instr, sampling, fold in jobs[shard::n_shards]:
            run_config(gen, texts, labels, {fold: fold_ids[fold]}, framing, role, quotes, out_dir, args.batch_size,
                       args.limit, sep=sep, instr=instr, sampling=sampling, seed=args.seed)

    if args.limit is None and (args.summarise_only or args.shard[1] == 1):  # shards: --summarise_only afterwards
        summary = summarise_zero_shot(tag, out_dir)
        if summary is not None:
            with pd.option_context("display.width", 200, "display.max_columns", 20):
                print(summary[["config", "folds", "accuracy_mean", "accuracy_std", "macro_f1_mean",
                               "invalid_rate_mean", "logprob_accuracy_mean"]].to_string(index=False))

# Few-shot demonstrations and experiments


KS = [1, 2]
ORDERS = ["random", "pos-first"]
ALL_ORDERS = ORDERS + ["neg-first"]
SELECTIONS = ["random", "hard"]               # default grid
ALL_SELECTIONS = ["random", "hard", "easy"]
EASY_SHARE = 0.1

ANSWERS = {
    "direct": {1: "Positive", 0: "Negative"},
    "mcq": {1: "A. Positive", 0: "B. Negative"},
}


def few_shot_name(framing, k, order, selection, demo_seed=0):
    name = f"{framing}_k-{k}_order-{order}_sel-{selection}"
    return name + f"_seed-{demo_seed}" if demo_seed else name


def parse_few_shot_name(name):
    """(framing, k, order, selection, demo_seed) from a configuration name."""
    parts = name.split("_")
    extra = dict(part.split("-", 1) for part in parts[4:])
    return (parts[0], int(parts[1].removeprefix("k-")), parts[2].removeprefix("order-"),
            parts[3].removeprefix("sel-"), int(extra.get("seed", 0)))


# ---------------------------------------------------------------------------------------------------------------------
# Demonstrations
# ---------------------------------------------------------------------------------------------------------------------

def zero_shot_mistakes(zero_shot_dir, zero_shot_config, folds):
    """Ids of the reviews in the given folds that the zero-shot prompt got wrong (including unparseable answers)."""
    wrong = set()
    for f in folds:
        path = zero_shot_dir / f"{zero_shot_config}_fold-{f}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path} is needed for hard demonstrations; run `python run.py prompt zero-shot` first")
        for line in open(path):
            r = json.loads(line)
            if r["predicted_label"] != r["label"]:
                wrong.add(r["id"])
    return wrong


def zero_shot_confident(zero_shot_dir, zero_shot_config, folds, labels, pool, share=EASY_SHARE):
    """Ids in pool that the zero-shot prompt got right with the highest probability of the true option: for each
    class, the top `share` of its correct answers. The share is per class because the model is less certain about
    negative reviews (it leans towards A / Positive), so one threshold would leave almost no negative ones."""
    p_true = {}
    for f in folds:
        path = zero_shot_dir / f"{zero_shot_config}_fold-{f}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path} is needed for easy demonstrations; run `python run.py prompt zero-shot` first")
        for line in open(path):
            r = json.loads(line)
            if r["id"] in pool and r["predicted_label"] == r["label"]:
                margin = r["logprob_positive"] - r["logprob_negative"]
                p_true[r["id"]] = 1 / (1 + np.exp(-margin if r["label"] == 1 else margin))
    easy = set()
    for c in (1, 0):
        ranked = sorted((i for i in p_true if labels[i] == c), key=lambda i: (-p_true[i], i))
        easy.update(ranked[:max(2, int(np.ceil(share * len(ranked))))])
    return easy


def draw_demos(pool, labels, seed):
    """Two review ids per class, in a fixed random order: {1: [p1, p2], 0: [n1, n2]}."""
    rng = random.Random(seed)
    return {c: rng.sample(sorted(i for i in pool if labels[i] == c), 2) for c in (1, 0)}


def reused_demos(folds_csv, framing, selection, demo_seed, fold, labels):
    """The demonstrations of an earlier run, {1: [p1, p2], 0: [n1, n2]}, read from its 2-per-class positives-first row."""
    df = pd.read_csv(folds_csv)
    row = df[(df.framing == framing) & (df.k == 2) & (df.order == "pos-first") & (df.selection == selection)
             & (df.demo_seed == demo_seed) & (df.fold == fold)]
    if len(row) != 1:
        raise ValueError(f"{folds_csv}: no unique 2-per-class pos-first row for {framing} {selection} seed {demo_seed} "
                         f"fold {fold}")
    ids = [int(x) for x in str(row.demo_ids.iloc[0]).split()]
    demos = {1: ids[:2], 0: ids[2:]}
    assert all(labels[i] == c for c, v in demos.items() for i in v), (ids, [labels[i] for i in ids])
    return demos


def arrange(demos, k, order, seed):
    """The first k demonstrations of each class, in the given order; a list of review ids."""
    pos, neg = demos[1][:k], demos[0][:k]
    if order == "pos-first":
        return pos + neg
    if order == "neg-first":
        return neg + pos
    ids = pos + neg
    random.Random(seed).shuffle(ids)
    return ids


def few_shot_messages(query, demo_ids, texts, labels, framing, role, quotes):
    messages = []
    system = build_messages("", framing, role, quotes)[:-1]  # the system message, if the role is used
    messages.extend(system)
    for i in demo_ids:
        messages.append(build_messages(texts[i], framing, role, quotes)[-1])
        messages.append({"role": "assistant", "content": ANSWERS[framing][int(labels[i])]})
    messages.append(build_messages(query, framing, role, quotes)[-1])
    return messages


# ---------------------------------------------------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------------------------------------------------

def run_fold(gen, texts, labels, ids, demo_ids, framing, role, quotes, batch_size, desc):
    prompts = {i: gen.prompt_ids(few_shot_messages(texts[i], demo_ids, texts, labels, framing, role, quotes))
               for i in ids}
    order = sorted(ids, key=lambda i: -len(prompts[i]))  # longest first: small padding, early out-of-memory
    results = {}
    for s in tqdm(range(0, len(order), batch_size), desc=desc):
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
    return [results[i] for i in ids]


def meta_path(path):
    """Demonstrations of one run, next to its predictions (one file per run, so parallel processes never clash)."""
    return path.with_name(path.stem + "_demos.json")


def summarise_few_shot(tag, out_dir):
    """Rebuild the per-fold and summary CSVs from every saved prediction file. Configurations already in the per-fold
    CSV but with no prediction files here (e.g. scored on another machine) keep their rows."""
    rows = []
    for path in sorted(out_dir.glob("*_fold-*.jsonl")):
        name, fold = path.stem.rsplit("_fold-", 1)
        framing, k, order, selection, demo_seed = parse_few_shot_name(name)
        results = [json.loads(line) for line in open(path)]
        row = score(name, framing, None, None, int(fold), results)
        meta = json.loads(meta_path(path).read_text()) if meta_path(path).exists() else {}
        row.update(
            k=k, order=order, selection=selection, demo_seed=demo_seed,
            role=meta.get("role"), quotes=meta.get("quotes"),
            demo_ids=" ".join(map(str, meta.get("demo_ids", []))),
            mean_prompt_tokens=float(np.mean([r["prompt_tokens"] for r in results])),
        )
        rows.append(row)
    if not rows:
        return None
    cols = ["config", "framing", "k", "order", "selection", "demo_seed", "role", "quotes", "fold", "n", "accuracy",
            "macro_f1", "invalid_rate", "predicted_positive_rate", "logprob_accuracy", "logprob_macro_f1",
            "agreement_generated_logprob", "mean_prompt_tokens", "demo_ids"]
    folds = pd.DataFrame(rows)[cols]
    res = RESULTS_DIR
    res.mkdir(parents=True, exist_ok=True)
    old_path = res / f"few-shot_{tag}_folds.csv"
    if old_path.exists():
        old = pd.read_csv(old_path, dtype={"demo_ids": str})
        if "demo_seed" not in old.columns:
            old.insert(old.columns.get_loc("selection") + 1, "demo_seed", 0)
        old = old[~old["config"].isin(set(folds["config"]))]
        folds = pd.concat([folds, old[cols]], ignore_index=True)
    folds = folds.sort_values(["config", "fold"])
    folds.to_csv(old_path, index=False)
    keys = ["config", "framing", "k", "order", "selection", "demo_seed"]
    metrics = ["accuracy", "macro_f1", "invalid_rate", "predicted_positive_rate", "logprob_accuracy",
               "logprob_macro_f1", "agreement_generated_logprob", "mean_prompt_tokens"]
    summary = folds.groupby(keys)[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.insert(0, "folds", folds.groupby(keys).size())
    summary = summary.reset_index().sort_values("accuracy_mean", ascending=False)
    summary.to_csv(res / f"few-shot_{tag}_summary.csv", index=False)
    return summary


def few_shot_main(argv=None):
    p = argparse.ArgumentParser(description=FEW_SHOT_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_name", default="qwen3.5-0.8b", choices=list(MODELS))
    p.add_argument("--framing", nargs="+", default=FRAMINGS, choices=FRAMINGS)
    p.add_argument("--k", nargs="+", type=int, default=KS, choices=KS)
    p.add_argument("--order", nargs="+", default=ORDERS, choices=ALL_ORDERS)
    p.add_argument("--selection", nargs="+", default=SELECTIONS, choices=ALL_SELECTIONS)
    p.add_argument("--direct_role", default="bot", choices=["none", "bot"])
    p.add_argument("--direct_quotes", default="none", choices=["none", "triple"])
    p.add_argument("--mcq_role", default="none", choices=["none", "bot"])
    p.add_argument("--mcq_quotes", default="triple", choices=["none", "triple"])
    p.add_argument("--max_demo_words", type=int, default=200)
    p.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    p.add_argument("--k_folds", type=int, default=5)
    p.add_argument("--split_seed", type=int, default=0)
    p.add_argument("--demo_seed", type=int, default=0)
    p.add_argument("--reuse_demos", default=None, metavar="FOLDS_CSV",
                   help="take the demonstrations from an earlier run's per-fold CSV (its 2-per-class, positives-first row "
                        "of the same framing, selection, demo seed and fold) instead of drawing them; needed when the "
                        "zero-shot predictions that picked the hard / easy demonstrations are not available")
    p.add_argument("--fraction", type=float, default=1.0, help="score only this (shuffled) share of each fold")
    p.add_argument("--span", nargs=2, type=float, default=None, metavar=("START", "END"),
                   help="score ids[START*n:END*n] of each fold instead, e.g. 0.5 1 for the second half")
    p.add_argument("--zero_shot_fraction", type=float, default=None,
                   help="which zero-shot run supplies the hard demonstrations (default: --fraction)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument("--limit", type=int, default=None, help="score only the first N reviews of each fold; saves nothing")
    p.add_argument("--show_prompt", action="store_true", help="print the first prompt of every configuration")
    p.add_argument("--summarise_only", action="store_true")
    args = p.parse_args(argv)

    def tag_for(fraction):
        return run_tag(args.model_name, 0.0, fraction)

    start, end = args.span if args.span else (0.0, args.fraction)
    tag = run_tag(args.model_name, start, end)
    out_dir = PREDICTIONS_DIR / "few-shot" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    setting = {"direct": (args.direct_role, args.direct_quotes), "mcq": (args.mcq_role, args.mcq_quotes)}

    if not args.summarise_only:
        data = load_dataset("stanfordnlp/imdb", split="train")
        texts = [clean(t) for t in data["text"]]
        labels = np.array(data["label"])
        all_folds = cross_validation_split(list(zip(texts, labels)), k=args.k_folds, seed=args.split_seed)
        short = {i for i, t in enumerate(texts) if len(t.split()) <= args.max_demo_words}
        # hard demonstrations: keep the same zero-shot run for every span of a fold, so its demonstrations match
        zs_dir = PREDICTIONS_DIR / "zero-shot" / tag_for(args.zero_shot_fraction or end)

        gen = Generation(args.model_name, device=args.device, max_new_tokens=args.max_new_tokens)
        for fold in args.folds:
            ids = fold_span(all_folds[fold], start, end)
            ids = ids[:args.limit] if args.limit else ids
            train_folds = [f for f in range(args.k_folds) if f != fold]
            train_ids = set(itertools.chain.from_iterable(all_folds[f] for f in train_folds))
            assert not train_ids & set(ids)

            for framing in args.framing:
                role, quotes = setting[framing]
                pools = {"random": train_ids & short}
                if args.reuse_demos:
                    pass
                elif "hard" in args.selection:
                    wrong = zero_shot_mistakes(zs_dir, config_name(framing, role, quotes), train_folds)
                    pools["hard"] = wrong & train_ids & short
                if "easy" in args.selection and not args.reuse_demos:
                    pools["easy"] = zero_shot_confident(zs_dir, config_name(framing, role, quotes), train_folds,
                                                        labels, train_ids & short)
                for selection in args.selection:
                    # the random draw does not depend on the framing; the hard one does (its pool does)
                    if args.reuse_demos:
                        demos = reused_demos(args.reuse_demos, framing, selection, args.demo_seed, fold, labels)
                    else:
                        demos = draw_demos(pools[selection], labels, seed=args.demo_seed * 1000 + fold)
                    for k, order in itertools.product(args.k, args.order):
                        name = few_shot_name(framing, k, order, selection, args.demo_seed)
                        path = out_dir / f"{name}_fold-{fold}.jsonl"
                        if path.exists() and args.limit is None:
                            print(f"skip {path.name} (exists)")
                            continue
                        demo_ids = arrange(demos, k, order, seed=args.demo_seed * 1000 + fold)
                        if args.show_prompt:
                            print(gen.tokenizer.decode(gen.prompt_ids(
                                few_shot_messages(texts[ids[0]], demo_ids, texts, labels, framing, role, quotes))))
                        t0 = time.time()
                        results = run_fold(gen, texts, labels, ids, demo_ids, framing, role, quotes,
                                           args.batch_size, desc=f"{name} fold {fold}")
                        row = score(name, framing, role, quotes, fold, results, time.time() - t0)
                        pool_size = len(pools[selection]) if selection in pools else None
                        row.update(pool_size=pool_size, demo_ids=demo_ids,
                                   demo_labels=[int(labels[i]) for i in demo_ids])
                        print(json.dumps(row))
                        if args.limit is None:
                            meta_path(path).write_text(json.dumps(
                                {"role": role, "quotes": quotes, "demo_ids": demo_ids,
                                 "pool_size": pool_size}, indent=1))
                            with open(path, "w") as f:
                                for r in results:
                                    f.write(json.dumps(r) + "\n")

    if args.limit is None:
        summary = summarise_few_shot(tag, out_dir)
        if summary is not None:
            print(summary[["config", "folds", "accuracy_mean", "accuracy_std", "invalid_rate_mean",
                           "logprob_accuracy_mean", "mean_prompt_tokens_mean"]].to_string(index=False))

# Recombine independently evaluated spans


def merge_main(argv=None):
    p = argparse.ArgumentParser(description=MERGE_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kind", required=True, choices=["zero-shot", "few-shot"])
    p.add_argument("--model_name", default="qwen3.5-0.8b")
    p.add_argument("--parts", nargs="+", required=True, help="run tags after <model>_, e.g. frac-0.5 span-0.5-1")
    args = p.parse_args(argv)

    base = PREDICTIONS_DIR / args.kind
    parts = [base / f"{args.model_name}_{t}" for t in args.parts]
    out_dir = base / args.model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_dataset("stanfordnlp/imdb", split="train")
    folds = cross_validation_split(list(zip(data["text"], data["label"])), k=5, seed=0)

    names = sorted(set.intersection(*[{f.name for f in d.glob("*_fold-*.jsonl")} for d in parts]))
    missing = sorted(set.union(*[{f.name for f in d.glob("*_fold-*.jsonl")} for d in parts]) - set(names))
    if missing:
        print(f"not in every part, skipped: {missing}")
    for name in names:
        fold = int(Path(name).stem.rsplit("_fold-", 1)[1])
        rows = [line for d in parts for line in open(d / name)]
        ids = [json.loads(r)["id"] for r in rows]
        assert len(ids) == len(set(ids)), f"{name}: a review appears twice"
        assert set(ids) == set(folds[fold]), f"{name}: the parts do not cover fold {fold} exactly"
        if args.kind == "few-shot":
            demos = [json.loads((d / name.replace(".jsonl", "_demos.json")).read_text()) for d in parts]
            assert all(x["demo_ids"] == demos[0]["demo_ids"] for x in demos), f"{name}: demonstrations differ"
            (out_dir / name.replace(".jsonl", "_demos.json")).write_text(json.dumps(demos[0], indent=1))
        (out_dir / name).write_text("".join(rows))
    print(f"merged {len(names)} files into {out_dir}")

    if args.kind == "zero-shot":
        summary = summarise_zero_shot(args.model_name, out_dir)
    else:
        summary = summarise_few_shot(args.model_name, out_dir)
    print(summary[["config", "folds", "accuracy_mean", "accuracy_std", "invalid_rate_mean"]].to_string(index=False))
