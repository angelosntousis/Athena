"""Few-shot prompt grid for IMDb sentiment, scored with 5-fold cross-validation.

Builds on part3/utils/prompt_grid.py (same folds, prompts, model wrapper, answer parsing and metrics). Every
configuration is one combination of four independent choices:

    framing    direct | mcq          as in the zero-shot grid
    k          1 | 2                 demonstrations per class (2 or 4 in total)
    order      random | pos-first      pos-first = all positive demonstrations, then all negative ones
    selection  random | hard         hard = reviews the zero-shot prompt of the same framing got wrong

so the grid has 2 x 2 x 2 x 2 = 16 configurations. The role and quotes are held at the best zero-shot setting of
each framing (on the shuffled half): direct without quotes and with the role, mcq with triple quotes and without the
role; --direct_role etc. change them.

Demonstrations come only from the training part of each fold (the four other folds), never from the reviews being
scored, and only from reviews of at most --max_demo_words words, to keep prompts short. Each demonstration is a
user turn (the same prompt as the query) followed by an assistant turn with the answer ("Positive"/"Negative" for
direct, "A. Positive"/"B. Negative" for mcq); the query comes last.

To isolate each choice:
    - for every fold, 2 reviews per class are drawn once per selection; k = 1 uses the first of each, so the k = 2
      demonstrations contain the k = 1 ones;
    - both orders arrange the same demonstrations;
    - random demonstrations are the same for both framings.
The draw depends on the fold, so the spread over folds includes the effect of which demonstrations were drawn.

Hard demonstrations need the zero-shot predictions on the training folds, from
    python part3/utils/prompt_grid.py --fraction <f>
(only the reviews scored there can be hard demonstrations; with --fraction 0.5 that is half of each training fold).

Usage (from the repository root):
    python part3/utils/few_shot_grid.py --fraction 0.5                       # the full grid on the shuffled half
    python part3/utils/few_shot_grid.py --framing mcq --k 1 --limit 16 --folds 0 --show_prompt   # a quick check
    python part3/utils/few_shot_grid.py --fraction 0.5 --summarise_only
    python part3/utils/few_shot_grid.py --span 0.5 1 --zero_shot_fraction 0.5   # the other half, same demonstrations

Outputs (<tag> is the model name, plus _frac-<f> for a fraction):
    part3/predictions/few-shot/<tag>/<config>_fold-<k>.jsonl   one line per review
    part3/results/few-shot_<tag>_folds.csv                      one row per configuration and fold (with demo ids)
    part3/results/few-shot_<tag>_summary.csv                    mean and std over folds per configuration
"""

import argparse
import itertools
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from tqdm import tqdm

from prompt_grid import (
    MODELS,
    ROOT,
    Generation,
    build_messages,
    clean,
    config_name,
    cross_validation_split,
    fold_span,
    run_tag,
    parse_answer,
    score,
)

FRAMINGS = ["direct", "mcq"]
KS = [1, 2]
ORDERS = ["random", "pos-first"]
SELECTIONS = ["random", "hard"]

ANSWERS = {
    "direct": {1: "Positive", 0: "Negative"},
    "mcq": {1: "A. Positive", 0: "B. Negative"},
}


def few_shot_name(framing, k, order, selection):
    return f"{framing}_k-{k}_order-{order}_sel-{selection}"


# ---------------------------------------------------------------------------------------------------------------------
# Demonstrations
# ---------------------------------------------------------------------------------------------------------------------

def zero_shot_mistakes(zero_shot_dir, zero_shot_config, folds):
    """Ids of the reviews in the given folds that the zero-shot prompt got wrong (including unparseable answers)."""
    wrong = set()
    for f in folds:
        path = zero_shot_dir / f"{zero_shot_config}_fold-{f}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path} is needed for hard demonstrations; run prompt_grid.py first")
        for line in open(path):
            r = json.loads(line)
            if r["predicted_label"] != r["label"]:
                wrong.add(r["id"])
    return wrong


def draw_demos(pool, labels, seed):
    """Two review ids per class, in a fixed random order: {1: [p1, p2], 0: [n1, n2]}."""
    rng = random.Random(seed)
    return {c: rng.sample(sorted(i for i in pool if labels[i] == c), 2) for c in (1, 0)}


def arrange(demos, k, order, seed):
    """The first k demonstrations of each class, in the given order; a list of review ids."""
    pos, neg = demos[1][:k], demos[0][:k]
    if order == "pos-first":
        return pos + neg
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


def summarise(tag, out_dir):
    rows = []
    for path in sorted(out_dir.glob("*_fold-*.jsonl")):
        name, fold = path.stem.rsplit("_fold-", 1)
        framing, k, order, selection = name.split("_")
        results = [json.loads(line) for line in open(path)]
        row = score(name, framing, None, None, int(fold), results)
        meta = json.loads(meta_path(path).read_text()) if meta_path(path).exists() else {}
        row.update(
            k=int(k.removeprefix("k-")), order=order.removeprefix("order-"),
            selection=selection.removeprefix("sel-"),
            role=meta.get("role"), quotes=meta.get("quotes"),
            demo_ids=" ".join(map(str, meta.get("demo_ids", []))),
            mean_prompt_tokens=float(np.mean([r["prompt_tokens"] for r in results])),
        )
        rows.append(row)
    if not rows:
        return None
    cols = ["config", "framing", "k", "order", "selection", "role", "quotes", "fold", "n", "accuracy", "macro_f1",
            "invalid_rate", "predicted_positive_rate", "logprob_accuracy", "logprob_macro_f1",
            "agreement_generated_logprob", "mean_prompt_tokens", "demo_ids"]
    folds = pd.DataFrame(rows)[cols].sort_values(["config", "fold"])
    res = ROOT / "part3" / "results"
    res.mkdir(parents=True, exist_ok=True)
    folds.to_csv(res / f"few-shot_{tag}_folds.csv", index=False)
    keys = ["config", "framing", "k", "order", "selection"]
    metrics = ["accuracy", "macro_f1", "invalid_rate", "predicted_positive_rate", "logprob_accuracy",
               "logprob_macro_f1", "agreement_generated_logprob", "mean_prompt_tokens"]
    summary = folds.groupby(keys)[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.insert(0, "folds", folds.groupby(keys).size())
    summary = summary.reset_index().sort_values("accuracy_mean", ascending=False)
    summary.to_csv(res / f"few-shot_{tag}_summary.csv", index=False)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_name", default="qwen3.5-0.8b", choices=list(MODELS))
    p.add_argument("--framing", nargs="+", default=FRAMINGS, choices=FRAMINGS)
    p.add_argument("--k", nargs="+", type=int, default=KS, choices=KS)
    p.add_argument("--order", nargs="+", default=ORDERS, choices=ORDERS)
    p.add_argument("--selection", nargs="+", default=SELECTIONS, choices=SELECTIONS)
    p.add_argument("--direct_role", default="bot", choices=["none", "bot"])
    p.add_argument("--direct_quotes", default="none", choices=["none", "triple"])
    p.add_argument("--mcq_role", default="none", choices=["none", "bot"])
    p.add_argument("--mcq_quotes", default="triple", choices=["none", "triple"])
    p.add_argument("--max_demo_words", type=int, default=200)
    p.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    p.add_argument("--k_folds", type=int, default=5)
    p.add_argument("--split_seed", type=int, default=0)
    p.add_argument("--demo_seed", type=int, default=0)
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
    args = p.parse_args()

    def tag_for(fraction):
        return run_tag(args.model_name, 0.0, fraction)

    start, end = args.span if args.span else (0.0, args.fraction)
    tag = run_tag(args.model_name, start, end)
    out_dir = ROOT / "part3" / "predictions" / "few-shot" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    setting = {"direct": (args.direct_role, args.direct_quotes), "mcq": (args.mcq_role, args.mcq_quotes)}

    if not args.summarise_only:
        data = load_dataset("stanfordnlp/imdb", split="train")
        texts = [clean(t) for t in data["text"]]
        labels = np.array(data["label"])
        all_folds = cross_validation_split(list(zip(texts, labels)), k=args.k_folds, seed=args.split_seed)
        short = {i for i, t in enumerate(texts) if len(t.split()) <= args.max_demo_words}
        # hard demonstrations: keep the same zero-shot run for every span of a fold, so its demonstrations match
        zs_dir = ROOT / "part3" / "predictions" / "zero-shot" / tag_for(args.zero_shot_fraction or end)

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
                if "hard" in args.selection:
                    wrong = zero_shot_mistakes(zs_dir, config_name(framing, role, quotes), train_folds)
                    pools["hard"] = wrong & train_ids & short
                for selection in args.selection:
                    # the random draw does not depend on the framing; the hard one does (its pool does)
                    demos = draw_demos(pools[selection], labels, seed=args.demo_seed * 1000 + fold)
                    for k, order in itertools.product(args.k, args.order):
                        name = few_shot_name(framing, k, order, selection)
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
                        row.update(pool_size=len(pools[selection]), demo_ids=demo_ids,
                                   demo_labels=[int(labels[i]) for i in demo_ids])
                        print(json.dumps(row))
                        if args.limit is None:
                            meta_path(path).write_text(json.dumps(
                                {"role": role, "quotes": quotes, "demo_ids": demo_ids,
                                 "pool_size": len(pools[selection])}, indent=1))
                            with open(path, "w") as f:
                                for r in results:
                                    f.write(json.dumps(r) + "\n")

    if args.limit is None:
        summary = summarise(tag, out_dir)
        if summary is not None:
            print(summary[["config", "folds", "accuracy_mean", "accuracy_std", "invalid_rate_mean",
                           "logprob_accuracy_mean", "mean_prompt_tokens_mean"]].to_string(index=False))
