"""Few-shot prompt grid for IMDb sentiment, scored with 5-fold cross-validation.

Builds on part3/utils/prompt_grid.py (same folds, prompts, model wrapper, answer parsing and metrics). Every
configuration is one combination of four independent choices:

    framing    direct | mcq          as in the zero-shot grid
    k          1 | 2                 demonstrations per class (2 or 4 in total)
    order      random | pos-first      pos-first = all positive demonstrations, then all negative ones
               neg-first             (not in the default grid; --order neg-first) all negative ones, then all positive
    selection  random | hard         hard = reviews the zero-shot prompt of the same framing got wrong
               easy                  (not in the default grid; --selection easy) reviews the zero-shot prompt got
                                     right and was most certain about: per class, the EASY_SHARE of correct answers
                                     with the highest probability of the true option (A vs B or Positive vs Negative)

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
    - all orders arrange the same demonstrations;
    - random demonstrations are the same for both framings.
The draw depends on the fold, so the spread over folds includes the effect of which demonstrations were drawn.
--demo_seed s draws another set (seed s * 1000 + fold); s > 0 adds a "_seed-<s>" suffix to the configuration name.

Hard and easy demonstrations need the zero-shot predictions on the training folds, from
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
            raise FileNotFoundError(f"{path} is needed for hard demonstrations; run prompt_grid.py first")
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
            raise FileNotFoundError(f"{path} is needed for easy demonstrations; run prompt_grid.py first")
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


def summarise(tag, out_dir):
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
    res = ROOT / "part3" / "results"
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
        summary = summarise(tag, out_dir)
        if summary is not None:
            print(summary[["config", "folds", "accuracy_mean", "accuracy_std", "invalid_rate_mean",
                           "logprob_accuracy_mean", "mean_prompt_tokens_mean"]].to_string(index=False))
