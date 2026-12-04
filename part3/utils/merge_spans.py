"""Merge prediction files scored on parts of each fold (e.g. --fraction 0.5 and --span 0.5 1) into whole folds.

For every configuration and fold present in all parts, the predictions are concatenated into
part3/predictions/<kind>/<model>/ and checked: no review twice, and together exactly the fold's reviews
(cross_validation_split, k=5, seed 0). For few-shot runs the demonstrations of the parts must be identical.
Then the per-fold and summary CSVs of the whole folds are rebuilt.

Usage (from the repository root):
    python part3/utils/merge_spans.py --kind zero-shot --parts frac-0.5 span-0.5-1
    python part3/utils/merge_spans.py --kind few-shot --parts frac-0.5 span-0.5-1
"""

import argparse
import json
from pathlib import Path

from datasets import load_dataset

import few_shot_grid
import prompt_grid
from prompt_grid import ROOT, cross_validation_split

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kind", required=True, choices=["zero-shot", "few-shot"])
    p.add_argument("--model_name", default="qwen3.5-0.8b")
    p.add_argument("--parts", nargs="+", required=True, help="run tags after <model>_, e.g. frac-0.5 span-0.5-1")
    args = p.parse_args()

    base = ROOT / "part3" / "predictions" / args.kind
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
        summary = prompt_grid.summarise(args.model_name, out_dir)
    else:
        summary = few_shot_grid.summarise(args.model_name, out_dir)
    print(summary[["config", "folds", "accuracy_mean", "accuracy_std", "invalid_rate_mean"]].to_string(index=False))
