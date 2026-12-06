"""Summarize completed fold runs without treating partial CV as complete."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for f in args.runs.glob("*/result.json"):
        r = json.loads(f.read_text())
        if r["pilot"]:
            continue
        rows.append(
            {
                "model": r["model"],
                "method": r["method"],
                "fold": r["fold"],
                "baseline_accuracy": r["baseline"]["accuracy"],
                "adapted_accuracy": r["adapted"]["accuracy"],
                "accuracy_gain": r["adapted"]["accuracy"] - r["baseline"]["accuracy"],
                "macro_f1": r["adapted"]["macro_f1"],
                "train_seconds": r["training"]["seconds"],
                "peak_allocated_gib": r["training"]["peak_allocated_gib"],
                "outer_n": r["adapted"]["n"],
                "updates": r["training"]["updates"],
            }
        )
    if not rows:
        raise RuntimeError("No completed main runs")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "folds.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Task 2 results",
        "",
        "All values below use constrained A/B scoring and the same truncation for baseline and adaptation.",
        "",
        "| Model | Method | Folds | Accuracy mean ± fold SD | Paired accuracy gain | Macro F1 |",
        "|---|---|---|---|---|---|",
    ]
    for model, method in sorted({(r["model"], r["method"]) for r in rows}):
        subset = [r for r in rows if (r["model"], r["method"]) == (model, method)]
        complete = len(subset) == 5 and {r["fold"] for r in subset} == set(range(5)) and all(
            r["outer_n"] == 5000 for r in subset
        )
        acc = [r["adapted_accuracy"] for r in subset]
        sd = f"{100 * stdev(acc):.2f}" if len(acc) > 1 else "NA"
        lines.append(
            f"| {model} | {method} | {len(subset)}/5 {'complete' if complete else 'INCOMPLETE'} | "
            f"{100 * mean(acc):.2f}% ± {sd} pp | {100 * mean(r['accuracy_gain'] for r in subset):+.2f} pp | "
            f"{mean(r['macro_f1'] for r in subset):.4f} |"
        )
    lines.extend(["", "| Model | Method | Training seconds/fold | Peak training memory (GiB) |",
                  "|---|---|---:|---:|"])
    for model, method in sorted({(r["model"], r["method"]) for r in rows}):
        part = [r for r in rows if (r["model"], r["method"]) == (model, method)]
        lines.append(f"| {model} | {method} | {mean(r['train_seconds'] for r in part):.1f} | {max(r['peak_allocated_gib'] for r in part):.2f} |")
    status_path = args.runs / "ablation_status.json"
    if status_path.exists():
        status = json.loads(status_path.read_text())
        lines.extend(["", "## Exploratory hyperparameter trials", "", f"Status: {status['status']}.",
                      "These use one inner validation split, 32 updates, and one seed. They do not select the reported CV settings.", "",
                      "| Rank | Learning rate | Inner macro F1 | Train seconds | Peak GiB |", "|---|---|---|---|---|"])
        for path in sorted((args.runs / "ablations").glob("*/result.json")):
            trial = json.loads(path.read_text())
            lines.append(f"| {trial['rank']} | {trial['lr']} | {trial['adapted']['macro_f1']:.4f} | {trial['training']['seconds']:.1f} | {trial['training']['peak_allocated_gib']:.2f} |")
    lines.extend(
        [
            "",
            "Fold SD is descriptive: training sets overlap, so the five folds are not five independent replications.",
            "Task 1's prompt was selected on these training-fold data. Treat these as internal comparisons, not untouched-test estimates.",
            "Task 1's free-generation numbers use a different scoring/truncation procedure and are not directly interchangeable.",
            "Two model sizes support a size comparison, not a fitted scaling law. Short fixed-update runs do not establish convergence.",
        ]
    )
    (args.output / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
