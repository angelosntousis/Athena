"""Time Part 1's final logistic regressions on CPU, for Task 3's resource comparison.

Runs part1/project.py's own cross_validate on split seed 0 (the folds Part 3 uses) for the given final configs
and records its per-fold train_time (feature extraction + fitting) and predict_time (5,000 reviews).
The accuracies double as a check that the saved Part 1 predictions reproduce.

Usage (from the repository root):
    python part3/task3/time_part1.py                      # lr_bigrams_nb and lr_bow
Output: part3/results/task3/part1_cpu_timing.json
"""

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "part1"))
import project  # noqa: E402

OUT = ROOT / "part3" / "results" / "task3" / "part1_cpu_timing.json"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("configs", nargs="*", default=["lr_bigrams_nb", "lr_bow"])
    args = p.parse_args()

    texts, labels = project.load_train_split()
    out = json.loads(OUT.read_text()) if OUT.exists() else {}  # keep configs timed in earlier runs
    out["machine"] = {"cpu": platform.processor(), "logical_cores": os.cpu_count()}
    for name in args.configs:
        sweep = yaml.safe_load(open(ROOT / "part1" / "configs" / "final" / f"{name}.yaml"))
        values = {k: v["value"] if "value" in v else v["values"] for k, v in sweep["parameters"].items()}
        values.update(split_seeds=[0], save_models=False)
        _, records, _ = project.cross_validate(values, texts, labels, log=lambda r: print(json.dumps(r), flush=True))
        out[name] = records
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
