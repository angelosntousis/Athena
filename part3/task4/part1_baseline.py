"""Part 1's best model on Task 4's test sets (CPU): the non-LLM reference.

Retrains Part 1's final tf-idf uni+bigram, NB-weighted logistic regression (part1/configs/final/lr_bigrams_nb.yaml)
on fold 0's training reviews with Part 1's own code, exactly as Part 1's cross-validation does, then predicts every
Task 4 test set that exists. As a check, its predictions on the 500 held-out IMDb reviews must reproduce the saved
Part 1 predictions (results/final_predictions/lr_tf-idf-bigrams-nb_seed-0.npz).

Usage (from the repository root):
    python -m part3.task4.part1_baseline
Output: part3/predictions/task4/part1-lr/<set>.jsonl
"""

import sys
import time

import numpy as np
import yaml

from .common import DATA, FOLD, PREDICTIONS, ROOT, SETS, read_jsonl, write_jsonl

sys.path.insert(0, str(ROOT / "part1"))
import project  # noqa: E402  (part1/project.py)

SYSTEM = "part1-lr"
CONFIG = ROOT / "part1" / "configs" / "final" / "lr_bigrams_nb.yaml"


def train():
    sweep = yaml.safe_load(CONFIG.read_text())
    values = {k: v["value"] if "value" in v else v["values"] for k, v in sweep["parameters"].items()}
    config = project.prepare_config({**values, "split_seeds": [0]})
    texts, labels = project.load_train_split()
    _, training_ids, _ = next(f for f in project.cross_validation_split(len(texts), config["folds"], 0) if f[0] == FOLD)
    tokenizer = project.get_tokenizer(*project.parse_tokenizer(config["tokenizer"]))
    encoder = project.make_encoder(config, tokenizer)
    start = time.time()
    features = encoder.fit_transform([texts[i] for i in training_ids], labels[training_ids])
    model, _ = project.fit_logistic_regression(features, labels[training_ids], config)
    print(f"Trained on {len(training_ids)} reviews in {time.time() - start:.0f} s", flush=True)
    return model, encoder


def check_against_part1(rows):
    saved = np.load(ROOT / "results" / "final_predictions" / "lr_tf-idf-bigrams-nb_seed-0.npz")
    by_id = dict(zip(saved["row_id"].tolist(), saved["prediction"].tolist()))
    agree = np.mean([by_id[int(r["id"].split("-")[1])] == r["prediction"] for r in rows])
    print(f"Agreement with Part 1's saved predictions on the held-out IMDb reviews: {agree:.4f}", flush=True)
    assert agree >= 0.998, "the retrained model does not reproduce Part 1"


def main():
    model, encoder = train()
    for name in SETS:
        src = DATA / f"{name}.jsonl"
        if not src.exists():
            print(f"{name}: no test set yet, skipped")
            continue
        rows = read_jsonl(src)
        p = project.predict_probs([r["text"] for r in rows], model, encoder)[:, 1]
        out = [{"id": r["id"], "label": r["label"], "condition": r["condition"], "prediction": int(q >= 0.5),
                "p_positive": float(q)} for r, q in zip(rows, p)]
        if name == "imdb":
            check_against_part1(out)
        write_jsonl(PREDICTIONS / SYSTEM / f"{name}.jsonl", out)
        print(f"{name}: n={len(out)} accuracy={np.mean([o['prediction'] == o['label'] for o in out]):.4f}")


if __name__ == "__main__":
    main()
