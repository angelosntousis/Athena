"""Shared paths, test-set names and file formats for Task 4 (robustness)."""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "part3" / "data" / "task4"            # the test sets (jsonl), built by build_sets.py / paraphrase.py
PREDICTIONS = ROOT / "part3" / "predictions" / "task4"  # one folder per system, one jsonl per test set
RESULTS = ROOT / "part3" / "results" / "task4"

FOLD = 0  # every trained system is its fold-0 model; the in-domain stress tests use fold-0 held-out reviews only

# Test sets. Each line: {"id", "source_id", "text", "label", "set", "condition"}; label 1 = positive, 0 = negative.
SETS = {
    "imdb": "500 held-out IMDb reviews (fold 0), unchanged: the reference for the stress tests",
    "paraphrase": "the same 500 reviews, paraphrased by DIPPER",
    "distractors": "the same 500 reviews with off-topic sentences appended (3 conditions)",
    "ood_amazon": "Amazon product reviews, movie/TV/DVD reviews removed",
    "ood_rotten_tomatoes": "Rotten Tomatoes critic snippets: movies, but one sentence long",
}

SYSTEMS = {
    "part1-lr": "Part 1: tf-idf uni+bigrams, NB-weighted, logistic regression",
    "zs-0.8b": "Qwen3.5-0.8B zero-shot, generated answer",
    "zs-2b": "Qwen3.5-2B zero-shot, generated answer",
    "lora-0.8b": "Qwen3.5-0.8B + LoRA (Task 2, fold 0), A/B scoring",
    "lora-2b": "Qwen3.5-2B + LoRA (Task 2, fold 0), A/B scoring",
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def clean(text):
    """IMDb reviews contain HTML line breaks; every system sees plain line breaks (as in Task 1)."""
    return text.replace("<br />", "\n").replace("<br/>", "\n").strip()


def tutorial_folds(n=25_000, seed=0, k=5):
    """The course's split (part1/experiment.py, Task 1, Task 2): review ids of each fold."""
    ids = list(range(n))
    random.Random(seed).shuffle(ids)
    q, r = divmod(n, k)
    folds, start = [], 0
    for i in range(k):
        stop = start + q + (i < r)
        folds.append(ids[start:stop])
        start = stop
    return folds
