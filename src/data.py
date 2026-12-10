"""Shared dataset loading and deterministic classical-model folds.

Adaptation keeps its own audited inner/outer split protocol in finetuning;
different studies must not silently share a newly changed split.
"""
import random
import numpy as np
from datasets import load_dataset
DATASET = "stanfordnlp/imdb"

def cross_validation_split(size, folds, seed):
    """The tutorial's Python-random shuffle, including its training-row order."""
    indices = list(range(size))
    random.Random(seed).shuffle(indices)
    parts = np.array_split(np.asarray(indices), folds)
    for fold, evaluation_ids in enumerate(parts):
        training_ids = np.concatenate([part for index, part in enumerate(parts) if index != fold])
        yield fold, training_ids, evaluation_ids


def load_train_split():
    data = load_dataset(DATASET, split="train")
    return list(data["text"]), np.asarray(data["label"])


