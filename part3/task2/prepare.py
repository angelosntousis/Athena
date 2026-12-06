"""CPU-only download/tokenization; run before reserving a GPU."""

import argparse
import json
import os
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoTokenizer
from .common import MODELS, answer_ids, digest, fold_ids, prompt_tokens, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--max-length", type=int, default=1024)
    args = p.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    if (args.data_dir / "manifest.json").exists():
        raise FileExistsError("Use a new data directory; prepared data are immutable")
    api = HfApi()
    dataset_revision = api.dataset_info("stanfordnlp/imdb").sha
    # Deliberately never load the official test split.
    ds = load_dataset(
        "stanfordnlp/imdb",
        split="train",
        revision=dataset_revision,
        cache_dir=os.environ.get("HF_DATASETS_CACHE"),
    )
    assert len(ds) == 25000 and set(ds["label"]) == {0, 1}
    manifest = {
        "dataset": "stanfordnlp/imdb",
        "dataset_revision": dataset_revision,
        "dataset_fingerprint": ds._fingerprint,
        "split": "train",
        "num_examples": len(ds),
        "max_length": args.max_length,
        "outer_split_seed": 0,
        "folds": fold_ids(len(ds)),
        "models": {},
    }
    for name, repo in MODELS.items():
        revision = api.model_info(repo).sha
        snapshot_download(
            repo,
            revision=revision,
            allow_patterns=[
                "*.json",
                "*.safetensors",
                "*.jinja",
                "tokenizer*",
                "merges.txt",
                "vocab.*",
            ],
        )
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
        answer_ids(tokenizer)
        filename = f"{name}.jsonl"
        truncated = 0
        with (args.data_dir / filename).open("w") as f:
            for idx, row in enumerate(ds):
                ids, was_truncated = prompt_tokens(
                    tokenizer, row["text"], args.max_length
                )
                truncated += was_truncated
                f.write(
                    json.dumps(
                        {
                            "id": idx,
                            "label": row["label"],
                            "prompt_ids": ids,
                            "truncated": was_truncated,
                        }
                    )
                    + "\n"
                )
        manifest["models"][name] = {
            "repo": repo,
            "revision": revision,
            "data_file": filename,
            "truncated_examples": truncated,
        }
        print(f"Prepared {name}: {len(ds)} reviews, {truncated} truncated", flush=True)
    manifest["fold_hash"] = digest(manifest["folds"])
    write_json(args.data_dir / "manifest.json", manifest)


if __name__ == "__main__":
    main()
