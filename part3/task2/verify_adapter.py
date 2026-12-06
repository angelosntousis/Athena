"""Reload an adapter in a fresh process and reproduce archived predictions."""

import argparse
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer
from peft import PeftModel
from .common import answer_ids, collate, write_json
from .loading import load_base


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    meta = json.loads((args.run / "metadata.json").read_text())
    spec = meta["model"]
    records = [
        json.loads(s)
        for s in (Path(meta["args"]["data_dir"]) / spec["data_file"])
        .read_text()
        .splitlines()
    ]
    ids = json.loads((args.run / "splits.json").read_text())["evaluation_used"]
    # Match the first evaluation batch exactly, including padding width.
    batch = sorted([records[i] for i in ids], key=lambda r: len(r["prompt_ids"]))[
        : meta["args"]["eval_batch"]
    ]
    stored = {
        r["id"]: r
        for r in map(json.loads, (args.run / "adapted.jsonl").read_text().splitlines())
    }
    tokenizer = AutoTokenizer.from_pretrained(
        args.run / "adapter", local_files_only=True
    )
    base = load_base(spec, meta["args"]["method"])
    model = PeftModel.from_pretrained(
        base, args.run / "adapter", is_trainable=False
    ).eval()
    inputs, _ = collate(batch, tokenizer, device="cuda")
    mapping, _ = answer_ids(tokenizer)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = (
            model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        )
        probabilities = logits[:, [mapping[0], mapping[1]]].softmax(-1)[:, 1].cpu()
    expected = torch.tensor([stored[r["id"]]["p_positive_given_AB"] for r in batch])
    torch.testing.assert_close(probabilities, expected, rtol=0.005, atol=0.002)
    assert all(
        int(p >= 0.5) == stored[r["id"]]["prediction"]
        for r, p in zip(batch, probabilities)
    )
    result = {
        "passed": True,
        "examples": len(batch),
        "max_probability_difference": (probabilities - expected).abs().max().item(),
        "gpu": torch.cuda.get_device_name(),
        "model_revision": spec["revision"],
    }
    write_json(args.run / "reload_check.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
