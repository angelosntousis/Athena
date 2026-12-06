"""Run the four LLM systems on Task 4's test sets (GPU).

Each system is used exactly as it was evaluated in-domain, so that any change comes from the data:
    zs-0.8b, zs-2b      Task 1's selected prompt (multiple choice, no role, triple quotes), greedy decoding,
                        label parsed from the generated text (part3/utils/prompt_grid.py); 2B may explain first,
                        so it gets up to 256 new tokens, as in Task 1
    lora-0.8b, lora-2b  Task 2's fold-0 adapters, Task 2's prompt and 1,024-token truncation, A/B scoring
                        (part3/task2/common.py)

Predictions go to part3/predictions/task4/<system>/<set>.jsonl; existing files are skipped, so the script can be
rerun after paraphrase.py has finished and only the paraphrase set is scored.

Usage (from the repository root, on a GPU node):
    python -m part3.task4.evaluate --task2-runs ~/Athena-task2-artifacts/20261205/retry-a100-v4/main
    python -m part3.task4.evaluate --systems zs-0.8b --sets imdb --limit 16      # a quick check
"""

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from .common import DATA, FOLD, PREDICTIONS, SETS, read_jsonl, write_jsonl

LLM_SYSTEMS = ["zs-0.8b", "zs-2b", "lora-0.8b", "lora-2b"]
ZS_NEW_TOKENS = {"0.8b": 16, "2b": 256}
BATCH = {"zs-0.8b": 32, "zs-2b": 16, "lora-0.8b": 16, "lora-2b": 16}


# ---------------------------------------------------------------------------------------------------------------------
# Zero-shot: Task 1's generator and parser
# ---------------------------------------------------------------------------------------------------------------------

def pinned_generation(spec, max_new_tokens):
    """Task 1's Generation, but loading the exact model revision Task 2 cached (and used), offline."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ..utils.prompt_grid import Generation

    gen = Generation.__new__(Generation)
    gen.device, gen.max_new_tokens = "cuda", max_new_tokens
    kw = dict(revision=spec["revision"], local_files_only=True)
    gen.tokenizer = AutoTokenizer.from_pretrained(spec["repo"], **kw)
    gen.model = AutoModelForCausalLM.from_pretrained(spec["repo"], dtype=torch.bfloat16, **kw).to("cuda").eval()
    if gen.tokenizer.pad_token is None:
        gen.tokenizer.pad_token = gen.tokenizer.eos_token
    gen.tokenizer.padding_side = "left"
    gen.label_tokens = {"mcq": {1: gen._first_tokens(["A", " A"]), 0: gen._first_tokens(["B", " B"])}}
    return gen


def zero_shot(size, rows, batch_size, task2_runs):
    from ..utils.prompt_grid import build_messages, parse_answer

    meta, _ = find_adapter(task2_runs, size)
    gen = pinned_generation(meta["model"], ZS_NEW_TOKENS[size])
    prompts = [gen.prompt_ids(build_messages(r["text"], "mcq", "none", "triple")) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: -len(prompts[i]))  # longest first: OOM shows up at once
    out = [None] * len(rows)
    for s in range(0, len(order), batch_size):
        chunk = order[s:s + batch_size]
        texts, lp_pos, lp_neg = gen.generate_batch([prompts[i] for i in chunk], "mcq")
        for i, t, p, n in zip(chunk, texts, lp_pos, lp_neg):
            out[i] = {"prediction": parse_answer(t, "mcq"), "generated": t,
                      "p_positive": float(torch.sigmoid(torch.tensor(p - n))), "prompt_tokens": len(prompts[i])}
    return out, {"revision": meta["model"]["revision"], "max_new_tokens": ZS_NEW_TOKENS[size]}


# ---------------------------------------------------------------------------------------------------------------------
# LoRA: Task 2's prompt, truncation, adapter and A/B scorer
# ---------------------------------------------------------------------------------------------------------------------

def find_adapter(task2_runs, size):
    """The Task 2 run of this model size on fold 0 (not a pilot): its metadata and adapter folder."""
    found = []
    for meta_path in Path(task2_runs).expanduser().rglob("metadata.json"):
        meta = json.loads(meta_path.read_text())
        a = meta.get("args", {})
        if (a.get("model"), a.get("method"), a.get("fold"), a.get("pilot", False)) == (size, "lora", FOLD, False):
            if (meta_path.parent / "adapter").is_dir():
                found.append((meta, meta_path.parent / "adapter"))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one fold-{FOLD} LoRA run for {size} under {task2_runs}, found {len(found)}")
    return found[0]


def lora(size, rows, batch_size, task2_runs):
    from peft import PeftModel
    from transformers import AutoTokenizer

    from ..task2.common import answer_ids, collate, prompt_tokens
    from ..task2.loading import load_base

    meta, adapter = find_adapter(task2_runs, size)
    spec = meta["model"]
    max_length = meta["args"].get("max_length", 1024)
    tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = PeftModel.from_pretrained(load_base(spec, "lora"), adapter, is_trainable=False).eval()
    mapping, _ = answer_ids(tokenizer)

    records = []
    for i, r in enumerate(rows):
        ids, truncated = prompt_tokens(tokenizer, r["text"], max_length)
        records.append({"i": i, "label": r["label"], "prompt_ids": ids, "truncated": truncated})
    records.sort(key=lambda x: len(x["prompt_ids"]))
    out = [None] * len(rows)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(records), batch_size):
            batch = records[s:s + batch_size]
            inputs, _ = collate(batch, tokenizer, device="cuda")
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            pair = logits[:, [mapping[0], mapping[1]]].softmax(-1)[:, 1].cpu().tolist()
            for rec, p in zip(batch, pair):
                out[rec["i"]] = {"prediction": int(p >= 0.5), "p_positive": p, "truncated": rec["truncated"],
                                 "prompt_tokens": len(rec["prompt_ids"])}
    return out, {"adapter": str(adapter), "best_step": meta.get("best_step"), "revision": spec["revision"]}


# ---------------------------------------------------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--systems", nargs="+", default=LLM_SYSTEMS, choices=LLM_SYSTEMS)
    p.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    p.add_argument("--task2-runs", default="~/Athena-task2-artifacts/20261205/retry-a100-v4/main")
    p.add_argument("--limit", type=int, default=None, help="score only the first N rows of each set; saves nothing")
    args = p.parse_args()

    for system in args.systems:
        kind, size = system.split("-")
        todo = []
        for name in args.sets:
            src, dst = DATA / f"{name}.jsonl", PREDICTIONS / system / f"{name}.jsonl"
            if not src.exists():
                print(f"[{system}] {name}: no test set yet, skipped", flush=True)
            elif dst.exists() and args.limit is None:
                print(f"[{system}] {name}: predictions exist, skipped", flush=True)
            else:
                todo.append((name, read_jsonl(src)[: args.limit], dst))
        if not todo:
            continue
        # one model load per system: all its sets in one pass, then split back
        rows = [r for _, set_rows, _ in todo for r in set_rows]
        start = time.time()
        if kind == "zs":
            preds, info = zero_shot(size, rows, BATCH[system], args.task2_runs)
        else:
            preds, info = lora(size, rows, BATCH[system], args.task2_runs)
        seconds = time.time() - start
        offset = 0
        for name, set_rows, dst in todo:
            out = [{"id": r["id"], "label": r["label"], "condition": r["condition"], **pr}
                   for r, pr in zip(set_rows, preds[offset:offset + len(set_rows)])]
            offset += len(set_rows)
            acc = sum(o["prediction"] == o["label"] for o in out) / len(out)
            print(f"[{system}] {name}: n={len(out)} accuracy={acc:.4f}", flush=True)
            if args.limit is None:
                write_jsonl(dst, out)
        if args.limit is None:
            log = PREDICTIONS / system / "runs.jsonl"
            with open(log, "a") as f:
                f.write(json.dumps({"sets": [n for n, _, _ in todo], "rows": len(rows), "seconds": seconds,
                                    "gpu": torch.cuda.get_device_name(), **info}) + "\n")
        del preds
        gc.collect()  # the model of this system goes out of scope here; free it before loading the next
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
