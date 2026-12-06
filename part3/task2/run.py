"""One independent model/method/fold run; no Trainer or full prompt loss."""

import argparse
import gc
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    set_seed,
)
from .loading import load_base
from .common import (
    answer_ids,
    answer_loss,
    collate,
    digest,
    metrics,
    split_ids,
    stratified_prefix,
    write_json,
)


def synchronize():
    torch.cuda.synchronize()


def memory():
    return {
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }


def evaluate(model, tokenizer, records, output, batch_size):
    model.eval()
    mapping, _ = answer_ids(tokenizer)
    ordered = sorted(records, key=lambda r: len(r["prompt_ids"]))
    rows = []
    synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for offset in range(0, len(ordered), batch_size):
            batch = ordered[offset : offset + batch_size]
            inputs, _ = collate(batch, tokenizer, device="cuda")
            logits = (
                model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            )
            # Exact, single-token candidate likelihoods. Always A or B.
            pair = logits[:, [mapping[0], mapping[1]]]
            probs = pair.softmax(-1).cpu().tolist()
            predictions = pair.argmax(-1).cpu().tolist()
            raw_ids = logits.argmax(-1).cpu().tolist()
            inverse = {v: k for k, v in mapping.items()}
            for r, pred, raw, prob in zip(batch, predictions, raw_ids, probs):
                rows.append(
                    {
                        "id": r["id"],
                        "label": r["label"],
                        "prediction": pred,
                        "p_positive_given_AB": prob[1],
                        "raw_token_id": raw,
                        "raw_token": tokenizer.decode([raw]),
                        "raw_prediction": inverse.get(raw, -1),
                        "truncated": r["truncated"],
                    }
                )
    synchronize()
    seconds = time.perf_counter() - start
    rows.sort(key=lambda r: r["id"])
    with Path(output).open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return {
        **metrics(rows),
        "seconds": seconds,
        "examples_per_second": len(rows) / seconds,
        **memory(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", choices=["0.8b", "2b"], required=True)
    p.add_argument("--method", choices=["lora", "qlora"], required=True)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--microbatch", type=int, default=2)
    p.add_argument("--effective-batch", type=int, default=16)
    p.add_argument("--eval-batch", type=int, default=8)
    p.add_argument("--validation-size", type=int, default=256)
    p.add_argument(
        "--pilot",
        action="store_true",
        help="Only inner validation; never score outer fold",
    )
    p.add_argument(
        "--checkpointing", action=argparse.BooleanOptionalAction, default=True
    )
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Run this command inside a Slurm GPU allocation")
    expected_gpu = os.environ.get("TASK2_GPU_FAMILY")
    if expected_gpu and expected_gpu not in torch.cuda.get_device_name():
        raise RuntimeError(f"Expected {expected_gpu}, got {torch.cuda.get_device_name()}")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 support required for this matched experiment")
    if args.steps < 1 or args.effective_batch % args.microbatch:
        raise ValueError(
            "Positive steps and effective_batch divisible by microbatch required"
        )
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    args.output.mkdir(parents=True)
    set_seed(args.seed)
    total_start = time.perf_counter()
    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    spec = manifest["models"][args.model]
    records = [
        json.loads(s)
        for s in (args.data_dir / spec["data_file"]).read_text().splitlines()
    ]
    labels = [r["label"] for r in records]
    splits = split_ids(labels, args.fold, manifest["outer_split_seed"])
    assert splits["outer"] == manifest["folds"][args.fold]
    validation_ids = stratified_prefix(
        splits["validation"], labels, args.validation_size, 900 + args.fold
    )
    evaluation_ids = validation_ids if args.pilot else splits["outer"]
    write_json(
        args.output / "splits.json",
        {
            **splits,
            "validation_used": validation_ids,
            "evaluation_used": evaluation_ids,
        },
    )
    tokenizer = AutoTokenizer.from_pretrained(
        spec["repo"], revision=spec["revision"], local_files_only=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    load_start = time.perf_counter()
    print(f"Loading {args.model} / {args.method} on {torch.cuda.get_device_name()}", flush=True)
    model = load_base(spec, args.method, args.checkpointing)
    load_seconds = time.perf_counter() - load_start
    print(f"Base model loaded in {load_seconds:.1f} seconds", flush=True)
    # AutoModelForCausalLM loads Qwen's TEXT model: assert before adapting all linears.
    if any(
        "visual" in name or "vision" in name for name, _ in model.named_parameters()
    ):
        raise RuntimeError(
            "Unexpected vision parameters; refuse to adapt an unintended model"
        )
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.rank,
            revision=spec["revision"],
            lora_alpha=2 * args.rank,
            lora_dropout=0.05,
            target_modules="all-linear",
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    trainable = {
        name: param for name, param in model.named_parameters() if param.requires_grad
    }
    assert trainable and all("lora_" in name for name in trainable)
    versions = {}
    for name in [
        "torch",
        "transformers",
        "peft",
        "datasets",
        "bitsandbytes",
        "accelerate",
        "flash-linear-attention",
    ]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    metadata = {
        "args": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "model": spec,
        "dataset_revision": manifest["dataset_revision"],
        "fold_hash": manifest["fold_hash"],
        "max_length": manifest["max_length"],
        "prepared_manifest_hash": digest(manifest),
        "dataset_fingerprint": manifest["dataset_fingerprint"],
        "split_hash": digest(splits),
        "versions": versions,
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "gpu_memory_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "scoring": "single-token constrained A/B likelihood",
        "trainable_parameters": sum(v.numel() for v in trainable.values()),
        "peft_parameter_counts": dict(
            zip(["trainable", "total"], model.get_nb_trainable_parameters())
        ),
        "trainable_names": list(trainable),
        "model_class": type(model.base_model.model).__name__,
        "source_sha256": {
            str(f.name): __import__("hashlib").sha256(f.read_bytes()).hexdigest()
            for f in Path(__file__).parent.glob("*.py")
        },
    }
    metadata["hub_kernels"] = False
    metadata["model_load_seconds"] = load_seconds
    metadata["linear_attention_backend"] = "installed flash-linear-attention (device-compatible fallback allowed)"
    if args.pilot:
        smoke_start = time.perf_counter()
        print("Starting full-length forward/backward check (first-use kernel compilation may take several minutes)", flush=True)
        model.train()
        longest = sorted(splits["training"], key=lambda i: len(records[i]["prompt_ids"]), reverse=True)[:args.microbatch]
        inputs, targets = collate([records[i] for i in longest], tokenizer, training=True, device="cuda")
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            smoke_loss = answer_loss(model(**inputs, use_cache=False, logits_to_keep=3).logits, targets)
        if not torch.isfinite(smoke_loss):
            raise FloatingPointError("Full-length GPU smoke loss is not finite")
        smoke_loss.backward()
        assert all(torch.isfinite(v.grad).all() for v in trainable.values() if v.grad is not None)
        metadata["full_length_gpu_smoke"] = {"passed": True, "length": inputs["input_ids"].shape[-1],
                                            "seconds": time.perf_counter() - smoke_start, **memory()}
        model.zero_grad(set_to_none=True)
        del inputs, targets, smoke_loss
        set_seed(args.seed)
        print("Full-length forward/backward passed", flush=True)
    write_json(args.output / "metadata.json", metadata)
    # Baseline is exactly the same precision/prompt/truncation/scoring, with zero LoRA updates.
    baseline = evaluate(
        model,
        tokenizer,
        [records[i] for i in evaluation_ids],
        args.output / "baseline.jsonl",
        args.eval_batch,
    )
    write_json(args.output / "baseline_metrics.json", baseline)
    optimizer = torch.optim.AdamW(trainable.values(), lr=args.lr, weight_decay=0.01)
    warmup = max(1, round(args.steps * 0.05))

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (args.steps - step) / max(1, args.steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    rng = random.Random(args.seed)
    order, cursor = [], 0
    seen = []
    best_f1, best_state, best_step = -1, None, None
    curve = []
    eval_seconds = 0.0
    training_peaks = {"peak_allocated_gib": 0.0, "peak_reserved_gib": 0.0}
    accumulation = args.effective_batch // args.microbatch
    synchronize()
    torch.cuda.reset_peak_memory_stats()
    train_start = time.perf_counter()
    for step in range(1, args.steps + 1):
        step_start = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for _ in range(accumulation):
            if cursor + args.microbatch > len(order):
                order = list(splits["training"])
                rng.shuffle(order)
                cursor = 0
            ids = order[cursor : cursor + args.microbatch]
            cursor += args.microbatch
            seen.extend(ids)
            inputs, targets = collate(
                [records[i] for i in ids], tokenizer, training=True, device="cuda"
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**inputs, use_cache=False, logits_to_keep=3).logits
                loss = answer_loss(logits, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at update {step}")
            (loss / accumulation).backward()
            losses.append(loss.detach().item())
        norm = torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.0)
        if not torch.isfinite(norm):
            raise FloatingPointError("Non-finite gradients")
        optimizer.step()
        scheduler.step()
        synchronize()
        row = {
            "step": step,
            "loss": sum(losses) / len(losses),
            "lr": scheduler.get_last_lr()[0],
            "seconds": time.perf_counter() - step_start,
        }
        print(json.dumps(row), flush=True)
        curve.append(row)
        # Pilot is a speed/sanity measurement; main checkpoint choice uses INNER validation.
        if not args.pilot and step in {max(1, args.steps // 2), args.steps}:
            train_peak = memory()
            training_peaks = {k: max(training_peaks[k], v) for k, v in train_peak.items()}
            val = evaluate(
                model,
                tokenizer,
                [records[i] for i in validation_ids],
                args.output / f"validation-{step}.jsonl",
                args.eval_batch,
            )
            eval_seconds += val["seconds"]
            row["validation"] = val
            row["training_memory"] = train_peak
            if val["macro_f1"] > best_f1:
                best_f1, best_step = val["macro_f1"], step
                best_state = {n: v.detach().cpu().clone() for n, v in trainable.items()}
                # Preserve a usable checkpoint even if a later allocation ends early.
                model.save_pretrained(args.output / "adapter")
                tokenizer.save_pretrained(args.output / "adapter")
            write_json(args.output / "learning_curve.json", curve)
            torch.cuda.reset_peak_memory_stats()
    synchronize()
    if args.pilot:
        training_peaks = memory()
    training = {
        "seconds": time.perf_counter() - train_start - eval_seconds,
        "updates": args.steps,
        "examples_seen": len(seen),
        "distinct_examples_seen": len(set(seen)),
        **training_peaks,
    }
    # Record training memory BEFORE evaluation resets its peaks.
    for row in curve:
        for key in ["peak_allocated_gib", "peak_reserved_gib"]:
            training[key] = max(
                training[key], row.get("training_memory", {}).get(key, 0)
            )
    training["seconds_per_update"] = training["seconds"] / args.steps
    training["warm_seconds_per_update"] = (
        sum(r["seconds"] for r in curve[1:]) / max(1, len(curve) - 1)
        if len(curve) > 1
        else curve[0]["seconds"]
    )
    training["examples_per_second"] = len(seen) / training["seconds"]
    if best_state is not None:
        with torch.no_grad():
            for name, param in trainable.items():
                param.copy_(best_state[name])
    assert any(
        torch.count_nonzero(v).item() for n, v in trainable.items() if "lora_B" in n
    ), "Adapters did not update"
    model.save_pretrained(args.output / "adapter")
    tokenizer.save_pretrained(args.output / "adapter")
    write_json(args.output / "training_order.json", seen)
    write_json(args.output / "learning_curve.json", curve)
    model.zero_grad(set_to_none=True)
    del optimizer, best_state
    gc.collect()
    torch.cuda.empty_cache()
    adapted = evaluate(
        model,
        tokenizer,
        [records[i] for i in evaluation_ids],
        args.output / "adapted.jsonl",
        args.eval_batch,
    )
    result = {
        "status": "complete",
        "pilot": args.pilot,
        "model": args.model,
        "method": args.method,
        "fold": args.fold,
        "seed": args.seed,
        "rank": args.rank,
        "lr": args.lr,
        "best_step": best_step or args.steps,
        "baseline": baseline,
        "adapted": adapted,
        "training": training,
        "total_seconds": time.perf_counter() - total_start,
    }
    write_json(args.output / "result.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
