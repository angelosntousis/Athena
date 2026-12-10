"""LoRA sentiment adaptation: prepare reviews, train, and evaluate saved runs.

The published experiment uses pinned Qwen text models, answer-only loss,
inner-validation checkpoint selection, and matched A/B scoring across five folds.
Run through ``python run.py post-train ...`` and ``python run.py evaluate ...``.
GPU allocation is external; importing this file never downloads or starts a job.
"""

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
from statistics import mean, stdev
import time

# Data preparation and prompt/label contracts

MODELS = {"0.8b": "Qwen/Qwen3.5-0.8B", "2b": "Qwen/Qwen3.5-2B"}
PROMPT_NAME = "mcq_role-none_quotes-triple"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def fold_ids(n, seed=0, k=5):
    """Fixed random.Random(seed).shuffle + np.array_split-compatible fold order."""
    ids = list(range(n))
    random.Random(seed).shuffle(ids)
    q, remainder = divmod(n, k)
    result, start = [], 0
    for i in range(k):
        stop = start + q + (i < remainder)
        result.append(ids[start:stop])
        start = stop
    return result


def stratified_prefix(ids, labels, size, seed):
    """Deterministic approximately proportionate subset; never sample with replacement."""
    if not size or size >= len(ids):
        return list(ids)
    rng = random.Random(seed)
    groups = {c: [i for i in ids if labels[i] == c] for c in sorted(set(labels))}
    result = []
    remaining = size
    for j, (c, group) in enumerate(groups.items()):
        rng.shuffle(group)
        count = (
            remaining if j == len(groups) - 1 else round(size * len(group) / len(ids))
        )
        result.extend(group[:count])
        remaining -= count
    rng.shuffle(result)
    return result


def split_ids(labels, fold, split_seed=0, inner_size=2000):
    folds = fold_ids(len(labels), split_seed)
    if not 0 <= fold < len(folds):
        raise ValueError("fold must be 0..4")
    outer = folds[fold]
    available = [i for f, ids in enumerate(folds) if f != fold for i in ids]
    if inner_size >= len(available):
        raise ValueError("Inner validation must leave training examples")
    inner = stratified_prefix(available, labels, inner_size, split_seed + 100 + fold)
    inner_set = set(inner)
    training = [i for i in available if i not in inner_set]
    assert not (set(training) & inner_set or set(outer) & (set(training) | inner_set))
    return {"training": training, "validation": inner, "outer": outer}


def messages(review):
    review = review.replace("<br />", "\n").replace("<br/>", "\n").strip()
    return [
        {
            "role": "user",
            "content": (
                "What is the sentiment of this movie review? Pick a correct option.\n\n"
                'Review: """' + review + '"""\n\n'
                "Options:\nA. Positive\nB. Negative\n\nAnswer:"
            ),
        }
    ]


def prompt_tokens(tokenizer, review, max_length):
    """Truncate only the review, keeping instruction/options and two target slots."""

    def render(text):
        value = tokenizer.apply_chat_template(
            messages(text),
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        # Transformers 5 can return BatchEncoding even for a single conversation.
        if hasattr(value, "keys"):
            value = value["input_ids"]
        if hasattr(value, "tolist"):
            value = value.tolist()
        if value and isinstance(value[0], list):
            if len(value) != 1:
                raise ValueError("Expected one conversation")
            value = value[0]
        return list(value)

    original = render(review)
    if len(original) <= max_length - 2:
        return original, False
    tokens = tokenizer.encode(review, add_special_tokens=False)
    budget = max_length - 2 - len(render("")) - 8
    if budget < 1:
        raise ValueError("max_length leaves no room for review tokens")
    # Review-head truncation is fixed for every baseline/adapted comparison.
    while budget > 0:
        candidate = render(tokenizer.decode(tokens[:budget], skip_special_tokens=False))
        if len(candidate) <= max_length - 2:
            return candidate, True
        budget -= max(1, len(candidate) - (max_length - 2))
    raise ValueError("Could not fit prompt")


def answer_ids(tokenizer):
    a = tokenizer.encode("A", add_special_tokens=False)
    b = tokenizer.encode("B", add_special_tokens=False)
    if len(a) != 1 or len(b) != 1 or a == b:
        raise ValueError("This evaluator requires distinct single-token A/B answers")
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if eos is None or eos == tokenizer.unk_token_id:
        raise ValueError("Expected Qwen's <|im_end|> end-of-answer token")
    return {0: b[0], 1: a[0]}, eos


def collate(records, tokenizer, training=False, device="cpu"):
    import torch

    mapping, eos = answer_ids(tokenizer)
    sequences = [
        r["prompt_ids"] + ([mapping[r["label"]], eos] if training else [])
        for r in records
    ]
    width = max(map(len, sequences))
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    inputs = torch.full((len(sequences), width), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(inputs)
    labels = torch.full_like(inputs, -100)
    for i, sequence in enumerate(sequences):
        inputs[i, -len(sequence) :] = torch.tensor(sequence, device=device)
        mask[i, -len(sequence) :] = 1
        if training:
            labels[i, -2:] = inputs[i, -2:]
    # Explicit positions make left padding independent of other examples' lengths.
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    return {
        "input_ids": inputs,
        "attention_mask": mask,
        "position_ids": positions,
    }, labels


def answer_loss(logits, labels):
    """Only A/B and EOS are supervised. logits are the LAST THREE positions."""
    import torch.nn.functional as F

    return F.cross_entropy(
        logits[:, -3:-1, :].float().reshape(-1, logits.shape[-1]),
        labels[:, -2:].reshape(-1),
    )


def metrics(rows):
    from sklearn.metrics import accuracy_score, f1_score

    truth = [r["label"] for r in rows]
    pred = [r["prediction"] for r in rows]
    return {
        "n": len(rows),
        "accuracy": accuracy_score(truth, pred),
        "macro_f1": f1_score(
            truth, pred, labels=[0, 1], average="macro", zero_division=0
        ),
        "raw_first_token_invalid_rate": sum(r["raw_prediction"] == -1 for r in rows)
        / len(rows),
    }


def prepare_main(argv=None):
    import argparse
    import os
    p = argparse.ArgumentParser(description="Download and tokenize the training split; record pinned revisions.")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--max-length", type=int, default=1024)
    args = p.parse_args(argv)
    from datasets import load_dataset
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoTokenizer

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


# Model loading, training, and matched baseline evaluation

def load_base(spec, method="lora", checkpointing=False):
    """Load the pinned BF16 text model used by the matched LoRA experiment."""
    import torch
    from transformers import AutoModelForCausalLM

    if method != "lora":
        raise ValueError("Only the published LoRA setup is supported")
    model = AutoModelForCausalLM.from_pretrained(
        spec["repo"],
        revision=spec["revision"],
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        use_kernels=False,
    )
    if getattr(model, "use_kernels", False):
        raise RuntimeError("Unexpected Hub kernel activation")
    if checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()
    return model

def synchronize():
    import torch

    torch.cuda.synchronize()


def memory():
    import torch

    return {
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }


def evaluate(model, tokenizer, records, output, batch_size):
    import torch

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


def main(argv=None):
    p = argparse.ArgumentParser(description="Supervised LoRA adaptation with answer-only loss and matched A/B evaluation.")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", choices=["0.8b", "2b"], required=True)
    p.add_argument("--method", choices=["lora"], default="lora")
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
    args = p.parse_args(argv)
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("Run this command in a CUDA-capable GPU environment")
    expected_gpu = os.environ.get("ATHENA_GPU_FAMILY")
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
            for f in [Path(__file__)]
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


# Artifact audits, result tables, and adapter reload verification

def audit_run(folder, manifest, records):
    result = json.loads((folder / "result.json").read_text())
    meta = json.loads((folder / "metadata.json").read_text())
    splits = json.loads((folder / "splits.json").read_text())
    train, val, outer = map(
        set, (splits["training"], splits["validation"], splits["outer"])
    )
    assert not (train & val or train & outer or val & outer), "Split leakage"
    assert train | val | outer == set(range(25000)), "Missing/extra split IDs"
    assert (
        splits["outer"] == manifest["folds"][result["fold"]]
    ), "Outer fold differs from prepared manifest"
    seen = json.loads((folder / "training_order.json").read_text())
    assert set(seen) <= train, "Non-training example consumed"
    assert len(seen) == result["training"]["updates"] * meta["args"]["effective_batch"]
    expected = set(splits["evaluation_used"])
    assert expected <= val if result["pilot"] else expected == outer
    for kind in ["baseline", "adapted"]:
        rows = [
            json.loads(s) for s in (folder / f"{kind}.jsonl").read_text().splitlines()
        ]
        assert len(rows) == len(expected) and {r["id"] for r in rows} == expected
        assert all(r["label"] == records[r["id"]]["label"] for r in rows)
        assert all(
            r["prediction"] in [0, 1] and 0 <= r["p_positive_given_AB"] <= 1
            for r in rows
        )
        recomputed = metrics(rows)
        assert all(
            abs(recomputed[k] - result[kind][k]) < 1e-10 for k in recomputed
        ), "Metrics mismatch"
    assert result["status"] == "complete"
    assert all("lora_" in n for n in meta["trainable_names"])
    assert meta["hub_kernels"] is False
    assert (folder / "adapter" / "adapter_model.safetensors").exists()
    return {
        "path": str(folder),
        "passed": True,
        "model": result["model"],
        "method": result["method"],
        "fold": result["fold"],
        "pilot": result["pilot"],
        "gpu": meta["gpu"],
        "examples": len(expected),
    }


def audit_main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--require-complete-cv", action="store_true")
    p.add_argument("--models", nargs="+", choices=["0.8b", "2b"], default=["0.8b", "2b"])
    p.add_argument("--methods", nargs="+", choices=["lora"], default=["lora"])
    args = p.parse_args(argv)
    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    data = {
        m: [
            json.loads(s)
            for s in (args.data_dir / v["data_file"]).read_text().splitlines()
        ]
        for m, v in manifest["models"].items()
    }
    audits = []
    for file in sorted(args.runs.glob("*/result.json")):
        result = json.loads(file.read_text())
        audits.append(audit_run(file.parent, manifest, data[result["model"]]))
    assert audits, "No completed results to audit"
    if args.require_complete_cv:
        # Coverage is explicit, rather than dependent on a removed job planner.
        expected = {(m, method, f) for m in args.models for method in args.methods for f in range(5)}
        actual = {
            (a["model"], a["method"], a["fold"]) for a in audits if not a["pilot"]
        }
        assert actual == expected and len(audits) == len(
            expected
        ), "CV incomplete or duplicated"
        assert len({a["gpu"] for a in audits}) == 1, "Mixed GPUs in resource comparison"
        for file in sorted((args.runs / "ablations").glob("*/result.json")):
            result = json.loads(file.read_text())
            audit_run(file.parent, manifest, data[result["model"]])
    write_json(args.runs / "audit.json", {"passed": True, "runs": audits})
    print(f"Artifact audit passed for {len(audits)} runs", flush=True)

def report_main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    rows = []
    for f in args.runs.glob("*/result.json"):
        r = json.loads(f.read_text())
        if r["pilot"] or r["method"] != "lora":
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
        "# Post-training results",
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
            "The prompt was selected on these training-fold data. Treat these as internal comparisons, not untouched-test estimates.",
            "The prompt-study free-generation numbers use a different scoring/truncation procedure and are not directly interchangeable.",
            "Two model sizes support a size comparison, not a fitted scaling law. Short fixed-update runs do not establish convergence.",
        ]
    )
    (args.output / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

def verify_main(argv=None):
    p = argparse.ArgumentParser(description="Reload an adapter and reproduce a saved prediction batch.")
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args(argv)
    import torch
    from transformers import AutoTokenizer
    from peft import PeftModel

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
