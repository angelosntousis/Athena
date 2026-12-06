"""Run QLoRA with the exact settings and data order of completed LoRA runs."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from .audit import audit_run
from .common import write_json


def command(reference, output):
    args = json.loads((reference / "metadata.json").read_text())["args"].copy()
    assert args["method"] == "lora"
    args.update(method="qlora", output=str(output))
    cmd = [sys.executable, "-m", "part3.task2.run"]
    for key, value in args.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                cmd.append(flag)
            elif key == "checkpointing":
                cmd.append("--no-checkpointing")
        else:
            cmd.extend([flag, str(value)])
    return cmd


def check_match(reference, output):
    for name in ("splits.json", "training_order.json"):
        assert json.loads((reference / name).read_text()) == json.loads(
            (output / name).read_text()
        ), name
    before = json.loads((reference / "metadata.json").read_text())
    after = json.loads((output / "metadata.json").read_text())
    for key in ("prepared_manifest_hash", "model", "split_hash", "gpu", "versions"):
        assert before[key] == after[key], f"Mismatch: {key}"
    for key, value in before["args"].items():
        if key not in ("method", "output"):
            assert after["args"][key] == value, f"Changed setting: {key}"
    assert after["args"]["method"] == "qlora"
    # Training implementation is unchanged; only the loader's method branch differs.
    for name in ("run.py", "loading.py", "common.py"):
        assert before["source_sha256"][name] == after["source_sha256"][name], name
    write_json(
        output / "matched_check.json",
        {
            "passed": True,
            "reference": str(reference),
            "same_splits": True,
            "same_training_order": True,
            "same_training_settings": True,
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--budget-seconds", type=int, default=10560)
    args = p.parse_args()
    deadline = time.monotonic() + args.budget_seconds
    import torch

    gpu = torch.cuda.get_device_name()
    assert "A100" in gpu, gpu
    refs = [
        args.reference / f"{model}-lora-fold-{fold}"
        for fold in range(5)
        for model in ("0.8b", "2b")
    ]
    first = json.loads((refs[0] / "metadata.json").read_text())
    data = Path(first["args"]["data_dir"])
    manifest = json.loads((data / "manifest.json").read_text())
    records = {
        m: [json.loads(s) for s in (data / spec["data_file"]).read_text().splitlines()]
        for m, spec in manifest["models"].items()
    }
    for ref in refs:
        meta = json.loads((ref / "metadata.json").read_text())
        assert meta["gpu"] == gpu and meta["args"]["steps"] == 100
        audit_run(ref, manifest, records[meta["args"]["model"]])
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    write_json(
        args.output / "plan.json",
        {
            "arms": [["0.8b", "qlora"], ["2b", "qlora"]],
            "outer_folds": list(range(5)),
            "steps": 100,
            "reference": str(args.reference),
            "selection": "User-requested exact matched QLoRA comparison; no adaptive scope reduction",
            "budget_seconds": args.budget_seconds,
        },
    )
    status = {"status": "running", "completed": []}

    def run(ref, output):
        remaining = deadline - time.monotonic() - 60
        if remaining <= 0:
            raise TimeoutError("Budget exhausted; steps/folds will not be reduced")
        with (args.output / (output.name + ".log")).open("w") as log:
            subprocess.run(
                command(ref, output),
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=remaining,
            )
        check_match(ref, output)
        meta = json.loads((output / "metadata.json").read_text())
        audit_run(output, manifest, records[meta["args"]["model"]])

    try:
        for ref in refs:
            name = ref.name.replace("-lora-", "-qlora-")
            status["current"] = name
            write_json(args.output / "status.json", status)
            run(ref, args.output / name)
            status["completed"].append(name)
            write_json(args.output / "status.json", status)
        status.update(status="complete", current=None)
    except Exception as exc:
        status.update(status="failed", error=str(exc))
        raise
    finally:
        write_json(args.output / "status.json", status)

    trials = sorted((args.reference / "ablations").glob("*/result.json"))
    # Conservative three-trial allowance; main CV always has priority.
    required = (
        sum(json.loads(f.read_text())["total_seconds"] * 1.6 for f in trials) + 120
    )
    ablation = {
        "status": "skipped_budget",
        "completed": [],
        "purpose": "Matched exploratory inner validation",
    }
    if len(trials) == 3 and deadline - time.monotonic() > required:
        ablation["status"] = "running"
        for f in trials:
            try:
                run(f.parent, args.output / "ablations" / f.parent.name)
                ablation["completed"].append(f.parent.name)
            except Exception as exc:
                ablation.update(status="incomplete", error=str(exc))
                break
        else:
            ablation["status"] = "complete"
    write_json(args.output / "ablation_status.json", ablation)
    for module, extra in [
        ("audit", ["--data-dir", str(data), "--require-complete-cv"]),
        ("report", ["--output", str(args.output / "report")]),
    ]:
        subprocess.run(
            [sys.executable, "-m", "part3.task2." + module, "--runs", str(args.output)]
            + extra,
            check=True,
            timeout=max(1, deadline - time.monotonic() + 30),
        )


if __name__ == "__main__":
    main()
