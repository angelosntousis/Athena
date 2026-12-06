"""Reuse audited pilots, finish missing ones, and run CV under one time limit."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .audit import audit_run
from .common import digest, write_json


def reuse_pilot(folder, model, method, manifest, records, gpu):
    """An incomplete attempt is retried in a new directory; corrupt results fail."""
    if not (folder / "result.json").exists():
        return False
    result = json.loads((folder / "result.json").read_text())
    meta = json.loads((folder / "metadata.json").read_text())
    check = json.loads((folder / "reload_check.json").read_text())
    assert result["pilot"] and result["model"] == model and result["method"] == method
    assert meta["prepared_manifest_hash"] == digest(manifest), "Prepared data changed"
    assert meta["model"] == manifest["models"][model], "Model revision changed"
    assert meta["gpu"] == check["gpu"] == gpu, "Pilot GPU differs"
    assert meta["full_length_gpu_smoke"]["passed"] and check["passed"]
    assert check["model_revision"] == meta["model"]["revision"]
    expected = {
        "steps": 4,
        "microbatch": 2,
        "effective_batch": 16,
        "eval_batch": 8,
        "validation_size": 64,
        "seed": 42,
        "fold": 0,
        "rank": 8,
        "lr": 1e-4,
        "checkpointing": True,
    }
    assert all(
        meta["args"][key] == value for key, value in expected.items()
    ), "Pilot settings differ"
    audit_run(folder, manifest, records)
    return True


def run_before_deadline(command, deadline, reserve=90):
    remaining = deadline - time.monotonic() - reserve
    if remaining <= 0:
        raise TimeoutError("Recovery allocation budget exhausted")
    subprocess.run(command, check=True, timeout=remaining)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-pilots", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget-seconds", type=int, default=12000)
    args = parser.parse_args()
    deadline = time.monotonic() + args.budget_seconds
    import torch

    gpu = torch.cuda.get_device_name()
    if "A100" not in gpu:
        raise RuntimeError(f"This recovery is A100-only; got {gpu}")
    pilots = args.output / "pilot"
    if pilots.exists() or (args.output / "main").exists():
        raise FileExistsError("Refusing to overwrite an existing recovery attempt")
    pilots.mkdir(parents=True)
    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    reused, completed = [], []
    status = {
        "status": "running",
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu": gpu,
        "budget_seconds": args.budget_seconds,
        "reused": reused,
        "completed_new_pilots": completed,
    }
    status_file = args.output / "recovery_status.json"
    python = [sys.executable, "-m"]
    try:
        # Validate all reusable results before spending GPU time on more training.
        for model in ("0.8b", "2b"):
            records = [
                json.loads(s)
                for s in (args.data_dir / manifest["models"][model]["data_file"])
                .read_text()
                .splitlines()
            ]
            for method in ("lora", "qlora"):
                name = f"{model}-{method}"
                previous = args.reuse_pilots / name
                if reuse_pilot(previous, model, method, manifest, records, gpu):
                    (pilots / name).symlink_to(
                        previous.resolve(), target_is_directory=True
                    )
                    reused.append(name)
                    print(f"Reusing audited pilot: {name}", flush=True)
        del records
        for model in ("0.8b", "2b"):
            for method in ("lora", "qlora"):
                name = f"{model}-{method}"
                if name in reused:
                    continue
                status["stage"] = name
                write_json(status_file, status)
                run_before_deadline(
                    python
                    + [
                        "part3.task2.run",
                        "--data-dir",
                        str(args.data_dir),
                        "--output",
                        str(pilots / name),
                        "--model",
                        model,
                        "--method",
                        method,
                        "--steps",
                        "4",
                        "--microbatch",
                        "2",
                        "--effective-batch",
                        "16",
                        "--eval-batch",
                        "8",
                        "--validation-size",
                        "64",
                        "--pilot",
                    ],
                    deadline,
                )
                run_before_deadline(
                    python
                    + ["part3.task2.verify_adapter", "--run", str(pilots / name)],
                    deadline,
                )
                completed.append(name)
                write_json(status_file, status)
        run_before_deadline(
            python
            + [
                "part3.task2.audit",
                "--runs",
                str(pilots),
                "--data-dir",
                str(args.data_dir),
            ],
            deadline,
        )
        status["stage"] = "cross_validation"
        # Keep time for the final independent audit and report as well as teardown.
        main_budget = int(deadline - time.monotonic()) - 180
        if main_budget <= 0:
            raise TimeoutError("No budget remains for cross-validation")
        status["main_budget_seconds"] = main_budget
        write_json(status_file, status)
        main_output = args.output / "main"
        run_before_deadline(
            python
            + [
                "part3.task2.suite",
                "--pilots",
                str(pilots),
                "--data-dir",
                str(args.data_dir),
                "--output",
                str(main_output),
                "--budget-seconds",
                str(main_budget),
            ],
            deadline,
        )
        run_before_deadline(
            python
            + [
                "part3.task2.audit",
                "--runs",
                str(main_output),
                "--data-dir",
                str(args.data_dir),
                "--require-complete-cv",
            ],
            deadline,
            reserve=30,
        )
        run_before_deadline(
            python
            + [
                "part3.task2.report",
                "--runs",
                str(main_output),
                "--output",
                str(main_output / "report"),
            ],
            deadline,
            reserve=15,
        )
        status.update(status="complete", stage="report_written")
    except Exception as exc:
        status.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        status["remaining_seconds"] = max(0, deadline - time.monotonic())
        write_json(status_file, status)


if __name__ == "__main__":
    main()
