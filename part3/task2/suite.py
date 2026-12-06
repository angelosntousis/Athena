"""Choose a feasible fixed experiment BEFORE examining outer-fold results."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from .common import write_json


def estimate(pilot, steps):
    # Both baseline and adapted predictions on the FULL 5,000-example outer fold.
    # First baseline can include one-time Triton compilation; account for it once.
    eval_per_example = pilot["adapted"]["seconds"] / pilot["adapted"]["n"]
    load = max(
        0,
        pilot["total_seconds"]
        - pilot["training"]["seconds"]
        - pilot["baseline"]["seconds"]
        - pilot["adapted"]["seconds"],
    )
    cold = max(0, pilot["baseline"]["seconds"] - pilot["adapted"]["seconds"])
    train_rate = pilot["training"].get(
        "warm_seconds_per_update", pilot["training"]["seconds_per_update"]
    )
    return load + cold + steps * train_rate + (10000 + 512) * eval_per_example + 20


def choose_plan(pilots, budget):
    four = [(m, method) for m in ("0.8b", "2b") for method in ("lora", "qlora")]
    pairs = [[(m, method) for m in ("0.8b", "2b")] for method in ("lora", "qlora")]
    pairs = [arms for arms in pairs if all(key in pilots for key in arms)]
    pairs.sort(key=lambda arms: sum(estimate(pilots[key], 100) for key in arms))
    # Prefer substantive training of both model sizes to an extremely short 20-run grid.
    choices = (
        [(four, 100)]
        + [(arms, 100) for arms in pairs]
        + [(four, 64)]
        + [(arms, 64) for arms in pairs]
        + [(arms, 32) for arms in pairs]
    )
    for arms, steps in choices:
        if not all(key in pilots for key in arms):
            continue
        seconds = sum(5 * estimate(pilots[key], steps) for key in arms)
        if 1.2 * seconds + 180 <= budget:
            return {
                "arms": arms,
                "steps": steps,
                "estimated_seconds": seconds,
                "budget_seconds": budget,
                "safety_factor": 1.2,
                "outer_folds": list(range(5)),
                "selection": "runtime/memory feasibility only; outer labels/scores not consulted",
            }
    raise RuntimeError(
        "The pilots do not support a complete five-fold, two-model comparison within this budget. "
        "No main runs launched. Reduce scope explicitly or obtain a larger budget."
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pilots", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--budget-seconds", type=int, default=5700)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    pilots = {}
    import torch

    current_gpu = torch.cuda.get_device_name() if not args.dry_run else None
    for path in args.pilots.glob("*/result.json"):
        value = json.loads(path.read_text())
        if value.get("status") == "complete" and value["pilot"]:
            meta = json.loads((path.parent / "metadata.json").read_text())
            check = json.loads((path.parent / "reload_check.json").read_text())
            assert check["passed"] and meta["full_length_gpu_smoke"]["passed"]
            assert meta["hub_kernels"] is False
            if current_gpu is not None and meta["gpu"] != current_gpu:
                raise RuntimeError(
                    "Pilot and main GPU differ; runtime projection invalid"
                )
            pilots[value["model"], value["method"]] = value
    assert len(pilots) == 4, "All four validated pilots are required"
    plan = choose_plan(pilots, args.budget_seconds)
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    write_json(args.output / "plan.json", plan)
    deadline = time.monotonic() + args.budget_seconds
    completed = []
    for fold in plan["outer_folds"]:
        for model, method in plan["arms"]:
            remaining = deadline - time.monotonic()
            if remaining < estimate(pilots[model, method], plan["steps"]) * 1.1 + 60:
                write_json(
                    args.output / "status.json",
                    {"status": "budget_stop", "completed": completed},
                )
                raise RuntimeError(
                    "Stopped before another run to respect the GPU budget; partial results are not full CV"
                )
            name = f"{model}-{method}-fold-{fold}"
            cmd = [
                sys.executable,
                "-m",
                "part3.task2.run",
                "--data-dir",
                str(args.data_dir),
                "--output",
                str(args.output / name),
                "--model",
                model,
                "--method",
                method,
                "--fold",
                str(fold),
                "--steps",
                str(plan["steps"]),
                "--validation-size",
                "256",
            ]
            with (args.output / f"{name}.log").open("w") as log:
                try:
                    subprocess.run(
                        cmd,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                        timeout=max(1, remaining - 30),
                    )
                except (
                    subprocess.CalledProcessError,
                    subprocess.TimeoutExpired,
                ) as exc:
                    write_json(
                        args.output / "status.json",
                        {
                            "status": "failed",
                            "run": name,
                            "error": str(exc),
                            "completed": completed,
                        },
                    )
                    raise
            completed.append(name)
            write_json(
                args.output / "status.json",
                {"status": "running", "completed": completed},
            )
    write_json(
        args.output / "status.json", {"status": "complete", "completed": completed}
    )
    # Exploratory inner-validation ablations AFTER the pre-specified CV runs.
    # Their results never select a CV setting or inspect the outer fold.
    method = next(method for model, method in plan["arms"] if model == "0.8b")
    pilot = pilots["0.8b", method]
    warm = pilot["training"].get(
        "warm_seconds_per_update", pilot["training"]["seconds_per_update"]
    )
    overhead = max(
        0,
        pilot["total_seconds"]
        - pilot["training"]["seconds"]
        - pilot["baseline"]["seconds"]
        - pilot["adapted"]["seconds"],
    )
    trial_estimate = (
        overhead + 32 * warm + 512 * pilot["adapted"]["seconds"] / pilot["adapted"]["n"]
    )
    ablation_status = {
        "status": "skipped_budget",
        "purpose": "exploratory inner validation; no CV tuning",
        "estimated_seconds": trial_estimate * 3 * 1.5,
    }
    if deadline - time.monotonic() > trial_estimate * 3 * 1.5 + 90:
        ablation_status["status"] = "running"
        ablation_status["completed"] = []
        for rank, lr in [(8, 1e-4), (8, 5e-5), (16, 1e-4)]:
            name = f"rank-{rank}-lr-{lr}"
            cmd = [
                sys.executable,
                "-m",
                "part3.task2.run",
                "--data-dir",
                str(args.data_dir),
                "--output",
                str(args.output / "ablations" / name),
                "--model",
                "0.8b",
                "--method",
                method,
                "--fold",
                "0",
                "--steps",
                "32",
                "--validation-size",
                "256",
                "--rank",
                str(rank),
                "--lr",
                str(lr),
                "--pilot",
            ]
            with (args.output / f"ablation-{name}.log").open("w") as log:
                try:
                    subprocess.run(
                        cmd,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                        timeout=max(1, deadline - time.monotonic() - 45),
                    )
                    ablation_status["completed"].append(name)
                except (
                    subprocess.CalledProcessError,
                    subprocess.TimeoutExpired,
                ) as exc:
                    ablation_status.update(status="incomplete", error=str(exc))
                    break
        else:
            ablation_status["status"] = "complete"
    write_json(args.output / "ablation_status.json", ablation_status)


if __name__ == "__main__":
    main()
