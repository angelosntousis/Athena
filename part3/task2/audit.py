"""Independent artifact audit: IDs, labels, splits, recomputed metrics, full CV."""

import argparse
import json
from pathlib import Path
from .common import metrics, write_json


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
    ), "Outer fold differs from Task 1"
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--require-complete-cv", action="store_true")
    args = p.parse_args()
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
        plan = json.loads((args.runs / "plan.json").read_text())
        expected = {(m, method, f) for m, method in plan["arms"] for f in range(5)}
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


if __name__ == "__main__":
    main()
