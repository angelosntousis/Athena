import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from part3.task2.common import digest, write_json
from part3.task2.recover import reuse_pilot, run_before_deadline


class RecoveryContract(unittest.TestCase):
    def test_partial_attempt_is_preserved_and_not_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "splits.json").write_text("partial attempt")
            self.assertFalse(reuse_pilot(folder, "2b", "lora", {}, [], "A100"))
            self.assertEqual((folder / "splits.json").read_text(), "partial attempt")

    def test_reuse_requires_matching_data_settings_and_verified_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = {"models": {"0.8b": {"revision": "pinned"}}}
            meta = {"prepared_manifest_hash": digest(manifest),
                    "model": manifest["models"]["0.8b"], "gpu": "A100",
                    "full_length_gpu_smoke": {"passed": True},
                    "args": {"steps": 4, "microbatch": 2, "effective_batch": 16,
                             "eval_batch": 8, "validation_size": 64, "seed": 42,
                             "fold": 0, "rank": 8, "lr": 1e-4, "checkpointing": True}}
            write_json(folder / "metadata.json", meta)
            write_json(folder / "result.json", {"pilot": True, "model": "0.8b", "method": "lora"})
            check = {"passed": True, "gpu": "A100", "model_revision": "pinned"}
            write_json(folder / "reload_check.json", check)
            with patch("part3.task2.recover.audit_run") as audit:
                self.assertTrue(reuse_pilot(folder, "0.8b", "lora", manifest, [], "A100"))
                audit.assert_called_once()
                for field, value in [("passed", False), ("gpu", "H100"), ("model_revision", "changed")]:
                    write_json(folder / "reload_check.json", {**check, field: value})
                    with self.assertRaises(AssertionError):
                        reuse_pilot(folder, "0.8b", "lora", manifest, [], "A100")
                write_json(folder / "reload_check.json", check)
                with self.assertRaisesRegex(AssertionError, "data changed"):
                    reuse_pilot(folder, "0.8b", "lora", {**manifest, "changed": True}, [], "A100")
                meta["args"]["seed"] = 43
                write_json(folder / "metadata.json", meta)
                with self.assertRaisesRegex(AssertionError, "settings differ"):
                    reuse_pilot(folder, "0.8b", "lora", manifest, [], "A100")

    def test_deadline_prevents_new_work_after_budget_expires(self):
        with patch("part3.task2.recover.subprocess.run") as run:
            with self.assertRaises(TimeoutError):
                run_before_deadline(["not-executed"], time.monotonic() - 1)
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
