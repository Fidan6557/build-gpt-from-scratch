"""Guard against incomplete or mismatched experiment bundles."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import ci_artifacts as ci


class EvidenceBundleTests(unittest.TestCase):
    def fixture(self, root):
        for name in ["configs", "logs", "data"]:
            (root / name).mkdir()
        config = dict(run_id="S", n_layer=1, n_head=1, n_embd=8, block_size=8,
                      dropout=.1, batch_size=2, max_steps=2, max_lr=.001,
                      warmup_steps=1, eval_interval=2, seed=42, ablation="none")
        (root / "configs/S.json").write_text(json.dumps(config))
        (root / "data/cache_meta.json").write_text(json.dumps({"source_sha256": "test-corpus"}))
        (root / "tokenizer.json").write_text("{}")
        row = dict(run_id="S", n_layer=1, n_head=1, n_embd=8, block_size=8, max_lr=.001,
                   max_steps=2, ablation="none", params=9072, best_val_loss=5., final_train_loss=6.,
                   tokens_per_sec=32., wall_time_min=1/60)
        with (root / "runs.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=ci.RUN_COLUMNS)
            writer.writeheader()
            writer.writerow(row)
        with (root / "logs/S.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(ci.LOG_COLUMNS)
            writer.writerow([2, 6., 5., .0001, 32])

    def test_export_and_collection_preserve_actual_rows(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(ci, "git_head", return_value="a" * 40):
            root = Path(folder)
            self.fixture(root)
            before = (root / "logs/S.csv").read_bytes()
            ci.export_run(root, "S", root / "bundles/run-S")
            ci.collect_runs(root, root / "bundles", ["S"])
            self.assertEqual(before, (root / "logs/S.csv").read_bytes())
            self.assertEqual(len(ci.read_rows(root / "runs.csv", ci.RUN_COLUMNS)), 1)

    def test_source_and_configuration_mismatches_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(ci, "git_head", return_value="a" * 40):
            root = Path(folder)
            self.fixture(root)
            ci.export_run(root, "S", root / "bundles/run-S")
            path = root / "bundles/run-S/manifest.json"
            original = json.loads(path.read_text())
            tampered = dict(original, source_commit="b" * 40)
            path.write_text(json.dumps(tampered))
            with self.assertRaisesRegex(ValueError, "source commit"):
                ci.collect_runs(root, root / "bundles", ["S"])
            tampered = dict(original, config={**original["config"], "max_steps": 3})
            path.write_text(json.dumps(tampered))
            with self.assertRaisesRegex(ValueError, "configuration"):
                ci.collect_runs(root, root / "bundles", ["S"])

    def test_log_summary_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(ci, "git_head", return_value="a" * 40):
            root = Path(folder)
            self.fixture(root)
            ci.export_run(root, "S", root / "bundles/run-S")
            path = root / "bundles/run-S/runs.csv"
            rows = ci.read_rows(path, ci.RUN_COLUMNS)
            rows[0]["best_val_loss"] = "1.0"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=ci.RUN_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, "validation loss"):
                ci.collect_runs(root, root / "bundles", ["S"])


if __name__ == "__main__":
    unittest.main()

