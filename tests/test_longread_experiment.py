import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from longread_quality.experiments.config import PROJECT
from longread_quality.experiments.workflow import execute, initialize


class ExperimentWorkflowTests(unittest.TestCase):
    def test_config_drives_training_and_actual_bpq_roadbook(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "longread_quality").symlink_to(PROJECT / "longread_quality", target_is_directory=True)
            (root / "development.fastq").write_bytes(b"@read\nACGT\n+\n!I[~\n" * 10)
            (root / "holdout.fastq").write_bytes(b"@held\nCCAT\n+\nI?!~\n")
            (root / "sources.json").write_text(json.dumps({
                "schema": "longread-quality-sources-v1",
                "sources": [
                    {"id": "development", "filename": "development.fastq", "split": "train_validation"},
                    {"id": "holdout", "filename": "holdout.fastq", "split": "test"},
                ],
            }))
            config = root / "config.json"
            config.write_text(json.dumps({
                "name": "roadbook_smoke", "title": "ONT roadbook smoke", "purpose": "Exercise the workflow.",
                "data": {"root": str(root), "manifest": str(root / "sources.json")},
                "model": {"d_model": 8, "num_heads": 2, "num_layers": 1,
                          "feedforward_dim": 16, "chunk_size": 4},
                "variants": {"A": {"window": 4}},
                "training": {"epochs": 2, "batch_tokens": 16, "max_batch_reads": 4},
            }))
            with patch("longread_quality.experiments.workflow.PROJECT", root):
                run = initialize(config)
            roadbook = run / "experiment_roadbook.md"
            self.assertIn("待运行", roadbook.read_text())
            execute(run, "train", "A")
            execute(run, "evaluate", "A")
            training = json.loads((run / "A/training/status.json").read_text())
            self.assertEqual(training["complete_epochs"], 2)
            self.assertEqual(training["latest_epoch"]["train_reads"], 9)
            self.assertEqual(training["latest_epoch"]["validation_reads"], 1)
            result = json.loads((run / "A/test/holdout/result.json").read_text())
            self.assertEqual(result["quality_symbols"], 4)
            self.assertEqual(result["format"], "quality-only-concatenated-LAR1")
            self.assertIn(f'{result["quality_bpq"]:.4f}', roadbook.read_text())
            self.assertIn("已完成 | 2 / 2", roadbook.read_text())
