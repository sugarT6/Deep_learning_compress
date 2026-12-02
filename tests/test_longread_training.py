import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from longread_quality.data.cache import open_cache, scan_sources
from longread_quality.data.manifest import MANIFEST_SCHEMA
from longread_quality.model import ModelConfig
from longread_quality.training.batching import group_chunks, read_groups
from longread_quality.training.checkpoint import load_model
from longread_quality.training.trainer import TrainingConfig, train


def _cache(root: Path) -> Path:
    manifest = root / "sources.json"
    manifest.write_text(json.dumps({
        "schema": MANIFEST_SCHEMA,
        "sources": [
            {"id": split, "filename": f"{split}.fq", "split": split}
            for split in ("train", "validation")
        ],
    }))
    (root / "train.fq").write_bytes(b"@a\nACGTA\n+\n!~@IF\n@b\nTTTTTTTT\n+\nFF???|||\n")
    (root / "validation.fq").write_bytes(b"@c\nCCCCCCCCC\n+\nABCDEFGHI\n")
    scan_sources(root, manifest, cache_dir=root / "cache")
    return root / "cache"


class LongReadTrainingTests(unittest.TestCase):
    def test_chunk_context_and_targets_cover_whole_reads(self):
        with tempfile.TemporaryDirectory() as folder:
            source = open_cache(_cache(Path(folder)))[0]
            group, = read_groups([source], chunk_size=3, batch_tokens=6, max_batch_reads=4)
            chunks = list(group_chunks(group, chunk_size=3, batch_tokens=6, base_radius=1))
            np.testing.assert_array_equal(chunks[1][1][0], [2, 3, 0, 5, 5])
            targets = np.concatenate([quality for quality, _ in chunks], axis=1)
            self.assertEqual([quality.shape[1] for quality, _ in chunks], [3, 3, 2])
            for row, ref in enumerate(group):
                expected = ref.source.read(ref.index)[1]
                np.testing.assert_array_equal(targets[row, :ref.length], expected)
                self.assertTrue(np.all(targets[row, ref.length:] == 95))

    def test_checkpoint_after_cpu_training(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = ModelConfig(
                d_model=16, num_heads=2, num_layers=1, feedforward_dim=32,
                chunk_size=4, window=3,
            )
            expected = train(_cache(root), root / "run", config, TrainingConfig(max_steps=1))
            self.assertTrue(expected.is_file())
            self.assertTrue((expected.parent / "last.pt").is_file())
            model = load_model(expected, "cpu")
            self.assertEqual(model.config, config)
            self.assertFalse(model.training)
            row = json.loads((expected.parent / "metrics.jsonl").read_text())
            self.assertEqual(row["steps"], 1)
            self.assertEqual(row["train_symbols"], 13)
            self.assertEqual(row["validation_symbols_by_source"], {"validation": 9})
