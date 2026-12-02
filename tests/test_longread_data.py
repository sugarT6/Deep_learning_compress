import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from longread_quality.data.cache import open_cache, scan_sources
from longread_quality.data.fastq import base_ids, iter_fastq, quality_ids
from longread_quality.data.manifest import MANIFEST_SCHEMA, load_manifest


class LongReadDataTests(unittest.TestCase):
    def test_preserve_raw_fields_and_phred_endpoints(self):
        content = b"@read one\r\naCgN\n+metadata\r\n!~@?\r\n@read two\nT\n+\nQ"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.unknown"
            path.write_bytes(gzip.compress(content))
            first, second = iter_fastq(path)
            self.assertEqual(first.base_line, b"aCgN\n")
            self.assertEqual(first.quality_ending, b"\r\n")
            self.assertEqual(second.quality_ending, b"")
            self.assertEqual(first.to_bytes() + second.to_bytes(), content)
            np.testing.assert_array_equal(base_ids(first.bases), [0, 1, 2, 4])
            np.testing.assert_array_equal(quality_ids(first.quality), [0, 93, 31, 30])

    def test_rejects_invalid_records_with_context(self):
        cases = (
            (b"@read\nAC\n+\n", "incomplete"),
            (b"@read\nAC\n?\nAB\n", "expected @ header"),
            (b"@read\nAC\n+\nA\n", "differs from quality length"),
            (b"@read\nAC\n+\n A\n", "outside ASCII"),
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.fq"
            for body, error in cases:
                with self.subTest(error=error):
                    path.write_bytes(body)
                    with self.assertRaisesRegex(ValueError, f"record 1: .*{error}"):
                        list(iter_fastq(path))

    def test_run_group_cannot_cross_splits(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = Path(folder) / "sources.json"
            manifest.write_text(json.dumps({
                "schema": MANIFEST_SCHEMA,
                "sources": [
                    {"id": "a", "filename": "a.fq", "split": "train", "group": "same"},
                    {"id": "b", "filename": "b.fq", "split": "validation", "group": "same"},
                ],
            }))
            with self.assertRaisesRegex(ValueError, "spans multiple splits"):
                load_manifest(manifest)

    def test_cache_matches_flat_reads_and_preserves_heldout_role(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "sources.json"
            manifest.write_text(json.dumps({
                "schema": MANIFEST_SCHEMA,
                "sources": [
                    {"id": split, "filename": f"{split}.fq", "split": split}
                    for split in ("train", "validation", "test", "benchmark")
                ],
            }))
            for split in ("train", "validation", "test", "benchmark"):
                (root / f"{split}.fq").write_bytes(b"@one\nACG\n+\n!~~\n@two\nTN\n+\n??\n")
            cache_dir = root / "cache"
            profile = scan_sources(root, manifest, cache_dir=cache_dir)
            self.assertEqual([row["split"] for row in profile["sources"]],
                             ["train", "validation", "test", "benchmark"])
            self.assertEqual([row["cached"] for row in profile["sources"]],
                             [True, True, False, False])
            train, val = open_cache(cache_dir)
            self.assertEqual(val.split, "validation")
            np.testing.assert_array_equal(train.offsets, [0, 3, 5])
            self.assertIsInstance(train.bases, np.memmap)
            bases, quality = train.read(1)
            np.testing.assert_array_equal(bases, [3, 4])
            np.testing.assert_array_equal(quality, [30, 30])
            with self.assertRaises(FileExistsError):
                scan_sources(root, manifest, cache_dir=cache_dir)


if __name__ == "__main__":
    unittest.main()
