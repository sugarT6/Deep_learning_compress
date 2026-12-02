import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from longread_quality.data.cache import open_cache, repartition_cache, scan_sources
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

    def test_train_validation_views_use_disjoint_whole_reads(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "sources.json"
            manifest.write_text(json.dumps({
                "schema": MANIFEST_SCHEMA,
                "sources": [{"id": "a", "filename": "a.fq", "split": "train_validation"}],
            }))
            records = [
                f"@{index}\n{'A' * index}\n+\n{chr(33 + index) * index}\n"
                for index in range(1, 11)
            ]
            (root / "a.fq").write_text("".join(records))
            profile = scan_sources(root, manifest, cache_dir=root / "cache")
            self.assertEqual(
                profile["sources"][0]["partitions"],
                {
                    "train": {"start_read": 0, "stop_read": 9, "read_count": 9, "quality_count": 45},
                    "validation": {
                        "start_read": 9, "stop_read": 10, "read_count": 1, "quality_count": 10,
                    },
                },
            )
            train, validation = open_cache(root / "cache")
            self.assertTrue(train.partitioned and validation.partitioned)
            self.assertEqual((train.id, validation.id), ("a", "a"))
            self.assertEqual((train.split, validation.split), ("train", "validation"))
            np.testing.assert_array_equal(train.read(8)[1], [9] * 9)
            np.testing.assert_array_equal(validation.read(0)[1], [10] * 10)
            np.testing.assert_array_equal(validation.offsets, [0, 10])
            with self.assertRaises(IndexError):
                train.read(9)

            profile["sources"][0]["partitions"]["validation"]["start_read"] = 8
            (root / "cache" / "manifest.json").write_text(json.dumps(profile))
            with self.assertRaisesRegex(ValueError, "invalid read partitions"):
                open_cache(root / "cache")

    def test_repartition_legacy_cache_reuses_offsets_and_bq_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "sources.json"
            source = {"id": "a", "filename": "a.fq", "split": "train"}
            input_manifest = {"schema": MANIFEST_SCHEMA, "sources": [source]}
            manifest.write_text(json.dumps(input_manifest))
            fastq = root / "a.fq"
            fastq.write_bytes(b"@read\nA\n+\n!\n" * 10)
            old_cache = root / "old"
            old_profile = scan_sources(root, manifest, cache_dir=old_cache)
            old_profile["schema"] = "longread-quality-cache-v1"
            (old_cache / "manifest.json").write_text(json.dumps(old_profile))
            source["split"] = "train_validation"
            manifest.write_text(json.dumps(input_manifest))
            fastq.unlink()

            new_cache = root / "new"
            repartition_cache(old_cache, new_cache, manifest)
            for name in ("bases.bin", "quality.bin", "read_offsets.npy"):
                self.assertTrue((old_cache / "a" / name).samefile(new_cache / "a" / name))
            self.assertEqual([len(source) for source in open_cache(new_cache)], [9, 1])
            self.assertEqual([len(source) for source in open_cache(old_cache)], [10])


if __name__ == "__main__":
    unittest.main()
