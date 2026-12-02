"""Exercise the real C++ entropy path and the versioned FASTQ container."""

from contextlib import redirect_stderr
from io import StringIO
import gzip
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from longread_quality.coding.codec import decode_file, encode_file
from longread_quality.coding.container import CHECKSUM, FRAME_HEADER, IDENTITY
from longread_quality.coding.predict import QualityPrediction
from longread_quality.coding.probability import logits_to_cdf
from longread_quality.model import ModelConfig, QualityTransformer
from longread_quality.training.checkpoint import save_checkpoint


class CodecTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)

    def checkpoint(self, variant):
        torch.manual_seed(101)
        model = QualityTransformer(ModelConfig(
            variant=variant, d_model=16, num_heads=2, num_layers=2,
            feedforward_dim=24, window=5, chunk_size=8,
            summary_dim=16, summary_heads=2, summary_history=3,
        ))
        path = self.path / f"{variant}.pt"
        save_checkpoint(path, model, epoch=1, steps=4, validation_bits_per_q=5.0)
        return path

    def test_model_round_trip_across_chunks_and_read_lanes(self):
        records = (
            b"@r0 identifier\r\n" + b"acGTNrv" * 4 + b"\r\n+copied id\r\n"
            + bytes(range(99, 127)) + b"\r\n"
            + b"@empty\n\n+empty\n\n"
            + b"@r2\n" + b"GTT" * 4 + b"\n+\n"
            + b"!#?$%&'()*+~"
        )
        raw = self.path / "source.fastq.gz"
        raw.write_bytes(gzip.compress(records))
        for variant in ("A", "B", "C", "D"):
            with self.subTest(variant=variant):
                checkpoint = self.checkpoint(variant)
                archive = self.path / f"{variant}.lrq"
                restored = self.path / f"{variant}.fastq.gz"
                original_cdf = QualityPrediction.cdf
                emitted = []

                def capture(prediction, rows):
                    cdf = original_cdf(prediction, rows)
                    emitted.append(cdf)
                    return cdf

                with patch.object(QualityPrediction, "cdf", capture):
                    with redirect_stderr(StringIO()) as progress:
                        encoded = encode_file(raw, archive, checkpoint, progress=True)
                    self.assertIn("40 Q", progress.getvalue())
                    expected_cdf, emitted = emitted, []
                    decoded = decode_file(archive, restored, checkpoint)
                np.testing.assert_array_equal(np.concatenate(emitted), np.concatenate(expected_cdf))
                self.assertEqual(gzip.decompress(restored.read_bytes()), records)
                self.assertEqual(encoded["neural_frames"], 1)
                self.assertEqual(decoded["neural_frames"], 1)
                self.assertEqual(encoded["container_bytes"], archive.stat().st_size)
                self.assertEqual(encoded["fastq_sha256"], hashlib.sha256(records).hexdigest())
                self.assertEqual(encoded["quality_bpq"], decoded["quality_bpq"])

    def test_constant_long_read_is_checkpoint_independent(self):
        length = 200003
        original = self.path / "constant.fastq"
        original.write_bytes(b"@long\n" + b"N" * length + b"\n+\n" + b"~" * length + b"\n")
        archive = self.path / "constant.lrq"
        output = self.path / "constant.restored.fastq"
        result = encode_file(original, archive, frame_q=32768)
        decode_file(archive, output)
        self.assertEqual(result["quality_payload_bytes"], 1)
        self.assertEqual(result["constant_frames"], 1)
        self.assertEqual(output.read_bytes(), original.read_bytes())

    def test_truncated_corrupt_and_wrong_checkpoint_leave_no_output(self):
        original = self.path / "source.fastq"
        original.write_bytes(b"@r0\nACGTACGT\n+\n!~!~!~!~\n")
        archive = self.path / "test.lrq"
        checkpoint = self.checkpoint("A")
        encode_file(original, archive, checkpoint)
        original_archive = archive.read_bytes()
        output = self.path / "restored.fastq"
        with self.assertRaisesRegex(ValueError, "SHA256"):
            decode_file(archive, output, self.checkpoint("B"))
        self.assertFalse(output.exists())
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            decode_file(archive, output)
        self.assertFalse(output.exists())
        corrupted = bytearray(original_archive)
        corrupted[IDENTITY.size + 1 + FRAME_HEADER.size + CHECKSUM.size] ^= 1
        archive.write_bytes(corrupted)
        with self.assertRaisesRegex(ValueError, "CRC"):
            decode_file(archive, output, checkpoint)
        self.assertFalse(output.exists())
        archive.write_bytes(original_archive[:-1])
        with self.assertRaisesRegex(ValueError, "truncated"):
            decode_file(archive, output, checkpoint)
        self.assertFalse(output.exists())

    def test_framed_output_exists_and_empty_fastq(self):
        raw = self.path / "empty.fastq"
        raw.touch()
        archive = self.path / "empty.lrq"
        result = encode_file(raw, archive)
        with self.assertRaises(FileExistsError):
            encode_file(raw, archive)
        restored = self.path / "restored.fastq"
        decode_file(archive, restored)
        self.assertEqual(restored.read_bytes(), b"")
        self.assertEqual(result["frames"], 0)
        self.assertIsNone(result["quality_bpq"])

    def test_integer_cdf_assigns_positive_intervals(self):
        logits = np.zeros((2, 94), dtype=np.float32)
        logits[0, 0] = 10000
        logits[0, 1] = -10000
        cdf = logits_to_cdf(logits)
        self.assertEqual(cdf.shape, (2, 95))
        self.assertTrue((cdf[:, 0] == 0).all())
        self.assertTrue((cdf[:, -1] <= 65536).all())
        self.assertTrue((np.diff(cdf, axis=1) > 0).all())
        with self.assertRaisesRegex(ValueError, "non-finite"):
            logits[0, 0] = np.nan
            logits_to_cdf(logits)


if __name__ == "__main__":
    unittest.main()
