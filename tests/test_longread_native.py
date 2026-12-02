import hashlib
import struct
import unittest

import numpy as np

from longread_quality.coding.native import RangeCodingError, RangeDecoder, RangeEncoder


class NativeArithmeticTest(unittest.TestCase):
    def test_batched_stream_matches_reference_vector(self):
        rows = np.arange(500, dtype=np.int64)
        classes = np.arange(94, dtype=np.int64)
        frequencies = 1 + (157 * rows[:, None] + 193 * classes + 43 * rows[:, None] * classes) % 399
        frequencies[100:200] = 1
        frequencies[100:200, 3] = 65536 - 93
        cdfs = np.c_[np.zeros(len(frequencies), dtype=np.int64), frequencies.cumsum(axis=1)]
        symbols = (57 * rows + rows**2) % len(classes)
        symbols[100:200] = 2

        with RangeEncoder() as encoder:
            encoder.encode(cdfs[:211], symbols[:211])
            encoder.encode(cdfs[211:], symbols[211:])
            payload = encoder.finish()

        # Golden arithmetic body from the independent scalar reference at 8e54136.
        self.assertEqual(struct.unpack_from("<4sQQ", payload), (b"LAR1", 500, 4405))
        self.assertEqual(
            hashlib.sha256(payload[20:]).hexdigest(),
            "43474850a0a752a9de24b19152a87d81cbd7c936476d415c204de3ceac9f9437",
        )

        with RangeDecoder(payload) as decoder:
            recovered = np.concatenate([decoder.decode(cdfs[:83]), decoder.decode(cdfs[83:])])
            decoder.finish()
        np.testing.assert_array_equal(recovered, symbols)

    def test_empty_and_deterministic_streams(self):
        cdf = np.array([[0, 0, 65536, 65536]], dtype=np.uint32)
        with RangeEncoder() as encoder:
            empty = encoder.finish()
            self.assertEqual(encoder.finish(), empty)
            with self.assertRaises(RangeCodingError):
                encoder.encode(cdf, [1])
        with self.assertRaises(RangeCodingError):
            encoder.finish()
        with RangeDecoder(empty) as decoder:
            self.assertEqual(len(decoder.decode(cdf[:0])), 0)
            decoder.finish()
        with RangeEncoder() as encoder:
            encoder.encode(cdf, [1])
            known = encoder.finish()
        self.assertEqual(struct.unpack_from("<4sQQ", known), (b"LAR1", 1, 2))
        with RangeDecoder(known) as decoder:
            with self.assertRaises(RangeCodingError):
                decoder.finish()
            np.testing.assert_array_equal(decoder.decode(cdf), [1])
            decoder.finish()

    def test_consecutive_underflow_shifts(self):
        cdfs = np.tile([0, 16384, 49152, 65536], (1024, 1))
        symbols = np.ones(len(cdfs), dtype=np.int64)
        with RangeEncoder() as encoder:
            encoder.encode(cdfs, symbols)
            payload = encoder.finish()
        self.assertEqual(struct.unpack_from("<4sQQ", payload), (b"LAR1", 1024, 1026))
        with RangeDecoder(payload) as decoder:
            np.testing.assert_array_equal(decoder.decode(cdfs), symbols)
            decoder.finish()

    def test_invalid_batch_does_not_advance_coder(self):
        cdfs = np.array([[0, 1, 65536], [0, 1, 65536]], dtype=np.int64)
        bad = cdfs.copy()
        bad[1, 1] = 65537
        with RangeEncoder() as encoder:
            with self.assertRaises(RangeCodingError):
                encoder.encode(bad, [0, 0])
            with self.assertRaises(RangeCodingError):
                encoder.encode(cdfs, [0, -1])
            encoder.encode(cdfs, [0, 1])
            payload = encoder.finish()
        with RangeDecoder(payload) as decoder:
            with self.assertRaises(RangeCodingError):
                decoder.decode(bad)
            self.assertEqual(decoder.decoded_count, 0)
            np.testing.assert_array_equal(decoder.decode(cdfs), [0, 1])
            with self.assertRaises(RangeCodingError):
                decoder.decode(cdfs[:1])
            decoder.finish()

    def test_invalid_framing_and_padding(self):
        with RangeEncoder() as encoder:
            encoder.encode(np.array([[0, 65536]]), [0])
            payload = encoder.finish()
        invalid_payloads = [
            payload[:-1],
            payload + b"\0",
            b"LAR0" + payload[4:],
            payload[:-1] + bytes([payload[-1] | 1]),
            struct.pack("<4sQQ", b"LAR1", 0, 2) + payload[20:],
        ]
        for invalid in invalid_payloads:
            with self.subTest(payload=invalid), self.assertRaises(RangeCodingError):
                RangeDecoder(invalid)
