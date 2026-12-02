"""Streaming FASTQ encoding and decoding, with independent arithmetic frames."""

import gzip
import hashlib
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from longread_quality.data.fastq import iter_fastq, quality_ids

from .container import (
    CONSTANT_FRAME,
    FOOTER,
    IDENTITY,
    MAX_FRAME_READS,
    MODEL_FRAME,
    ZERO_HASH,
    Frame,
    read_frame,
    read_identity,
    write_footer,
    write_frame,
    write_identity,
)
from .native import RangeDecoder, RangeEncoder
from .predict import QualityPrediction, coding_runtime, read_model, sha256_file

DEFAULT_FRAME_Q = 131072
DEFAULT_FRAME_READS = 32


@contextmanager
def _atomic_output(destination):
    destination = Path(destination)
    if os.path.lexists(destination):
        raise FileExistsError(f"output already exists: {destination}")
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=destination.parent, prefix=f".{destination.name}.", delete=False
    ) as output:
        temporary = Path(output.name)
        try:
            yield output
            output.flush()
            output.close()
            os.link(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)


def _batches(records, frame_q, frame_reads):
    if frame_q < 1 or not 1 <= frame_reads <= MAX_FRAME_READS:
        raise ValueError("invalid frame Q or read limit")
    batch = []
    total = width = 0
    for record in records:
        length = len(record.bases)
        next_width = max(width, length)
        if batch and (
            len(batch) == frame_reads or total + length > frame_q
            or next_width * (len(batch) + 1) > 2 * frame_q
        ):
            yield batch
            batch = []
            total = width = 0
        batch.append(record)
        total += length
        width = max(width, length)
    if batch:
        yield batch


def _constant_symbol(records):
    symbol = b""
    for record in records:
        quality = record.quality
        if quality:
            if not symbol:
                symbol = quality[:1]
            if quality.count(symbol) != len(quality):
                return None
    return symbol


def _encode_quality(model, records, device, progress):
    with torch.inference_mode(), RangeEncoder() as coder:
        prediction = QualityPrediction.start(model, records, device)
        qualities = [quality_ids(record.quality) for record in records]
        processed = 0
        for position, rows in prediction.positions():
            symbols = np.fromiter(
                (qualities[row][position] for row in rows), dtype=np.int64, count=len(rows)
            )
            cdf = prediction.cdf(rows)
            coder.encode(cdf, symbols)
            prediction.advance(rows, symbols)
            processed += len(rows)
            if position % 256 == 0:
                progress(processed)
        return coder.finish()


def _decode_quality(model, frame, device, progress):
    if frame.kind == CONSTANT_FRAME:
        symbol = frame.quality_payload
        if symbol and not 33 <= symbol[0] <= 126:
            raise ValueError("invalid constant FASTQ quality byte")
        return [symbol * len(record.bases) for record in frame.records]

    with torch.inference_mode(), RangeDecoder(frame.quality_payload) as coder:
        if coder.symbol_count != frame.quality_count:
            raise ValueError("arithmetic stream and frame quality counts differ")
        prediction = QualityPrediction.start(model, frame.records, device)
        qualities = [bytearray(len(record.bases)) for record in frame.records]
        processed = 0
        for position, rows in prediction.positions():
            symbols = coder.decode(prediction.cdf(rows))
            for row, symbol in zip(rows, symbols):
                qualities[row][position] = int(symbol) + 33
            prediction.advance(rows, symbols)
            processed += len(rows)
            if position % 256 == 0:
                progress(processed)
        coder.finish()
    return qualities


def _records_bytes(record, quality):
    return record.header_line, record.base_line, record.plus_line, quality, record.quality_ending


@dataclass
class _Counts:
    frames: int = 0
    neural_frames: int = 0
    reads: int = 0
    qualities: int = 0
    payload_bytes: int = 0
    side_bytes: int = 0
    framing_bytes: int = IDENTITY.size + 1 + FOOTER.size

    def add(self, kind, reads, qualities, payload_bytes, side_bytes, framing_bytes):
        self.frames += 1
        self.neural_frames += kind == MODEL_FRAME
        self.reads += reads
        self.qualities += qualities
        self.payload_bytes += payload_bytes
        self.side_bytes += side_bytes
        self.framing_bytes += framing_bytes

    def verify(self, footer, digest):
        if footer != (self.frames, self.reads, self.qualities, digest):
            raise ValueError("long-read container footer or reconstructed FASTQ SHA256 mismatch")

    def report(self, started, digest):
        elapsed = time.monotonic() - started
        return {
            "frames": self.frames,
            "neural_frames": self.neural_frames,
            "constant_frames": self.frames - self.neural_frames,
            "reads": self.reads,
            "quality_symbols": self.qualities,
            "quality_payload_bytes": self.payload_bytes,
            "fastq_side_bytes": self.side_bytes,
            "container_framing_bytes": self.framing_bytes,
            "container_bytes": self.payload_bytes + self.side_bytes + self.framing_bytes,
            "quality_bpq": 8 * self.payload_bytes / self.qualities if self.qualities else None,
            "net_quality_bpq": (
                8 * (self.payload_bytes + self.framing_bytes) / self.qualities
                if self.qualities else None
            ),
            "fastq_sha256": digest.hex(),
            "seconds": elapsed,
            "quality_symbols_per_second": self.qualities / max(elapsed, 1e-9),
        }


class _Progress:
    def __init__(self, action, enabled):
        self.action = action
        self.enabled = enabled
        self.previous = 0.0

    def update(self, counts, done=False, *, current_q=0):
        now = time.monotonic()
        if self.enabled and (done or now - self.previous >= 1):
            print(
                f"\r{self.action}  {counts.reads:,} reads  {counts.qualities + current_q:,} Q",
                file=sys.stderr, end="\n" if done else "", flush=True,
            )
            self.previous = now


def encode_file(
    source, destination, checkpoint=None, *, device="cpu",
    frame_q=DEFAULT_FRAME_Q, frame_reads=DEFAULT_FRAME_READS, progress=False,
):
    started = time.monotonic()
    counts = _Counts()
    display = _Progress("Encode", progress)
    digest = hashlib.sha256()
    model_sha = runtime_sha = ZERO_HASH
    if checkpoint is not None:
        device, runtime_sha = coding_runtime(device)
        model_sha = sha256_file(checkpoint)
    model = None

    with _atomic_output(destination) as output:
        write_identity(output, model_sha, runtime_sha)
        for records in _batches(iter_fastq(source), frame_q, frame_reads):
            symbol = _constant_symbol(records)
            if symbol is None:
                if checkpoint is None:
                    raise ValueError("a checkpoint is required for non-constant quality frames")
                if model is None:
                    model = read_model(checkpoint, device, model_sha)
                kind = MODEL_FRAME
                payload = _encode_quality(
                    model, records, device, lambda q: display.update(counts, current_q=q)
                )
            else:
                kind, payload = CONSTANT_FRAME, symbol
            side, framing = write_frame(output, kind, records, payload)
            for record in records:
                for part in _records_bytes(record, record.quality):
                    digest.update(part)
            counts.add(kind, len(records), sum(len(r.bases) for r in records), len(payload),
                       side, framing)
            display.update(counts)
        write_footer(output, counts.frames, counts.reads, counts.qualities, digest.digest())
    display.update(counts, done=True)
    return counts.report(started, digest.digest())


def _restore_archive(source, output, checkpoint, device, counts, display):
    digest = hashlib.sha256()
    model_sha, runtime_sha = read_identity(source)
    model = None
    while True:
        frame = read_frame(source)
        if not isinstance(frame, Frame):
            counts.verify(frame, digest.digest())
            return digest.digest()
        if frame.kind == MODEL_FRAME and model is None:
            if checkpoint is None or model_sha == ZERO_HASH:
                raise ValueError("a matching checkpoint is required for neural quality frames")
            device, selected_runtime = coding_runtime(device)
            if selected_runtime != runtime_sha:
                raise ValueError("numerical runtime does not match the long-read container")
            model = read_model(checkpoint, device, model_sha)
        qualities = _decode_quality(
            model, frame, device, lambda q: display.update(counts, current_q=q)
        )
        for record, quality in zip(frame.records, qualities):
            for part in _records_bytes(record, quality):
                digest.update(part)
                output.write(part)
        counts.add(frame.kind, len(frame.records), frame.quality_count,
                   len(frame.quality_payload), frame.side_bytes, frame.framing_bytes)
        display.update(counts)


def decode_file(source, destination, checkpoint=None, *, device="cpu", progress=False):
    started = time.monotonic()
    counts = _Counts()
    display = _Progress("Decode", progress)
    with open(source, "rb") as stream, _atomic_output(destination) as output:
        if Path(destination).suffix == ".gz":
            with gzip.GzipFile(filename="", fileobj=output, mode="wb", mtime=0) as compressed:
                digest = _restore_archive(stream, compressed, checkpoint, device, counts, display)
        else:
            digest = _restore_archive(stream, output, checkpoint, device, counts, display)
    display.update(counts, done=True)
    return counts.report(started, digest)
