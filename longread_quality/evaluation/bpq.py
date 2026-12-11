"""Measure actual C++ arithmetic payloads with FP32 causal, chunked predictions.

The output contains concatenated LAR1 arithmetic frames in stable read-length
order. It is a quality-stream benchmark, with no LRQ container or decoder path.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import hashlib
import json
from pathlib import Path
import struct
import sys
import time

import numpy as np
import torch

from longread_quality.coding.codec import _atomic_output
from longread_quality.coding.native import RangeEncoder
from longread_quality.coding.predict import coding_runtime, read_model, sha256_file
from longread_quality.coding.probability import logits_to_cdf
from longread_quality.data.fastq import (
    BASE_PAD_ID,
    Q_ALPHABET_SIZE,
    Q_PAD_ID,
    base_ids,
    iter_fastq,
    quality_ids,
)

ARITHMETIC_HEADER = struct.Struct("<4sQQ")


def read_all(path: Path):
    digest = hashlib.sha256()
    reads = []
    for record in iter_fastq(path):
        digest.update(record.to_bytes())
        reads.append((base_ids(record.bases), quality_ids(record.quality)))
    reads.sort(key=lambda pair: len(pair[1]))
    return reads, digest.hexdigest()


def encode_chunk(encoder, logits, targets, quant_rows):
    logits = logits.reshape(-1, Q_ALPHABET_SIZE)
    symbols = targets.T.ravel()
    encoded = 0
    for start in range(0, symbols.size, quant_rows):
        stop = start + quant_rows
        block = symbols[start:stop]
        valid = block != Q_PAD_ID
        if valid.all():
            cdf = logits_to_cdf(logits[start:stop])
        else:
            block = block[valid]
            if not block.size:
                continue
            cdf = logits_to_cdf(logits[start:stop][valid])
        encoder.encode(cdf, block)
        encoded += block.size
    return encoded


def encode_frame(model, reads, device, quant_rows, executor):
    lengths = np.asarray([len(quality) for _, quality in reads], dtype=np.int64)
    width = int(lengths.max())
    bases = np.full((len(reads), width), BASE_PAD_ID, dtype=np.uint8)
    targets = np.full((len(reads), width), Q_PAD_ID, dtype=np.uint8)
    for row, (base, quality) in enumerate(reads):
        size = lengths[row]
        bases[row, :size] = base
        targets[row, :size] = quality

    state = model.start_read(
        torch.as_tensor(bases, device=device, dtype=torch.long),
        torch.as_tensor(lengths, device=device, dtype=torch.long),
    )
    pending = None
    encoded = 0
    with RangeEncoder() as encoder:
        try:
            for start in range(0, width, model.config.chunk_size):
                goal = targets[:, start:start + model.config.chunk_size]
                outputs = model.forward_chunk(
                    state, torch.as_tensor(goal, device=device, dtype=torch.long)
                )
                logits = outputs.transpose(0, 1).contiguous().cpu().numpy()
                if pending is not None:
                    previous = pending
                    pending = None
                    encoded += previous.result()
                pending = executor.submit(encode_chunk, encoder, logits, goal, quant_rows)
        except BaseException:
            if pending is not None:
                wait((pending,))
            raise
        if pending is not None:
            encoded += pending.result()
        payload = encoder.finish()

    header, symbols, valid_bits = ARITHMETIC_HEADER.unpack_from(payload)
    if header != b"LAR1" or symbols != encoded or encoded != int(lengths.sum()):
        raise RuntimeError("arithmetic frame symbol count mismatch")
    if len(payload) != ARITHMETIC_HEADER.size + (valid_bits + 7) // 8:
        raise RuntimeError("arithmetic frame length mismatch")
    return payload, encoded, valid_bits


@torch.inference_mode()
def measure(args):
    started = time.monotonic()
    print(f"Loading checkpoint {args.checkpoint} on {args.device}", file=sys.stderr, flush=True)
    device, runtime_digest = coding_runtime(args.device)
    model_digest = sha256_file(args.checkpoint)
    model = read_model(args.checkpoint, device, model_digest)
    read_started = time.monotonic()
    print(f"Reading {args.input}", file=sys.stderr, flush=True)
    reads, input_digest = read_all(args.input)
    count_q = sum(len(quality) for _, quality in reads)
    if not count_q:
        raise ValueError("input has no quality symbols")
    if args.expected_reads is not None and len(reads) != args.expected_reads:
        raise ValueError(f"expected {args.expected_reads} reads but found {len(reads)}")
    if args.expected_q is not None and count_q != args.expected_q:
        raise ValueError(f"expected {args.expected_q} quality symbols but found {count_q}")

    encoding_started = time.monotonic()
    print(
        f"{model.config.variant}  {len(reads):,} reads, {count_q:,} Q "
        f"read in {encoding_started - read_started:.1f}s; encoding started",
        file=sys.stderr,
        flush=True,
    )
    payload_digest = hashlib.sha256()
    bytes_written = coded_q = arithmetic_bits = frames = 0
    displayed = encoding_started
    with _atomic_output(args.output_payload) as stream, ThreadPoolExecutor(max_workers=1) as executor:
        for start in range(0, len(reads), args.batch_reads):
            payload, symbols, bits = encode_frame(
                model, reads[start:start + args.batch_reads], device, args.quant_rows, executor
            )
            stream.write(payload)
            payload_digest.update(payload)
            bytes_written += len(payload)
            coded_q += symbols
            arithmetic_bits += bits
            frames += 1
            now = time.monotonic()
            if now - displayed >= 5 or coded_q == count_q:
                print(
                    f"{model.config.variant}  {coded_q:,}/{count_q:,} Q"
                    f"  {bytes_written:,} payload bytes",
                    file=sys.stderr,
                    flush=True,
                )
                displayed = now
        if coded_q != count_q or stream.tell() != bytes_written:
            raise RuntimeError("benchmark output count mismatch")

    seconds = time.monotonic() - started
    return {
        "format": "quality-only-concatenated-LAR1",
        "prediction": "fp32-causal-chunk-forward",
        "framing": "stable-read-length-sort-time-major",
        "variant": model.config.variant,
        "window": model.config.window,
        "chunk_size": model.config.chunk_size,
        "batch_reads": args.batch_reads,
        "reads": len(reads),
        "quality_symbols": coded_q,
        "arithmetic_frames": frames,
        "quality_payload_bytes": bytes_written,
        "arithmetic_valid_bits": arithmetic_bits,
        "quality_bpq": 8 * bytes_written / coded_q,
        "fastq_sha256": input_digest,
        "checkpoint_sha256": model_digest.hex(),
        "payload_sha256": payload_digest.hexdigest(),
        "runtime_sha256": runtime_digest.hex(),
        "device": str(device),
        "torch_version": str(torch.__version__),
        "seconds": seconds,
        "checkpoint_setup_seconds": read_started - started,
        "input_load_seconds": encoding_started - read_started,
        "quality_symbols_per_second": coded_q / seconds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_payload", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-reads", type=int, default=32)
    parser.add_argument("--quant-rows", type=int, default=4096)
    parser.add_argument("--expected-reads", type=int)
    parser.add_argument("--expected-q", type=int)
    args = parser.parse_args()
    if args.batch_reads < 1 or args.quant_rows < 1:
        parser.error("batch-reads and quant-rows must be positive")
    print(json.dumps(measure(args), indent=2), flush=True)


if __name__ == "__main__":
    main()
