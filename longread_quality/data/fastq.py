"""Stream four-line FASTQ records without changing their bytes."""

from __future__ import annotations

import gzip
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Union

import numpy as np

Q_ALPHABET_SIZE = 94
Q_BOS_ID = 94
Q_PAD_ID = 95
BASE_PAD_ID = 5
_PHRED_CHARACTERS = bytes(range(33, 127))
_BASE_LOOKUP = np.full(256, 4, dtype=np.uint8)
for _index, _base in enumerate(b"ACGT"):
    _BASE_LOOKUP[_base] = _index
    _BASE_LOOKUP[_base + 32] = _index


@dataclass(frozen=True)
class FastqRecord:
    header_line: bytes
    base_line: bytes
    plus_line: bytes
    bases: bytes
    quality: bytes
    quality_ending: bytes

    def to_bytes(self) -> bytes:
        return (
            self.header_line
            + self.base_line
            + self.plus_line
            + self.quality
            + self.quality_ending
        )


def split_line_ending(line: bytes) -> tuple[bytes, bytes]:
    if line.endswith(b"\r\n"):
        return line[:-2], b"\r\n"
    if line.endswith(b"\n"):
        return line[:-1], b"\n"
    return line, b""


def base_ids(bases: bytes) -> np.ndarray:
    """Map A/C/G/T case-insensitively; other symbols share the unknown ID."""
    return _BASE_LOOKUP[np.frombuffer(bases, dtype=np.uint8)]


def quality_ids(quality: bytes) -> np.ndarray:
    if quality.translate(None, _PHRED_CHARACTERS):
        raise ValueError("quality byte outside the Phred+33 range (ASCII 33–126)")
    return np.frombuffer(quality, dtype=np.uint8) - 33


def iter_fastq_records(stream, source: Union[str, Path]) -> Iterator[FastqRecord]:
    record_number = 0
    for header_line in stream:
        record_number += 1
        base_line = stream.readline()
        plus_line = stream.readline()
        quality_line = stream.readline()
        context = f"{source}, record {record_number}"
        if not (base_line and plus_line and quality_line):
            raise ValueError(f"{context}: incomplete four-line FASTQ record")
        if not header_line.startswith(b"@") or not plus_line.startswith(b"+"):
            raise ValueError(f"{context}: expected @ header and + separator")
        bases, _ = split_line_ending(base_line)
        quality, quality_ending = split_line_ending(quality_line)
        if len(bases) != len(quality):
            raise ValueError(
                f"{context}: sequence length {len(bases)} differs from quality length {len(quality)}"
            )
        if quality.translate(None, _PHRED_CHARACTERS):
            raise ValueError(f"{context}: quality byte outside ASCII 33–126")
        yield FastqRecord(header_line, base_line, plus_line, bases, quality, quality_ending)


def iter_fastq(path: Union[str, Path]) -> Iterator[FastqRecord]:
    """Read plain or gzip FASTQ according to magic bytes, in input order."""
    path = Path(path)
    with path.open("rb") as raw:
        if raw.peek(2)[:2] == b"\x1f\x8b":
            with gzip.GzipFile(fileobj=raw, mode="rb") as stream:
                yield from iter_fastq_records(stream, path)
        else:
            yield from iter_fastq_records(raw, path)
