"""Length-bucketed read groups with bounded training tensors."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np

from longread_quality.data.cache import CachedSource
from longread_quality.data.fastq import BASE_PAD_ID, Q_PAD_ID


@dataclass(frozen=True)
class ReadRef:
    source: CachedSource
    index: int
    length: int


def read_groups(
    sources: Sequence[CachedSource],
    *,
    chunk_size: int,
    batch_tokens: int,
    max_batch_reads: int,
    max_reads_per_source: int | None = None,
    shuffle: np.random.Generator | None = None,
) -> Iterator[list[ReadRef]]:
    buckets: dict[int, list[ReadRef]] = defaultdict(list)
    for source in sources:
        indices = np.flatnonzero(source.lengths)
        if shuffle is not None:
            shuffle.shuffle(indices)
        if max_reads_per_source is not None:
            indices = indices[:max_reads_per_source]
        for index in indices:
            length = int(source.lengths[index])
            bucket = (length - 1).bit_length()
            buckets[bucket].append(ReadRef(source, int(index), length))

    groups = []
    for bucket, refs in sorted(buckets.items()):
        if shuffle is not None:
            shuffle.shuffle(refs)
        tile_length = min(1 << bucket, chunk_size)
        group_size = min(max_batch_reads, max(1, batch_tokens // tile_length))
        for offset in range(0, len(refs), group_size):
            groups.append(refs[offset:offset + group_size])
    if shuffle is not None:
        shuffle.shuffle(groups)
    yield from groups


def group_chunks(
    group: Sequence[ReadRef],
    *,
    chunk_size: int,
    batch_tokens: int,
    base_radius: int,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (Q targets, symmetric base context) for contiguous aligned chunks."""
    reads = [ref.source.read(ref.index) for ref in group]
    max_length = max(ref.length for ref in group)
    max_width = max(1, batch_tokens // len(group))
    for chunk_start in range(0, max_length, chunk_size):
        chunk_stop = min(chunk_start + chunk_size, max_length)
        for start in range(chunk_start, chunk_stop, max_width):
            stop = min(start + max_width, chunk_stop)
            width = stop - start
            targets = np.full((len(group), width), Q_PAD_ID, dtype=np.uint8)
            context = np.full((len(group), width + 2 * base_radius), BASE_PAD_ID, dtype=np.uint8)
            for row, (bases, quality) in enumerate(reads):
                if start < quality.size:
                    target_stop = min(stop, quality.size)
                    targets[row, :target_stop - start] = quality[start:target_stop]
                base_start = max(0, start - base_radius)
                base_stop = min(stop + base_radius, bases.size)
                if base_start < base_stop:
                    start_offset = base_start - (start - base_radius)
                    end_offset = start_offset + (base_stop - base_start)
                    context[row, start_offset:end_offset] = bases[base_start:base_stop]
            yield targets, context
