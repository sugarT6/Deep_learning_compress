"""Prepare memory-mapped B/Q arrays without padding, indexed by read offsets."""

from __future__ import annotations

import json
import os
from contextlib import ExitStack, contextmanager
from copy import copy
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

import numpy as np

from .fastq import Q_ALPHABET_SIZE, base_ids, iter_fastq, quality_ids
from .manifest import DEFAULT_MANIFEST, TRAIN_VALIDATION, Source, load_manifest

CACHE_SCHEMA = "longread-quality-cache-v2"
_CACHE_SPLITS = frozenset({"train", "validation", TRAIN_VALIDATION})
_CACHE_FILES = ("bases.bin", "quality.bin", "read_offsets.npy")


def _partitions(offsets) -> dict:
    read_count = len(offsets) - 1
    boundary = read_count * 9 // 10
    return {
        split: {
            "start_read": start,
            "stop_read": stop,
            "read_count": stop - start,
            "quality_count": int(offsets[stop] - offsets[start]),
        }
        for split, start, stop in (
            ("train", 0, boundary),
            ("validation", boundary, read_count),
        )
    }


def _profile_with_partitions(profile: dict, offsets) -> dict:
    if profile["split"] == TRAIN_VALIDATION:
        profile["partitions"] = _partitions(offsets)
    return profile


@contextmanager
def _staging_cache(cache_dir: Path):
    cache_dir = Path(cache_dir).absolute()
    if cache_dir.exists() or cache_dir.is_symlink():
        raise FileExistsError(f"cache directory already exists: {cache_dir}")
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{cache_dir.name}.", dir=cache_dir.parent) as staging:
        catalog = Path(staging) / "cache"
        catalog.mkdir()
        yield catalog
        catalog.rename(cache_dir)


def _write_manifest(catalog: Path, manifest: dict) -> None:
    (catalog / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def _read_manifest(cache_dir: Path) -> dict:
    with (cache_dir / "manifest.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict) or manifest.get("schema") not in (
        "longread-quality-cache-v1", CACHE_SCHEMA
    ):
        raise ValueError("unsupported cache schema, run data prepare first")
    return manifest


def _scan_source(
    source: Source,
    source_path: Path,
    target: Optional[Path],
    limit_reads: Optional[int],
) -> dict:
    offsets = [0]
    histogram = np.zeros(Q_ALPHABET_SIZE, dtype=np.int64)
    min_length = None
    max_length = 0

    with ExitStack() as stack:
        records = iter_fastq(source_path)
        stack.callback(records.close)
        if limit_reads is not None:
            records = islice(records, limit_reads)

        if target is not None:
            target.mkdir()
            bases_file = stack.enter_context((target / "bases.bin").open("wb"))
            quality_file = stack.enter_context((target / "quality.bin").open("wb"))

        for record in records:
            quality = quality_ids(record.quality)
            length = quality.size
            offsets.append(offsets[-1] + length)
            histogram += np.bincount(quality, minlength=Q_ALPHABET_SIZE)
            min_length = length if min_length is None else min(min_length, length)
            max_length = max(max_length, length)
            if target is not None:
                bases_file.write(base_ids(record.bases).tobytes())
                quality_file.write(quality.tobytes())

    if target is not None:
        np.save(target / "read_offsets.npy", np.asarray(offsets, dtype=np.uint64))

    alphabet = np.flatnonzero(histogram).tolist()
    profile = {
        **asdict(source),
        "cached": target is not None,
        "read_count": len(offsets) - 1,
        "quality_count": offsets[-1],
        "min_read_length": min_length,
        "max_read_length": max_length,
        "quality_alphabet": alphabet,
        "quality_histogram": histogram.tolist(),
        "constant_quality": alphabet[0] if len(alphabet) == 1 else None,
    }
    return _profile_with_partitions(profile, offsets)


def scan_sources(
    data_root: Path,
    manifest: Path = DEFAULT_MANIFEST,
    *,
    cache_dir: Optional[Path] = None,
    limit_reads: Optional[int] = None,
) -> dict:
    if limit_reads is not None and limit_reads < 1:
        raise ValueError("limit_reads must be positive")
    data_root = Path(data_root).resolve()
    paths = []
    seen_inodes = set()
    for source in load_manifest(manifest):
        path = data_root / source.filename
        stat = path.stat()
        if not path.is_file():
            raise ValueError(f"input FASTQ is not a regular file: {path}")
        inode = (stat.st_dev, stat.st_ino)
        if inode in seen_inodes:
            raise ValueError(f"manifest references the same FASTQ more than once: {path}")
        seen_inodes.add(inode)
        paths.append((source, path))

    manifest_data = {
        "schema": CACHE_SCHEMA,
        "data_root": str(data_root),
        "limit_reads_per_source": limit_reads,
    }
    if cache_dir is None:
        manifest_data["sources"] = [
            _scan_source(source, path, None, limit_reads) for source, path in paths
        ]
        return manifest_data

    with _staging_cache(cache_dir) as catalog:
        manifest_data["sources"] = [
            _scan_source(
                source,
                path,
                catalog / source.id if source.split in _CACHE_SPLITS else None,
                limit_reads,
            )
            for source, path in paths
        ]
        _write_manifest(catalog, manifest_data)
    return manifest_data


class CachedSource:
    """Read-only memory maps for a source previously prepared by scan_sources."""

    def __init__(self, directory: Path, metadata: dict):
        self.id = metadata["id"]
        self.filename = metadata["filename"]
        self.split = metadata["split"]
        self.group = metadata["group"]
        self.partitioned = False
        self.constant_quality = metadata["constant_quality"]
        self.offsets = np.load(directory / "read_offsets.npy", mmap_mode="r", allow_pickle=False)
        if (
            self.offsets.dtype != np.uint64
            or self.offsets.ndim != 1
            or self.offsets.size != metadata["read_count"] + 1
            or not self.offsets.size
            or self.offsets[0] != 0
            or self.offsets[-1] != metadata["quality_count"]
            or np.any(self.offsets[:-1] > self.offsets[1:])
        ):
            raise ValueError(f"invalid read offsets for source {self.id!r}")

        self.lengths = np.diff(self.offsets)
        total = int(self.offsets[-1])
        self.bases = self._read_flat_array(directory / "bases.bin", total)
        self.quality = self._read_flat_array(directory / "quality.bin", total)

    def _partition_views(self, metadata: dict) -> list[CachedSource]:
        partitions = _partitions(self.offsets)
        if partitions != metadata.get("partitions"):
            raise ValueError(f"invalid read partitions for source {self.id!r}")
        views = []
        for split, bounds in partitions.items():
            start = bounds["start_read"]
            stop = bounds["stop_read"]
            first, end = int(self.offsets[start]), int(self.offsets[stop])
            view = copy(self)
            view.split = split
            view.partitioned = True
            view.offsets = self.offsets[start:stop + 1] - first
            view.lengths = self.lengths[start:stop]
            view.bases = self.bases[first:end]
            view.quality = self.quality[first:end]
            views.append(view)
        return views

    @staticmethod
    def _read_flat_array(path: Path, total: int) -> np.ndarray:
        if path.stat().st_size != total:
            raise ValueError(f"expected {total} bytes in {path}")
        if total == 0:
            return np.empty(0, dtype=np.uint8)
        return np.memmap(path, mode="r", dtype=np.uint8)

    def __len__(self) -> int:
        return self.lengths.size

    def read(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = int(self.offsets[index])
        end = int(self.offsets[index + 1])
        return self.bases[start:end], self.quality[start:end]


def open_cache(cache_dir: Path) -> list[CachedSource]:
    cache_dir = Path(cache_dir)
    sources = []
    for row in _read_manifest(cache_dir)["sources"]:
        if row["cached"]:
            source = CachedSource(cache_dir / row["id"], row)
            if source.split == TRAIN_VALIDATION:
                sources.extend(source._partition_views(row))
            else:
                sources.append(source)
    return sources


def repartition_cache(
    source_cache: Path, cache_dir: Path, manifest: Path = DEFAULT_MANIFEST
) -> dict:
    """Build a new catalog with hard links to previously cached source files."""
    source_cache = Path(source_cache).resolve()
    previous = _read_manifest(source_cache)
    by_id = {row["id"]: row for row in previous["sources"]}
    updated = {**previous, "schema": CACHE_SCHEMA, "sources": []}
    with _staging_cache(cache_dir) as catalog:
        for source in load_manifest(manifest):
            old_row = by_id.get(source.id)
            if old_row is None or old_row["filename"] != source.filename:
                raise ValueError(f"{source.id}: source is missing from the previous cache profile")
            cached = source.split in _CACHE_SPLITS
            row = {**old_row, **asdict(source), "cached": cached}
            row.pop("partitions", None)
            if cached:
                if not old_row["cached"]:
                    raise ValueError(f"{source.id}: source values were not cached; run data prepare")
                original = source_cache / source.id
                old_source = CachedSource(original, old_row)
                _profile_with_partitions(row, old_source.offsets)
                destination = catalog / source.id
                destination.mkdir()
                for filename in _CACHE_FILES:
                    os.link(original / filename, destination / filename)
            updated["sources"].append(row)
        _write_manifest(catalog, updated)
    return updated
