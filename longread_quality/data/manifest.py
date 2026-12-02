"""Explicit source selection and split validation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MANIFEST = Path(__file__).with_name("ont_manifest.json")
MANIFEST_SCHEMA = "longread-quality-sources-v1"
TRAIN_VALIDATION = "train_validation"
SOURCE_SPLITS = frozenset({"train", "validation", TRAIN_VALIDATION, "test", "benchmark"})
_SOURCE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


@dataclass(frozen=True)
class Source:
    id: str
    filename: str
    split: str
    group: str


def load_manifest(path: Path = DEFAULT_MANIFEST) -> list[Source]:
    with Path(path).open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError("unsupported source manifest schema")
    rows = manifest.get("sources")
    if not isinstance(rows, list) or not rows:
        raise ValueError("source manifest must include a nonempty sources list")

    sources: list[Source] = []
    used_ids: set[str] = set()
    used_paths: set[Path] = set()
    groups: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each manifest source must be an object")
        source_id = row.get("id")
        filename = row.get("filename")
        split = row.get("split")
        group = row.get("group", source_id)
        if not isinstance(source_id, str) or _SOURCE_ID.fullmatch(source_id) is None:
            raise ValueError(f"invalid source id: {source_id!r}")
        if not isinstance(filename, str) or not filename:
            raise ValueError(f"{source_id}: expected a source filename")
        relative_path = Path(filename)
        if relative_path.is_absolute() or relative_path == Path(".") or ".." in relative_path.parts:
            raise ValueError(f"{source_id}: filename must be relative to --data-root")
        if not isinstance(split, str) or split not in SOURCE_SPLITS:
            raise ValueError(f"{source_id}: unsupported source split {split!r}")
        if not isinstance(group, str) or not group.strip():
            raise ValueError(f"{source_id}: expected a nonempty run group")
        if source_id in used_ids or relative_path in used_paths:
            raise ValueError(f"{source_id}: duplicate source id or filename")
        if group in groups and groups[group] != split:
            raise ValueError(f"{source_id}: run group {group!r} spans multiple splits")
        sources.append(Source(source_id, relative_path.as_posix(), split, group))
        used_ids.add(source_id)
        used_paths.add(relative_path)
        groups[group] = split
    return sources
