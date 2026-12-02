"""CLI for inspecting ONT inputs and preparing flat caches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from .cache import repartition_cache, scan_sources
from .manifest import DEFAULT_MANIFEST


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("profile", "prepare"):
        command = commands.add_parser(action)
        command.add_argument("--data-root", type=Path, required=True)
        command.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
        command.add_argument("--limit-reads", type=int, help="optional per-source prefix cap for smoke runs")
        if action == "prepare":
            command.add_argument("--cache-dir", type=Path, required=True)
    repartition = commands.add_parser("repartition", help="reuse an existing cache on the same filesystem")
    repartition.add_argument("--source-cache", type=Path, required=True)
    repartition.add_argument("--cache-dir", type=Path, required=True)
    repartition.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args(argv)
    if args.action == "repartition":
        metadata = repartition_cache(args.source_cache, args.cache_dir, args.manifest)
    else:
        metadata = scan_sources(
            args.data_root,
            args.manifest,
            cache_dir=getattr(args, "cache_dir", None),
            limit_reads=args.limit_reads,
        )
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
