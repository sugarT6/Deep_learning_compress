#!/usr/bin/env python3
"""Command-line entry point for config-driven ONT experiments."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from longread_quality.experiments.__main__ import main


if __name__ == "__main__":
    raise SystemExit(main())
