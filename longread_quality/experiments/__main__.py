"""Prepare, train, evaluate, or refresh the roadbook of a long-read experiment."""

import argparse
from pathlib import Path
import subprocess

from .roadbook import ROADBOOK, read_json, refresh
from .workflow import ExperimentInterrupted, execute, initialize


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="snapshot the experiment and prepare its data").add_argument(
        "config", type=Path
    )
    run = commands.add_parser("run", help="prepare and train the configured variants locally")
    run.add_argument("config", type=Path)
    run.add_argument("--variant", choices=tuple("ABCD"), help="train a single configured variant")
    for action in ("train", "evaluate"):
        phase = commands.add_parser(action, help=f"{action} one variant in a prepared run")
        phase.add_argument("run_dir", type=Path)
        phase.add_argument("variant", choices=tuple("ABCD"))
    commands.add_parser("roadbook", help="refresh the run's roadbook").add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            initialize(args.config)
        elif args.command == "run":
            directory = initialize(args.config)
            variants = read_json(directory / "effective_config.json")["models"]
            for variant in (args.variant,) if args.variant else variants:
                execute(directory, "train", variant)
        elif args.command == "roadbook":
            directory = args.run_dir.resolve()
            refresh(directory)
            print(directory / ROADBOOK)
        else:
            directory = args.run_dir.resolve()
            execute(directory, args.command, args.variant)
            print(directory / ROADBOOK)
    except (ExperimentInterrupted, KeyboardInterrupt):
        return 130
    except subprocess.CalledProcessError as error:
        return error.returncode or 1
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        parser.exit(1, f"longread_quality: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
