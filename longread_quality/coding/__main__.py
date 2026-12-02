"""Encode and decode long-read FASTQ files."""

import argparse
import json

from .codec import DEFAULT_FRAME_Q, DEFAULT_FRAME_READS, decode_file, encode_file
from .native import build_native


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("encode", "decode"):
        command = commands.add_parser(name)
        command.add_argument("source")
        command.add_argument("destination")
        command.add_argument("--checkpoint")
        command.add_argument("--device", default="cpu")
        command.add_argument("--quiet", action="store_true")
        if name == "encode":
            command.add_argument("--frame-q", type=int, default=DEFAULT_FRAME_Q)
            command.add_argument("--frame-reads", type=int, default=DEFAULT_FRAME_READS)
    commands.add_parser("build-native")
    args = parser.parse_args(argv)
    if args.command == "build-native":
        print(build_native())
        return
    options = dict(device=args.device, progress=not args.quiet)
    try:
        if args.command == "encode":
            metrics = encode_file(
                args.source, args.destination, args.checkpoint,
                frame_q=args.frame_q, frame_reads=args.frame_reads, **options,
            )
        else:
            metrics = decode_file(args.source, args.destination, args.checkpoint, **options)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"longread_quality: {exc}\n")
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
