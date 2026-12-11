"""Stream public ONT sources into four-line FASTQ excerpts."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing, contextmanager
import gzip
from itertools import islice
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from .fastq import iter_fastq, iter_fastq_records

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT / "runs" / "data" / "3rd"
SOURCES = Path(__file__).with_name("ont_download_sources.json")
READS = 20_000
PHRED_BYTES = bytes(range(33, 127))


@contextmanager
def remote_stream(url, direct):
    command = [
        "curl", "--fail", "--silent", "--show-error", "--location",
        "--connect-timeout", "20", "--speed-limit", "1024", "--speed-time", "60",
    ]
    if direct:
        command.extend(("--noproxy", "*"))
    with subprocess.Popen([*command, "--", url], stdout=subprocess.PIPE) as process:
        try:
            yield process.stdout
            status = process.wait()
            if status:
                raise OSError(f"curl exited with status {status} for {url}")
        finally:
            if process.poll() is None:
                process.terminate()


def bam_records(stream):
    import pysam

    with pysam.AlignmentFile(stream, "rb", check_sq=False) as bam:
        for read in bam.fetch(until_eof=True):
            if read.is_secondary or read.is_supplementary:
                continue
            if any(operation == pysam.CHARD_CLIP for operation, _ in (read.cigartuples or ())):
                continue  # Hard clipping removes original read bases and their Q values.
            bases = read.get_forward_sequence()
            quality = read.qual
            if bases is None or quality is None:
                continue
            if read.is_reverse:
                quality = quality[::-1]
            if len(bases) != len(quality) or quality.encode("ascii").translate(None, PHRED_BYTES):
                raise ValueError(f"{read.query_name}: invalid BAM quality string")
            yield f"@{read.query_name}\n{bases}\n+\n{quality}\n".encode("ascii")


def fastq_records(stream, source):
    with gzip.GzipFile(fileobj=stream, mode="rb") as fastq:
        for record in iter_fastq_records(fastq, source):
            data = record.to_bytes()
            yield data if record.quality_ending else data + b"\n"


def source_records(name, source, direct):
    if isinstance(source, str):
        urls = (source,)
    else:
        urls = (source["url_template"].format(shard=shard) for shard in source["shards"])
    for url in urls:
        with remote_stream(url, direct) as stream:
            records = bam_records(stream) if url.endswith(".bam") else fastq_records(stream, name)
            yield from records


def download(name, source, output_dir, direct):
    output = output_dir / f"{name}.head20K.fastq.gz"
    if output.exists():
        count = sum(1 for _ in iter_fastq(output))
        if count != READS:
            raise ValueError(f"{output}: found {count:,} reads, expected {READS:,}")
        return output, "verified existing"

    with NamedTemporaryFile(dir=output_dir, prefix=f".{output.name}.", suffix=".part") as partial:
        with closing(source_records(name, source, direct)) as records, gzip.GzipFile(
            filename="", fileobj=partial, mode="wb", compresslevel=1, mtime=0
        ) as fastq:
            count = 0
            for count, record in enumerate(islice(records, READS), 1):
                fastq.write(record)
                if count % 1000 == 0:
                    print(f"{name}: {count:,}/{READS:,} reads", flush=True)
            if count != READS:
                raise ValueError(f"received {count:,} reads, expected {READS:,}")
        partial.flush()
        os.link(partial.name, output)
    return output, "downloaded"


def main():
    sources = json.loads(SOURCES.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source", action="append", choices=sources, help="Repeat to select specific sources.")
    parser.add_argument("--jobs", type=int, default=4, help="Number of simultaneous downloads.")
    parser.add_argument("--direct", action="store_true", help="Connect to S3 without an HTTP proxy.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.output_dir.resolve() == PROJECT.parent:
        parser.error("use a dataset directory inside the project, not the workspace root")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    names = dict.fromkeys(args.source or sources)
    failed = False
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        pending = {
            executor.submit(download, name, sources[name], args.output_dir, args.direct): name
            for name in names
        }
        for future in as_completed(pending):
            try:
                path, status = future.result()
            except (OSError, ValueError, EOFError, ImportError) as error:
                failed = True
                print(f"{pending[future]}: {error}", flush=True)
            else:
                print(f"{status} {path} ({READS:,} reads)", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
