"""Prepare an experiment and run stages from its frozen source snapshot."""

from argparse import Namespace
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import csv
from datetime import datetime
import fcntl
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import traceback

from longread_quality.data.cache import scan_sources
from longread_quality.data.manifest import load_manifest

from .config import PROJECT, resolve_config
from .roadbook import BEIJING, read_json, refresh, write_json, write_state


class ExperimentInterrupted(Exception):
    pass


def _interrupt(signum, frame):
    raise ExperimentInterrupted(signal.Signals(signum).name)


@contextmanager
def _stage_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".stage.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"stage already running: {folder}") from error
        yield


@contextmanager
def _stage(run, folder):
    with _stage_lock(folder):
        if read_json(folder / "status.json", {}).get("state") == "completed":
            yield False
            return
        previous_handler = signal.signal(signal.SIGTERM, _interrupt)
        try:
            # Reset an earlier error on retry. Each stage has only one writer.
            write_json(folder / "status.json", {})
            with (folder / "stdout.log").open("a", buffering=1) as stdout, (
                folder / "stderr.log"
            ).open("a", buffering=1) as stderr, redirect_stdout(stdout), redirect_stderr(stderr):
                write_state(run, folder, "running", host=socket.gethostname(),
                            scheduler_task=os.environ.get("CCS_TASK_ID"),
                            visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
                try:
                    yield True
                except BaseException:
                    traceback.print_exc()
                    raise
        except (KeyboardInterrupt, ExperimentInterrupted) as error:
            write_state(run, folder, "interrupted", error=str(error) or "KeyboardInterrupt")
            raise
        except Exception as error:
            write_state(run, folder, "failed", error=f"{type(error).__name__}: {error}")
            raise
        else:
            write_state(run, folder, "completed")
        finally:
            signal.signal(signal.SIGTERM, previous_handler)


def _snapshot(run):
    source = PROJECT / "longread_quality"
    snapshot = run / "source" / source.name
    shutil.copytree(source, snapshot, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT, capture_output=True,
                            text=True, check=False) if shutil.which("git") else None
    write_json(run / "source_version.json", {
        "git_head": commit.stdout.strip() if commit and not commit.returncode else None,
        "snapshot_files_sha256": {
            path.relative_to(run / "source").as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(snapshot.rglob("*")) if path.is_file()
        },
    })


def _make_jobs(run, cfg):
    jobs = run / "jobs"
    jobs.mkdir()
    executable = shlex.quote(sys.executable)
    source = shlex.quote(str(run / "source"))
    target = shlex.quote(str(run))
    for variant in cfg["models"]:
        for action in ("train", "evaluate"):
            path = jobs / f"{action}_{variant}.sh"
            gpu = ";gpu=1" if cfg["device"] == "cuda:0" else ""
            path.write_text(
                "#!/usr/bin/env bash\n"
                f"#DSUB -n ont_{action}_{variant}\n"
                f"#DSUB -R 'cpu=4;mem=32768{gpu}'\n"
                "#DSUB -N 1\n"
                f"#DSUB -o {shlex.quote(str(jobs / (path.stem + '.out')))}\n"
                f"#DSUB -e {shlex.quote(str(jobs / (path.stem + '.err')))}\n"
                "set -euo pipefail\n"
                f"cd -- {source}\n"
                f"export PYTHONPATH={source} PYTHONDONTWRITEBYTECODE=1\n"
                "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1\n"
                f"exec {executable} -m longread_quality.experiments {action} {target} {variant}\n",
                encoding="utf-8",
            )
            path.chmod(0o750)


def _raw_data(run, cfg):
    data = cfg["data"]
    cache = Path(data["cache_dir"])
    manifest = run / "sources.json"
    root = Path(data["root"])
    if not cache.exists():
        if cache != run / "cache":
            raise FileNotFoundError(f"configured reusable cache is missing: {cache}")
        return scan_sources(root, manifest, cache_dir=cache)
    saved = read_json(cache / "manifest.json")
    if saved.get("limit_reads_per_source") is not None or Path(saved["data_root"]).resolve() != root:
        raise ValueError("reusable cache must cover the full configured data root")
    keys = ("id", "filename", "split", "group")
    expected = [tuple(getattr(source, key) for key in keys) for source in load_manifest(manifest)]
    cached = [tuple(row[key] for key in keys) for row in saved["sources"]]
    if cached != expected:
        raise ValueError("reusable cache provenance does not match the configured source manifest")
    return saved


def initialize(config_path):
    cfg = resolve_config(Path(config_path).resolve())
    root = PROJECT / "runs"
    root.mkdir(exist_ok=True)
    prefix = datetime.now(BEIJING).strftime("%Y%m%d") + "_" + cfg["name"] + "_"
    run = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    cfg["data"].setdefault("cache_dir", str(run / "cache"))
    write_json(run / "effective_config.json", cfg)
    shutil.copyfile(cfg["data"]["manifest"], run / "sources.json")
    print(run, flush=True)
    with _stage(run, run / "prepare"):
        _snapshot(run)
        _make_jobs(run, cfg)
        write_json(run / "partitions.json", _raw_data(run, cfg))
    return run


def _check_runtime(cfg, folder):
    import torch

    torch.set_num_threads(cfg["threads"])
    temporary = folder / "tmp"
    temporary.mkdir(exist_ok=True)
    tempfile.tempdir = str(temporary)
    if cfg["device"].startswith("cuda") and torch.cuda.device_count() != 1:
        raise RuntimeError("this stage requires exactly one visible CUDA device")


def _check_frozen_cache(run, cfg):
    cache = Path(cfg["data"]["cache_dir"])
    if read_json(cache / "manifest.json") != read_json(run / "partitions.json"):
        raise ValueError("cache manifest changed since experiment preparation")
    return cache


def train_variant(run, cfg, variant, folder):
    from longread_quality.model import ModelConfig
    from longread_quality.training.trainer import TrainingConfig, train

    checkpoint_dir = folder / "checkpoints"
    best_loss = float("inf")
    best_epoch = complete = 0

    def record(row):
        nonlocal best_loss, best_epoch, complete
        complete += row["epoch_complete"]
        if row["validation_bits_per_q"] < best_loss:
            best_loss, best_epoch = row["validation_bits_per_q"], row["epoch"]
        write_state(run, folder, "running", latest_epoch=row, complete_epochs=complete,
                    best_epoch=best_epoch)

    train(_check_frozen_cache(run, cfg), checkpoint_dir, ModelConfig(**cfg["models"][variant]),
          TrainingConfig(**cfg["training"]), cfg["device"], on_epoch=record)


def evaluate_variant(run, cfg, variant, folder):
    import torch
    from longread_quality.coding.predict import sha256_file
    from longread_quality.evaluation.bpq import measure

    checkpoint = run / variant / "training/checkpoints/best.pt"
    epoch = torch.load(checkpoint, map_location="cpu", weights_only=True)["epoch"]
    digest = sha256_file(checkpoint).hex()
    sources = [row for row in read_json(run / "partitions.json")["sources"] if row["split"] == "test"]
    if not sources:
        raise ValueError("the run has no held-out test sources")
    rows = []
    for source in sources:
        destination = folder / source["id"]
        if not destination.exists():
            with tempfile.TemporaryDirectory(dir=folder, prefix=".encode-") as staging:
                path = Path(staging)
                report = measure(Namespace(
                    input=Path(cfg["data"]["root"]) / source["filename"],
                    checkpoint=checkpoint, output_payload=path / "quality.range-bench",
                    batch_reads=32, quant_rows=4096, device=cfg["device"],
                    expected_reads=source["read_count"], expected_q=source["quality_count"],
                ))
                write_json(path / "result.json", report)
                path.rename(destination)
        report = read_json(destination / "result.json")
        payload = destination / "quality.range-bench"
        if (
            report["variant"] != variant or report["checkpoint_sha256"] != digest
            or (report["reads"], report["quality_symbols"]) != (source["read_count"], source["quality_count"])
            or report["quality_payload_bytes"] != payload.stat().st_size
            or report["payload_sha256"] != sha256_file(payload).hex()
        ):
            raise ValueError(f"inconsistent benchmark result for {source['id']}")
        rows.append({
            "source": source["id"], "reads": report["reads"], "q": report["quality_symbols"],
            "quality_bytes": report["quality_payload_bytes"], "bpq": report["quality_bpq"],
        })
        write_state(run, folder, "running", completed_files=len(rows))
    with (folder / "by_source.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(folder / "summary.json", {
        "checkpoint_epoch": epoch, "checkpoint_sha256": digest,
        "micro_bpq": 8 * sum(row["quality_bytes"] for row in rows) / sum(row["q"] for row in rows),
        "macro_bpq": sum(row["bpq"] for row in rows) / len(rows),
    })


def execute(run, action, variant):
    cfg = read_json(run / "effective_config.json")
    if variant not in cfg["models"]:
        raise ValueError(f"{variant} is absent from {run.name}")
    if read_json(run / "prepare/status.json")["state"] != "completed":
        raise ValueError(f"data preparation has not completed for {run.name}")
    source = run / "source"
    if PROJECT != source:
        subprocess.run([sys.executable, "-m", "longread_quality.experiments",
                        action, str(run), variant], cwd=source, check=True,
                       env={**os.environ, "PYTHONPATH": str(source), "PYTHONDONTWRITEBYTECODE": "1"})
        return
    training = run / variant / "training"
    if action == "evaluate":
        # Keep the checkpoint fixed for the entire evaluation stage.
        with _stage_lock(training):
            if read_json(training / "status.json", {}).get("state") == "running":
                write_state(run, training, "interrupted", error="训练进程已退出，未记录完成状态")
            folder = run / variant / "test"
            with _stage(run, folder) as proceed:
                if proceed:
                    _check_runtime(cfg, folder)
                    evaluate_variant(run, cfg, variant, folder)
        return

    if (training / "checkpoints").exists() and (
        read_json(training / "status.json", {}).get("state") != "completed"
    ):
        raise RuntimeError("partial training outputs are preserved; use a new run for another training")
    with _stage(run, training) as proceed:
        if proceed:
            _check_runtime(cfg, training)
            train_variant(run, cfg, variant, training)
