"""Train using valid-Q cross entropy over continuous read groups."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from longread_quality.data.cache import CachedSource, open_cache
from longread_quality.data.fastq import Q_PAD_ID
from longread_quality.model import ModelConfig, QualityTransformer

from .batching import ReadRef, group_chunks, read_groups
from .checkpoint import save_checkpoint


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 1
    max_steps: int | None = None
    batch_tokens: int = 32768
    max_batch_reads: int = 32
    max_train_reads_per_source: int | None = None
    max_validation_reads_per_source: int | None = None
    learning_rate: float = 3e-4
    seed: int = 20261202
    progress_every: int = 20
    precision: str = "fp32"

    def __post_init__(self) -> None:
        minimums = {
            "epochs": self.epochs,
            "batch_tokens": self.batch_tokens,
            "max_batch_reads": self.max_batch_reads,
            "max_steps": self.max_steps,
            "max_train_reads_per_source": self.max_train_reads_per_source,
            "max_validation_reads_per_source": self.max_validation_reads_per_source,
            "progress_every": self.progress_every,
        }
        for name, value in minimums.items():
            if value is not None and value < 1:
                raise ValueError(f"{name} must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if self.precision not in {"fp32", "bf16"}:
            raise ValueError("precision must be fp32 or bf16")


def _group_loss(
    model: QualityTransformer,
    group: Sequence[ReadRef],
    device: torch.device,
    batch_tokens: int,
    *,
    backward: bool,
    precision: str,
) -> tuple[float, int]:
    total_symbols = sum(ref.length for ref in group)
    if not total_symbols:
        return 0.0, 0
    lengths = torch.tensor([ref.length for ref in group], device=device, dtype=torch.long)
    state = model.start_training(lengths)
    losses = torch.zeros((), device=device, dtype=torch.float64)
    actual_symbols = 0
    for quality, context in group_chunks(
        group,
        chunk_size=model.config.chunk_size,
        batch_tokens=batch_tokens,
        base_radius=model.config.base_radius,
    ):
        targets = torch.as_tensor(quality, device=device, dtype=torch.long)
        bases = torch.as_tensor(context, device=device, dtype=torch.long)
        actual_symbols += int(np.count_nonzero(quality != Q_PAD_ID))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=precision == "bf16"):
            logits = model.forward_chunk(state, targets, base_context=bases)
            loss = F.cross_entropy(
                logits.flatten(0, 1), targets.flatten(), ignore_index=Q_PAD_ID, reduction="sum"
            )
        if backward:
            (loss / total_symbols).backward()
            model.detach_state(state)
        losses += loss.detach().to(torch.float64)
    if actual_symbols != total_symbols:
        raise RuntimeError(f"read group yielded {actual_symbols:,} Q, expected {total_symbols:,}")
    return float(losses), actual_symbols


def _source_totals(sources: Sequence[CachedSource]) -> dict:
    return {
        source.id: {"reads": len(source), "quality_symbols": int(source.offsets[-1])}
        for source in sources
    }


@torch.no_grad()
def _evaluate(
    model: QualityTransformer,
    sources: Sequence[CachedSource],
    training: TrainingConfig,
    device: torch.device,
) -> dict:
    losses_by_source = {}
    reads_by_source = {}
    symbols_by_source = {}
    for source in sources:
        loss_sum = 0.0
        total_reads = total_symbols = 0
        for group in read_groups(
            [source],
            chunk_size=model.config.chunk_size,
            batch_tokens=training.batch_tokens,
            max_batch_reads=training.max_batch_reads,
            max_reads_per_source=training.max_validation_reads_per_source,
        ):
            loss_nats, symbols = _group_loss(
                model, group, device, training.batch_tokens, backward=False,
                precision=training.precision,
            )
            loss_sum += loss_nats
            total_reads += len(group)
            total_symbols += symbols
        if not total_symbols:
            raise ValueError(f"validation source {source.id!r} has no effective Q symbols")
        if training.max_validation_reads_per_source is None and (
            total_reads != len(source) or total_symbols != int(source.offsets[-1])
        ):
            raise RuntimeError(f"validation skipped data from {source.id!r}")
        losses_by_source[source.id] = loss_sum
        reads_by_source[source.id] = total_reads
        symbols_by_source[source.id] = total_symbols
    by_source = {
        name: loss / (symbols_by_source[name] * math.log(2))
        for name, loss in losses_by_source.items()
    }
    return {
        "validation_bits_per_q": sum(by_source.values()) / len(by_source),
        "validation_micro_bits_per_q": (
            sum(losses_by_source.values()) / (sum(symbols_by_source.values()) * math.log(2))
        ),
        "validation_by_source": by_source,
        "validation_reads": sum(reads_by_source.values()),
        "validation_symbols": sum(symbols_by_source.values()),
        "validation_reads_by_source": reads_by_source,
        "validation_symbols_by_source": symbols_by_source,
    }


def train(
    cache_dir: Path,
    output_dir: Path,
    model_config: ModelConfig,
    training: TrainingConfig,
    device: str | torch.device = "cpu",
    *,
    on_epoch: Callable[[dict], None] | None = None,
) -> Path:
    sources = open_cache(cache_dir)
    train_sources = [source for source in sources if source.split == "train"]
    validation_sources = [source for source in sources if source.split == "validation"]
    if not train_sources or not validation_sources:
        raise ValueError("training requires separate cached train and validation sources")
    for source in train_sources + validation_sources:
        if not source.offsets[-1]:
            raise ValueError(f"source {source.id!r} has no effective Q symbols")
    train_groups = {source.group for source in train_sources if not source.partitioned}
    validation_groups = {source.group for source in validation_sources if not source.partitioned}
    if train_groups & validation_groups:
        raise ValueError("cached train and validation sources share a run group")

    device = torch.device(device)
    if training.precision == "bf16":
        if device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("BF16 training requires CUDA")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError(f"CUDA device {device} does not support BF16")
    expected = _source_totals(train_sources)
    torch.manual_seed(training.seed)
    shuffle = np.random.default_rng(training.seed)
    model = QualityTransformer(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training.learning_rate)

    output_dir = Path(output_dir).absolute()
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "model": asdict(model_config),
                "training": asdict(training),
                "cache_dir": str(Path(cache_dir).resolve()),
                "train_sources": [source.id for source in train_sources],
                "validation_sources": [source.id for source in validation_sources],
                "train_partition_by_source": expected,
                "validation_partition_by_source": _source_totals(validation_sources),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    steps = cumulative_reads = cumulative_symbols = 0
    best_bpq = math.inf
    best_path = output_dir / "best.pt"
    with (output_dir / "metrics.jsonl").open("w", encoding="utf-8") as metrics:
        for epoch in range(1, training.epochs + 1):
            model.train()
            train_loss = 0.0
            epoch_steps_start = steps
            train_by_source = {
                source.id: {"reads": 0, "quality_symbols": 0} for source in train_sources
            }
            print(f"train epoch {epoch}/{training.epochs}", file=sys.stderr, flush=True)
            groups = read_groups(
                train_sources,
                chunk_size=model_config.chunk_size,
                batch_tokens=training.batch_tokens,
                max_batch_reads=training.max_batch_reads,
                max_reads_per_source=training.max_train_reads_per_source,
                shuffle=shuffle,
            )
            for group in groups:
                optimizer.zero_grad(set_to_none=True)
                loss_nats, symbols = _group_loss(
                    model, group, device, training.batch_tokens, backward=True,
                    precision=training.precision,
                )
                for ref in group:
                    totals = train_by_source[ref.source.id]
                    totals["reads"] += 1
                    totals["quality_symbols"] += ref.length
                if not symbols:
                    continue
                if not math.isfinite(loss_nats):
                    raise RuntimeError("non-finite training loss")
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                steps += 1
                train_loss += loss_nats
                cumulative_symbols += symbols
                if steps == 1 or steps % training.progress_every == 0:
                    print(
                        f"epoch {epoch} · step {steps} · {cumulative_symbols:,} Q so far",
                        file=sys.stderr,
                        flush=True,
                    )
                if steps == training.max_steps:
                    break

            epoch_complete = train_by_source == expected
            if training.max_steps is None and training.max_train_reads_per_source is None:
                if not epoch_complete:
                    raise RuntimeError(f"incomplete training epoch {epoch}: {train_by_source}")
            train_reads = sum(source["reads"] for source in train_by_source.values())
            train_symbols = sum(source["quality_symbols"] for source in train_by_source.values())
            if not train_symbols:
                raise ValueError(f"training epoch {epoch} has no effective Q symbols")
            cumulative_reads += train_reads

            model.eval()
            print(f"validate epoch {epoch}/{training.epochs}", file=sys.stderr, flush=True)
            validation = _evaluate(model, validation_sources, training, device)
            bpq = validation["validation_bits_per_q"]
            if not math.isfinite(bpq):
                raise RuntimeError("non-finite validation loss")
            row = {
                "epoch": epoch,
                "steps": steps,
                "epoch_steps": steps - epoch_steps_start,
                "epoch_complete": epoch_complete,
                "train_reads": train_reads,
                "train_symbols": train_symbols,
                "train_by_source": train_by_source,
                "cumulative_train_reads": cumulative_reads,
                "cumulative_train_symbols": cumulative_symbols,
                "train_bits_per_q": train_loss / (train_symbols * math.log(2)),
                **validation,
            }
            line = json.dumps(row)
            metrics.write(line + "\n")
            metrics.flush()
            print(line, flush=True)
            save_checkpoint(
                output_dir / "last.pt",
                model,
                epoch=epoch,
                steps=steps,
                validation_bits_per_q=bpq,
            )
            if bpq < best_bpq:
                save_checkpoint(best_path, model, epoch=epoch, steps=steps, validation_bits_per_q=bpq)
                best_bpq = bpq
            if on_epoch is not None:
                on_epoch(row)
            if steps == training.max_steps:
                break
    return best_path
