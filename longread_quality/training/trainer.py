"""Train using valid-Q cross entropy over continuous read groups."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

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


def _group_loss(
    model: QualityTransformer,
    group: Sequence[ReadRef],
    device: torch.device,
    batch_tokens: int,
    *,
    backward: bool,
) -> tuple[float, int]:
    lengths = torch.tensor([ref.length for ref in group], device=device, dtype=torch.long)
    total_symbols = sum(ref.length for ref in group)
    state = model.start_training(lengths)
    losses = torch.zeros((), device=device, dtype=torch.float64)
    for quality, context in group_chunks(
        group,
        chunk_size=model.config.chunk_size,
        batch_tokens=batch_tokens,
        base_radius=model.config.base_radius,
    ):
        targets = torch.as_tensor(quality, device=device, dtype=torch.long)
        bases = torch.as_tensor(context, device=device, dtype=torch.long)
        logits = model.forward_chunk(state, targets, base_context=bases)
        loss = F.cross_entropy(
            logits.flatten(0, 1), targets.flatten(), ignore_index=Q_PAD_ID, reduction="sum"
        )
        if backward:
            (loss / total_symbols).backward()
            model.detach_state(state)
        losses += loss.detach().to(torch.float64)
    return float(losses), total_symbols


@torch.no_grad()
def _evaluate(
    model: QualityTransformer,
    sources: Sequence[CachedSource],
    training: TrainingConfig,
    device: torch.device,
) -> dict:
    losses_by_source = {}
    totals_by_source = {}
    for source in sources:
        loss_sum = 0.0
        total_symbols = 0
        for group in read_groups(
            [source],
            chunk_size=model.config.chunk_size,
            batch_tokens=training.batch_tokens,
            max_batch_reads=training.max_batch_reads,
            max_reads_per_source=training.max_validation_reads_per_source,
        ):
            loss_nats, symbols = _group_loss(model, group, device, training.batch_tokens, backward=False)
            loss_sum += loss_nats
            total_symbols += symbols
        if not total_symbols:
            raise ValueError(f"validation source {source.id!r} has no effective Q symbols")
        losses_by_source[source.id] = loss_sum
        totals_by_source[source.id] = total_symbols
    by_source = {
        name: loss / (totals_by_source[name] * math.log(2))
        for name, loss in losses_by_source.items()
    }
    return {
        "validation_bits_per_q": sum(by_source.values()) / len(by_source),
        "validation_micro_bits_per_q": (
            sum(losses_by_source.values()) / (sum(totals_by_source.values()) * math.log(2))
        ),
        "validation_by_source": by_source,
        "validation_symbols_by_source": totals_by_source,
    }


def train(
    cache_dir: Path,
    output_dir: Path,
    model_config: ModelConfig,
    training: TrainingConfig,
    device: str | torch.device = "cpu",
) -> Path:
    sources = open_cache(cache_dir)
    train_sources = [source for source in sources if source.split == "train"]
    validation_sources = [source for source in sources if source.split == "validation"]
    if not train_sources or not validation_sources:
        raise ValueError("training requires separate cached train and validation sources")
    for source in train_sources + validation_sources:
        if not source.offsets[-1]:
            raise ValueError(f"source {source.id!r} has no effective Q symbols")
    if {source.group for source in train_sources} & {source.group for source in validation_sources}:
        raise ValueError("cached train and validation sources share a run group")

    device = torch.device(device)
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
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    steps = 0
    best_bpq = math.inf
    best_path = output_dir / "best.pt"
    with (output_dir / "metrics.jsonl").open("w", encoding="utf-8") as metrics:
        for epoch in range(1, training.epochs + 1):
            model.train()
            train_loss = 0.0
            train_symbols = 0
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
                    model, group, device, training.batch_tokens, backward=True
                )
                if not math.isfinite(loss_nats):
                    raise RuntimeError("non-finite training loss")
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                steps += 1
                train_loss += loss_nats
                train_symbols += symbols
                if steps == 1 or steps % training.progress_every == 0:
                    print(
                        f"epoch {epoch} · step {steps} · {train_symbols:,} Q this epoch",
                        file=sys.stderr,
                        flush=True,
                    )
                if steps == training.max_steps:
                    break

            model.eval()
            print(f"validate epoch {epoch}/{training.epochs}", file=sys.stderr, flush=True)
            validation = _evaluate(model, validation_sources, training, device)
            bpq = validation["validation_bits_per_q"]
            if not math.isfinite(bpq):
                raise RuntimeError("non-finite validation loss")
            row = {
                "epoch": epoch,
                "steps": steps,
                "train_symbols": train_symbols,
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
            if steps == training.max_steps:
                break
    return best_path
