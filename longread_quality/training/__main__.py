"""Train a long-read Transformer on a prepared ONT cache."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import torch

from longread_quality.model import ModelConfig

from .trainer import TrainingConfig, train


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=("A", "B", "C", "D"), default="A")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--feedforward-dim", type=int, default=512)
    parser.add_argument("--window", type=int, help="default: 1024 for B, 256 otherwise")
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-tokens", type=int, default=32768)
    parser.add_argument("--max-batch-reads", type=int, default=32)
    parser.add_argument("--max-train-reads-per-source", type=int)
    parser.add_argument("--max-validation-reads-per-source", type=int)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--progress-every", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32",
                        help="use CUDA BF16 autocast with FP32 model parameters")
    parser.add_argument("--threads", type=int, help="number of PyTorch intra-op CPU threads")
    args = parser.parse_args(argv)
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    model = ModelConfig(
        variant=args.variant,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        feedforward_dim=args.feedforward_dim,
        window=args.window if args.window is not None else (1024 if args.variant == "B" else 256),
        chunk_size=args.chunk_size,
    )
    training = TrainingConfig(
        epochs=args.epochs,
        max_steps=args.max_steps,
        batch_tokens=args.batch_tokens,
        max_batch_reads=args.max_batch_reads,
        max_train_reads_per_source=args.max_train_reads_per_source,
        max_validation_reads_per_source=args.max_validation_reads_per_source,
        learning_rate=args.learning_rate,
        seed=args.seed,
        progress_every=args.progress_every,
        precision=args.precision,
    )
    train(args.cache_dir, args.output_dir, model, training, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
