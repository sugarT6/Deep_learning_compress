"""Checkpoints shared by training and the FASTQ codec."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from longread_quality.model import ModelConfig, QualityTransformer

CHECKPOINT_SCHEMA = "longread-quality-model-v1"


def save_checkpoint(
    path: Path,
    model: QualityTransformer,
    *,
    epoch: int,
    steps: int,
    validation_bits_per_q: float,
) -> None:
    path = Path(path)
    snapshot = {
        "schema": CHECKPOINT_SCHEMA,
        "model_config": asdict(model.config),
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "steps": steps,
        "validation_bits_per_q": validation_bits_per_q,
    }
    with NamedTemporaryFile(prefix=f".{path.name}.", dir=path.parent, delete=False) as stream:
        temp_path = Path(stream.name)
    try:
        torch.save(snapshot, temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def load_model(path: Path, device: str | torch.device = "cpu") -> QualityTransformer:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("unsupported long-read quality checkpoint schema")
    model = QualityTransformer(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval()
