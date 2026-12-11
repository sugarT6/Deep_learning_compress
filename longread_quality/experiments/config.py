"""Resolve the configuration that actually drives a long-read experiment."""

from dataclasses import asdict
import json
from pathlib import Path
import re

from longread_quality.data.manifest import load_manifest
from longread_quality.model import ModelConfig
from longread_quality.training.trainer import TrainingConfig

PROJECT = Path(__file__).resolve().parents[2]


def resolve_config(path):
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", cfg["name"]):
        raise ValueError("experiment name must use lowercase ASCII, digits, underscores or hyphens")
    for field in ("title", "purpose"):
        if not isinstance(cfg[field], str) or not cfg[field].strip():
            raise ValueError(f"{field} is required")
    data = {key: str((PROJECT / value).resolve()) for key, value in cfg["data"].items()}
    if set(data) - {"root", "manifest", "cache_dir"} or not {"root", "manifest"} <= set(data):
        raise ValueError("data requires root and manifest, with an optional cache_dir")
    load_manifest(Path(data["manifest"]))
    overrides = cfg["variants"]
    if not overrides:
        raise ValueError("configure at least one variant")
    models = {}
    for variant, overrides_for_variant in overrides.items():
        if variant not in "ABCD" or len(variant) != 1:
            raise ValueError(f"unknown variant {variant!r}")
        fields = {"window": 1024 if variant == "B" else 256}
        fields.update(cfg.get("model", {}))
        fields.update(overrides_for_variant)
        fields["variant"] = variant
        models[variant] = asdict(ModelConfig(**fields))
    training = TrainingConfig(**cfg["training"])
    if training.max_steps is not None or training.max_train_reads_per_source is not None:
        raise ValueError("experiment epochs must visit every training read")
    if training.max_validation_reads_per_source is not None:
        raise ValueError("experiment validation must visit the complete validation split")
    device = cfg.get("device", "cpu")
    if device not in {"cpu", "cuda:0"}:
        raise ValueError("use cpu or the single scheduler-visible cuda:0")
    if training.precision == "bf16" and device == "cpu":
        raise ValueError("BF16 training requires cuda:0")
    threads = cfg.get("threads", 1)
    if type(threads) is not int or threads < 1:
        raise ValueError("threads must be a positive integer")
    return {
        "name": cfg["name"], "title": cfg["title"], "purpose": cfg["purpose"],
        "data": data, "models": models, "training": asdict(training),
        "device": device, "threads": threads,
    }
