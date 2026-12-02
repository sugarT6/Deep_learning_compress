"""Numerical identity and common stepwise probability path for both directions."""

import hashlib
import json
import os
import platform
from dataclasses import dataclass

import numpy as np
import torch

from longread_quality.data.fastq import BASE_PAD_ID, Q_PAD_ID, base_ids
from longread_quality.training.checkpoint import load_model

from .probability import logits_to_cdf

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.digest()


def coding_runtime(device):
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("the long-read codec supports CPU and CUDA devices")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch_cpu = getattr(torch.backends, "cpu", None)
    cpu_capability = getattr(torch_cpu, "get_cpu_capability", lambda: None)
    identity = {
        "policy": "fp32-step-torch-v1",
        "device": device.type,
        "architecture": platform.machine(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "cpu_dispatch": cpu_capability(),
    }
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable")
        identity.update(
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            gpu=torch.cuda.get_device_name(device),
            capability=torch.cuda.get_device_capability(device),
            cublas_config=os.environ["CUBLAS_WORKSPACE_CONFIG"],
        )
    return device, hashlib.sha256(json.dumps(identity, sort_keys=True).encode("ascii")).digest()


def read_model(path, device, expected_sha):
    if sha256_file(path) != expected_sha:
        raise ValueError("checkpoint SHA256 does not match the long-read container")
    model = load_model(path, device=device).float().eval()
    if sha256_file(path) != expected_sha:
        raise ValueError("checkpoint changed during loading")
    return model


@dataclass
class QualityPrediction:
    model: object
    state: object
    device: torch.device
    lengths: np.ndarray

    @classmethod
    def start(cls, model, records, device):
        lengths = np.array([len(record.bases) for record in records], dtype=np.int64)
        width = int(lengths.max())
        bases = np.full((len(lengths), width), BASE_PAD_ID, dtype=np.uint8)
        for row, record in enumerate(records):
            bases[row, :lengths[row]] = base_ids(record.bases)
        state = model.start_read(
            torch.as_tensor(bases, device=device, dtype=torch.long),
            torch.as_tensor(lengths, device=device, dtype=torch.long),
        )
        return cls(model, state, device, lengths)

    def positions(self):
        for position in range(int(self.lengths.max())):
            yield position, np.flatnonzero(self.lengths > position)

    def cdf(self, rows):
        logits = self.model.predict_step(self.state).detach().cpu().numpy()
        return logits_to_cdf(logits[rows])

    def advance(self, rows, symbols):
        previous = np.full(len(self.lengths), Q_PAD_ID, dtype=np.int64)
        previous[rows] = symbols
        self.model.advance(self.state, torch.as_tensor(previous, device=self.device))
