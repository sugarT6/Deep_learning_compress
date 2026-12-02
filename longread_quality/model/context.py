"""Conditioning derived from completed quality blocks within one read."""

from dataclasses import dataclass, field
from typing import List, Optional

import torch
from torch import nn

from longread_quality.data.fastq import Q_ALPHABET_SIZE as QUALITY_CLASSES

from .attention import EncoderBlock

def _counts(qualities: torch.Tensor) -> torch.Tensor:
    valid = qualities < QUALITY_CLASSES
    indices = qualities.clamp(0, QUALITY_CLASSES - 1)
    counts = qualities.new_zeros((qualities.shape[0], QUALITY_CLASSES))
    return counts.scatter_add_(1, indices, valid.long())


def _distribution(counts: torch.Tensor) -> torch.Tensor:
    return counts.float() / counts.sum(dim=1, keepdim=True).clamp_min(1)


@dataclass
class BlockState:
    qualities: torch.Tensor
    features: torch.Tensor
    prefix_counts: Optional[torch.Tensor] = None
    recent_distribution: Optional[torch.Tensor] = None
    band_distributions: List[torch.Tensor] = field(default_factory=list)


class StatisticalContext(nn.Module):
    """Whole-prefix mean and a decayed histogram of completed blocks."""

    dimension = QUALITY_CLASSES + 1

    def __init__(self, decay: float):
        super().__init__()
        self.decay = decay

    def complete(self, state: BlockState) -> None:
        counts = _counts(state.qualities)
        distribution = _distribution(counts)
        if state.prefix_counts is None:
            state.prefix_counts = counts
            state.recent_distribution = distribution
        else:
            state.prefix_counts = state.prefix_counts + counts
            state.recent_distribution = (
                self.decay * state.recent_distribution + (1 - self.decay) * distribution
            )
        levels = torch.linspace(0, 1, QUALITY_CLASSES, device=counts.device)
        mean = (_distribution(state.prefix_counts) * levels).sum(dim=1, keepdim=True)
        state.features = torch.cat((mean, state.recent_distribution), dim=1)

    def condition(self, state: BlockState) -> torch.Tensor:
        return state.features


class LearnedContext(nn.Module):
    """One learned Q summary per block followed by causal summary attention."""

    def __init__(self, dimension: int, heads: int, layers: int, history: int, chunk_size: int):
        super().__init__()
        self.dimension = dimension
        self.history = history
        self.bands = min(4, chunk_size)
        self.quality_embedding = nn.Embedding(QUALITY_CLASSES, dimension)
        self.pool_projection = nn.Linear(self.bands * dimension, dimension)
        self.position_embedding = nn.Embedding(history, dimension)
        self.encoder = nn.ModuleList([
            EncoderBlock(dimension, heads, 2 * dimension, history) for _ in range(layers)
        ])

    def complete(self, state: BlockState) -> None:
        # Keeping raw distributions lets each prediction block train the learned summary.
        bands = state.qualities.tensor_split(self.bands, dim=1)
        distributions = torch.stack([_distribution(_counts(band)) for band in bands], dim=1)
        state.band_distributions = (state.band_distributions + [distributions])[-self.history:]

    def condition(self, state: BlockState) -> torch.Tensor:
        if not state.band_distributions:
            return state.features
        distributions = torch.stack(state.band_distributions, dim=1)
        pooled = distributions @ self.quality_embedding.weight
        summaries = self.pool_projection(pooled.flatten(2))
        width = summaries.shape[1]
        indices = torch.arange(width, device=summaries.device)
        # The newest summary has the final position embedding at every history length.
        positions = self.position_embedding(indices + self.history - width)
        hidden = summaries + positions
        for layer in self.encoder:
            hidden, _ = layer.chunk(hidden, None)
        return hidden[:, -1, :]
