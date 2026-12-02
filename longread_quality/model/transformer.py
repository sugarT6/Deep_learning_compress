"""Causal Transformer Encoder for the exact quality symbol at each position."""

from dataclasses import dataclass
from math import isfinite, log1p
from typing import List, Optional, Tuple, Union

import torch
from torch import nn

from longread_quality.data.fastq import BASE_PAD_ID as BASE_PAD
from longread_quality.data.fastq import Q_ALPHABET_SIZE as QUALITY_CLASSES
from longread_quality.data.fastq import Q_BOS_ID as QUALITY_BOS
from longread_quality.data.fastq import Q_PAD_ID as QUALITY_PAD

from .attention import EncoderBlock, SlidingCache
from .context import BlockState, LearnedContext, StatisticalContext


POSITION_SCALE = log1p(1_000_000)


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 256
    num_heads: int = 4
    num_layers: int = 4
    feedforward_dim: int = 512
    window: int = 256
    chunk_size: int = 1024
    variant: str = "A"
    base_radius: int = 3
    histogram_decay: float = 0.9
    summary_dim: int = 64
    summary_heads: int = 4
    summary_layers: int = 2
    summary_history: int = 32

    def __post_init__(self):
        if self.variant not in {"A", "B", "C", "D"}:
            raise ValueError("variant must be A, B, C, or D")
        for name in (
            "d_model", "num_heads", "num_layers", "feedforward_dim", "window", "chunk_size",
            "summary_dim", "summary_heads", "summary_layers", "summary_history",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.base_radius) is not int or self.base_radius < 0:
            raise ValueError("base_radius must be a non-negative integer")
        if self.d_model % self.num_heads or self.summary_dim % self.summary_heads:
            raise ValueError("attention dimensions must be evenly divisible by the head count")
        if not isfinite(self.histogram_decay) or not 0 <= self.histogram_decay < 1:
            raise ValueError("histogram_decay must be in [0, 1)")


LayerCache = Union[SlidingCache, Tuple[torch.Tensor, torch.Tensor]]


@dataclass
class ReadState:
    lengths: torch.Tensor
    width: int
    previous_quality: torch.Tensor
    layers: List[Optional[LayerCache]]
    bases: Optional[torch.Tensor] = None
    block: Optional[BlockState] = None
    position: int = 0
    mode: Optional[str] = None
    pending: bool = False
    known_features: Optional[torch.Tensor] = None
    conditioning: Optional[torch.Tensor] = None


class QualityTransformer(nn.Module):
    """Bounded chunk training and a shared incremental path for range coding."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.base_embedding = nn.Embedding(BASE_PAD + 1, 16, padding_idx=BASE_PAD)
        self.base_encoder = nn.Conv1d(16, 32, 2 * config.base_radius + 1)
        self.quality_embedding = nn.Embedding(QUALITY_PAD + 1, 32, padding_idx=QUALITY_PAD)
        self.input_projection = nn.Linear(32 + 32 + 4, config.d_model)
        self.layers = nn.ModuleList([
            EncoderBlock(config.d_model, config.num_heads, config.feedforward_dim, config.window)
            for _ in range(config.num_layers)
        ])
        self.norm = nn.LayerNorm(config.d_model)
        self.output = nn.Linear(config.d_model, QUALITY_CLASSES)

        self.context = None
        self.context_projection = None
        if config.variant == "C":
            self.context = StatisticalContext(config.histogram_decay)
        if config.variant == "D":
            self.context = LearnedContext(
                config.summary_dim, config.summary_heads, config.summary_layers,
                config.summary_history, config.chunk_size,
            )
        if self.context is not None:
            self.context_projection = nn.Linear(self.context.dimension, config.d_model, bias=False)

    def _new_state(
        self, lengths: torch.Tensor, bases: Optional[torch.Tensor] = None
    ) -> ReadState:
        if lengths.ndim != 1 or lengths.dtype != torch.long or lengths.numel() == 0:
            raise ValueError("lengths must be a nonempty vector of integer read lengths")
        if lengths.device != self.quality_embedding.weight.device:
            raise ValueError("read lengths and model must use the same device")
        if (lengths < 0).any():
            raise ValueError("read lengths must be non-negative")
        width = int(lengths.max().item())
        if bases is not None and width > bases.shape[1]:
            raise ValueError("a read length exceeds the base tensor width")
        batch = lengths.shape[0]
        block = None
        if self.context is not None:
            block = BlockState(
                qualities=lengths.new_full((batch, self.config.chunk_size), QUALITY_PAD),
                features=self.quality_embedding.weight.new_zeros((batch, self.context.dimension)),
            )
        return ReadState(
            lengths=lengths.clone(), width=width, bases=bases,
            previous_quality=lengths.new_full((batch,), QUALITY_BOS),
            layers=[None] * len(self.layers), block=block,
        )

    def start_training(self, lengths: torch.Tensor) -> ReadState:
        """Start a batch whose bounded base context arrives with each chunk."""
        return self._new_state(lengths)

    def start_read(self, base_ids: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> ReadState:
        """Start one or more reads with the complete base strings available."""
        if base_ids.ndim == 1:
            base_ids = base_ids.unsqueeze(0)
        if base_ids.ndim != 2 or base_ids.dtype != torch.long or base_ids.shape[0] == 0:
            raise ValueError("base_ids must be a long tensor of shape [batch, width]")
        if lengths is None:
            lengths = base_ids.new_full((base_ids.shape[0],), base_ids.shape[1])
        if lengths.shape != (base_ids.shape[0],) or lengths.device != base_ids.device:
            raise ValueError("lengths must match the base batch and device")
        return self._new_state(lengths, base_ids)

    def _known_features(
        self, state: ReadState, width: int, base_context: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        radius = self.config.base_radius
        first = state.position
        end = first + width
        device = state.lengths.device
        context_positions = torch.arange(first - radius, end + radius, device=device)
        if base_context is None:
            if state.bases is None:
                raise ValueError("base_context is required for a bounded training state")
            indices = context_positions.clamp(0, state.bases.shape[1] - 1)
            base_context = state.bases.index_select(1, indices)
        if (
            base_context.shape != (state.lengths.shape[0], width + 2 * radius)
            or base_context.dtype != torch.long
            or base_context.device != device
        ):
            raise ValueError("base_context must have shape [batch, width + 2 * base_radius]")
        lengths = state.lengths[:, None]
        valid_base = (context_positions >= 0) & (context_positions < lengths)
        bases = base_context.masked_fill(~valid_base, BASE_PAD)
        encoded_bases = self.base_encoder(self.base_embedding(bases).transpose(1, 2)).transpose(1, 2)

        positions = torch.arange(first, end, device=device)[None, :]
        last = (lengths - 1).clamp_min(0)
        positions = torch.minimum(positions, last).float()
        end_distance = last - positions
        position_features = torch.stack((
            positions / last.clamp_min(1),
            torch.log1p(positions) / POSITION_SCALE,
            torch.log1p(end_distance) / POSITION_SCALE,
            (torch.log1p(lengths.float()) / POSITION_SCALE).expand_as(positions),
        ), dim=-1)
        return torch.cat((encoded_bases, position_features), dim=-1)

    def _conditioning(self, state: ReadState) -> Optional[torch.Tensor]:
        if self.context is None:
            return None
        return self.context_projection(self.context.condition(state.block))[:, None, :]

    def _input(
        self, previous: torch.Tensor, known: torch.Tensor, conditioning: Optional[torch.Tensor]
    ) -> torch.Tensor:
        hidden = self.input_projection(torch.cat((self.quality_embedding(previous), known), dim=-1))
        if conditioning is not None:
            hidden = hidden + conditioning
        return hidden

    def _consume(self, state: ReadState, quality_ids: torch.Tensor) -> None:
        width = quality_ids.shape[1]
        offset = state.position % self.config.chunk_size
        if state.block is not None:
            state.block.qualities[:, offset:offset + width].copy_(quality_ids)
        state.previous_quality = quality_ids[:, -1].clone()
        state.position += width
        if offset + width == self.config.chunk_size:
            state.known_features = None
            state.conditioning = None
            if state.block is not None and state.position < state.width:
                self.context.complete(state.block)

    def _require_quality(self, state: ReadState, quality: torch.Tensor) -> None:
        if quality.dtype != torch.long or quality.device != state.lengths.device:
            raise ValueError("quality IDs must be a long tensor on the read device")

    def forward_chunk(
        self, state: ReadState, quality_ids: torch.Tensor,
        *, base_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Score one teacher-forced chunk and advance a differentiable local cache."""
        if state.mode == "coding":
            raise ValueError("cannot mix coding and training calls on one read state")
        self._require_quality(state, quality_ids)
        if quality_ids.ndim != 2 or quality_ids.shape[0] != state.lengths.shape[0]:
            raise ValueError("quality_ids must have shape [batch, width]")
        width = quality_ids.shape[1]
        remaining = self.config.chunk_size - state.position % self.config.chunk_size
        if width <= 0 or width > remaining or state.position + width > state.width:
            raise ValueError("quality chunk must fit within the current block and read batch")
        state.mode = "training"
        shifted = torch.cat((state.previous_quality[:, None], quality_ids[:, :-1]), dim=1)
        known = self._known_features(state, width, base_context)
        hidden = self._input(shifted, known, self._conditioning(state))
        for index, layer in enumerate(self.layers):
            hidden, state.layers[index] = layer.chunk(hidden, state.layers[index])
        logits = self.output(self.norm(hidden))
        self._consume(state, quality_ids)
        return logits

    def detach_state(self, state: ReadState) -> None:
        """Retain only bounded detached history between truncated training chunks."""
        if state.mode != "training":
            return
        state.layers = [
            tuple(tensor.detach().clone() for tensor in cache) if cache is not None else None
            for cache in state.layers
        ]

    @torch.no_grad()
    def predict_step(self, state: ReadState) -> torch.Tensor:
        """Produce one set of logits for the canonical encoder and decoder."""
        if state.mode == "training":
            raise ValueError("cannot mix training and coding calls on one read state")
        if state.bases is None or state.position >= state.width or state.pending:
            raise ValueError("prediction requires available bases and a completed previous step")
        state.mode = "coding"
        offset = state.position % self.config.chunk_size
        if state.known_features is None:
            width = min(self.config.chunk_size, state.width - state.position)
            state.known_features = self._known_features(state, width)
            state.conditioning = self._conditioning(state)
        hidden = self._input(
            state.previous_quality[:, None], state.known_features[:, offset:offset + 1, :],
            state.conditioning,
        )
        for index, layer in enumerate(self.layers):
            hidden, state.layers[index] = layer.step(hidden, state.layers[index], state.position)
        state.pending = True
        return self.output(self.norm(hidden))[:, 0, :]

    @torch.no_grad()
    def advance(self, state: ReadState, q_ids: torch.Tensor) -> None:
        """Make the just-encoded or decoded quality symbol available to future positions."""
        self._require_quality(state, q_ids)
        if not state.pending or q_ids.shape != state.lengths.shape:
            raise ValueError("advance requires a pending prediction and one Q per batch lane")
        self._consume(state, q_ids[:, None])
        state.pending = False

    def forward(
        self, base_ids: torch.Tensor, quality_ids: torch.Tensor, lengths: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Score a complete padded batch, mainly for bounded checks and evaluation."""
        state = self.start_read(base_ids, lengths)
        self._require_quality(state, quality_ids)
        if quality_ids.ndim == 1:
            quality_ids = quality_ids.unsqueeze(0)
        if quality_ids.shape != state.bases.shape:
            raise ValueError("the quality batch must match the base batch shape")
        chunks = [
            self.forward_chunk(state, quality_ids[:, first:min(first + self.config.chunk_size, state.width)])
            for first in range(0, state.width, self.config.chunk_size)
        ]
        # Preserve the input batch shape, including any extra padding beyond all reads.
        padding = quality_ids.shape[1] - state.width
        if padding or not chunks:
            chunks.append(self.output.weight.new_zeros((quality_ids.shape[0], padding, QUALITY_CLASSES)))
        return torch.cat(chunks, dim=1)
