"""Local attention for bounded training and incremental range coding."""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class SlidingCache:
    keys: torch.Tensor
    values: torch.Tensor


class LocalAttention(nn.Module):
    def __init__(self, dimension: int, heads: int, window: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dimension // heads
        self.window = window
        self.qkv = nn.Linear(dimension, 3 * dimension)
        self.output = nn.Linear(dimension, dimension)

    def _project(self, x: torch.Tensor):
        batch, width, _ = x.shape
        projected = self.qkv(x).view(batch, width, 3, self.heads, self.head_dim)
        return projected.permute(2, 0, 3, 1, 4).unbind(0)

    def _merge(self, values: torch.Tensor):
        batch, _, width, _ = values.shape
        return self.output(values.transpose(1, 2).reshape(batch, width, -1))

    def chunk(
        self, x: torch.Tensor, history: Optional[Tuple[torch.Tensor, torch.Tensor]]
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        query, keys, values = self._project(x)
        if history is not None:
            keys = torch.cat((history[0], keys), dim=-2)
            values = torch.cat((history[1], values), dim=-2)

        width = x.shape[1]
        history_width = keys.shape[-2] - width
        tile_width = min(128, self.window)
        tiles = []
        for first in range(0, width, tile_width):
            end = min(first + tile_width, width)
            first_query = history_width + first
            end_query = history_width + end
            first_key = max(0, first_query - self.window + 1)
            q_positions = torch.arange(first_query, end_query, device=x.device)
            k_positions = torch.arange(first_key, end_query, device=x.device)
            distance = q_positions[:, None] - k_positions
            mask = (distance >= 0) & (distance < self.window)
            tiles.append(F.scaled_dot_product_attention(
                query[:, :, first:end, :],
                keys[:, :, first_key:end_query, :],
                values[:, :, first_key:end_query, :],
                attn_mask=mask,
            ))

        # The next query contributes one key of its own to the window.
        retain_from = max(0, keys.shape[-2] - self.window + 1)
        next_history = keys[:, :, retain_from:, :], values[:, :, retain_from:, :]
        return self._merge(torch.cat(tiles, dim=-2)), next_history

    def step(
        self, x: torch.Tensor, cache: Optional[SlidingCache], position: int
    ) -> Tuple[torch.Tensor, SlidingCache]:
        query, key, value = self._project(x)
        if cache is None:
            shape = (x.shape[0], self.heads, self.window, self.head_dim)
            cache = SlidingCache(key.new_empty(shape), value.new_empty(shape))

        slot = position % self.window
        cache.keys[:, :, slot:slot + 1, :].copy_(key)
        cache.values[:, :, slot:slot + 1, :].copy_(value)
        observed = min(position + 1, self.window)
        # Position information travels with each key, so the ring needs no reordering.
        values = F.scaled_dot_product_attention(
            query, cache.keys[:, :, :observed, :], cache.values[:, :, :observed, :]
        )
        return self._merge(values), cache


class EncoderBlock(nn.Module):
    def __init__(self, dimension: int, heads: int, feedforward_dim: int, window: int):
        super().__init__()
        self.attention_norm = nn.LayerNorm(dimension)
        self.attention = LocalAttention(dimension, heads, window)
        self.feedforward_norm = nn.LayerNorm(dimension)
        self.feedforward = nn.Sequential(
            nn.Linear(dimension, feedforward_dim), nn.GELU(), nn.Linear(feedforward_dim, dimension)
        )

    def chunk(self, x: torch.Tensor, history):
        attended, history = self.attention.chunk(self.attention_norm(x), history)
        x = x + attended
        return x + self.feedforward(self.feedforward_norm(x)), history

    def step(self, x: torch.Tensor, cache: Optional[SlidingCache], position: int):
        attended, cache = self.attention.step(self.attention_norm(x), cache, position)
        x = x + attended
        return x + self.feedforward(self.feedforward_norm(x)), cache
