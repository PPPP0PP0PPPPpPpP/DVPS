"""Temporal Neighborhood Reasoning (TNR) module.

Paper references
----------------
Sec. III-B and Fig. 3.  For a query position ``i`` of
frame ``t`` the module aggregates the spatial neighbourhood of the temporally
adjacent frame ``t'``:

    TNR(V^t_i, V^{t'}) = sum_{j in delta^{k,d}_{t'->t}(i)} A^{t'->t}_{ij} V^{t'}_j   (Eq. 1)

with

    t' = t - 1  if  t > 1,      t' = T  if  t = 1                              (Eq. 2)

where ``delta^{k,d}_{t'->t}(i)`` is the neighbourhood of position ``i`` in
frame ``t'`` defined by a convolution kernel of size ``k`` and dilation ``d``
and ``A^{t'->t}_{ij}`` are the normalized dot-product attention weights
between the query and every neighbouring key.

Fig. 3(c) shows the implementation: one linear map for the query, a
"Neighborhood Unfold" of the adjacent frame followed by one linear map for
the keys and one for the values, softmax-normalized attention over the
neighbourhood, and the residual sum with the query feature.  The paper's
figure contains exactly three linear maps and a residual, with no output
projection and no normalization layer; this module follows the figure
(``k = 5``, ``d = 2`` per Sec. IV-B).

The reference code base (LGRNet, ``models/encoder/neighborhood_qk.py``) uses a
multi-head variant with an output projection and a layer normalization after
the residual.  Those extra operations are not part of the paper and are
therefore not used by default; ``num_heads`` remains configurable for
reproducing that variant.

``TODO(paper-unspecified)``: the paper only says that the attention
coefficients are "normalized dot products"; the exact scaling and the border
handling are not fixed.  This implementation uses the standard
``1 / sqrt(dim)`` scaling of a single head and zero padding, which makes the
border behave like an ordinary convolution with the same kernel.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def neighbour_frame_indices(num_frames: int) -> List[int]:
    """Return the adjacent frame ``t'`` of every frame (Eq. 2).

    The paper indexes frames from one, so ``t' = T`` for the first frame and
    ``t' = t - 1`` otherwise.  The returned list is zero-based.

    Args:
        num_frames: Number of frames ``T`` in the clip.

    Returns:
        For every frame index ``t`` in ``[0, T)`` the index of its temporal
        neighbour.
    """
    if num_frames < 1:
        raise ValueError(f"num_frames must be positive, got {num_frames}.")
    return [frame - 1 if frame > 0 else num_frames - 1 for frame in range(num_frames)]


class TemporalNeighborhoodReasoning(nn.Module):
    """Multi-head neighbourhood attention over the adjacent frame (Sec. III-B).

    The module is scale-agnostic and is applied with shared parameters to
    every pyramid level selected by :class:`dvps.model.DVPS` (Sec. III-B:
    "a multi-scale parameter-sharing scheme enables efficient and consistent
    fusion of neighborhood information").

    Args:
        dim: Feature width ``c'``.
        num_heads: Number of attention heads; Eq. (1) and Fig. 3(c) describe a
            single attention map, so the default is one.  The reference
            implementation uses eight heads.
        kernel_size: Neighbourhood size ``k`` (5 in the paper).
        dilation: Neighbourhood dilation ``d`` (2 in the paper).
        dropout: Dropout probability applied to the attention output.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 1,
        kernel_size: int = 5,
        dilation: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}.")
        if num_heads <= 0 or dim % num_heads != 0:
            raise ValueError(
                f"num_heads must divide dim; got num_heads={num_heads}, dim={dim}."
            )
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(
                f"kernel_size must be a positive odd number, got {kernel_size}."
            )
        if dilation <= 0:
            raise ValueError(f"dilation must be positive, got {dilation}.")

        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.num_neighbours = self.kernel_size * self.kernel_size
        self.padding = self.dilation * (self.kernel_size // 2)
        self.scale = float(self.head_dim) ** -0.5

        self.query = nn.Linear(self.dim, self.dim)
        self.key_value = nn.Linear(self.dim, 2 * self.dim)
        self.dropout = nn.Dropout(dropout)

    def _project(self, layer: nn.Linear, features: Tensor) -> Tensor:
        """Apply a channel-wise linear map to ``(B, T, C, H, W)`` features."""
        channel_last = features.permute(0, 1, 3, 4, 2)
        return layer(channel_last).permute(0, 1, 4, 2, 3)

    def _attention(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
    ) -> Tensor:
        """Neighbourhood attention for one frame.

        Args:
            query: ``(B, C, H, W)`` queries of the current frame.
            key: ``(B, C, H, W)`` keys of the adjacent frame.
            value: ``(B, C, H, W)`` values of the adjacent frame.

        Returns:
            Attended features of shape ``(B, C, H, W)``.
        """
        batch, channels, height, width = query.shape
        tokens = height * width

        queries = query.permute(0, 2, 3, 1).reshape(
            batch, tokens, self.num_heads, self.head_dim
        ).permute(0, 2, 1, 3)  # (B, heads, HW, D)

        unfolded_keys = F.unfold(
            key,
            kernel_size=self.kernel_size,
            dilation=self.dilation,
            padding=self.padding,
        )  # (B, C * kk, HW)
        unfolded_values = F.unfold(
            value,
            kernel_size=self.kernel_size,
            dilation=self.dilation,
            padding=self.padding,
        )
        unfolded_keys = unfolded_keys.view(
            batch, channels, self.num_neighbours, tokens
        )
        unfolded_values = unfolded_values.view(
            batch, channels, self.num_neighbours, tokens
        )
        keys = unfolded_keys.permute(0, 3, 2, 1).reshape(
            batch, tokens, self.num_neighbours, self.num_heads, self.head_dim
        )
        values = unfolded_values.permute(0, 3, 2, 1).reshape(
            batch, tokens, self.num_neighbours, self.num_heads, self.head_dim
        )
        keys = keys.permute(0, 3, 1, 2, 4)    # (B, heads, HW, kk, D)
        values = values.permute(0, 3, 1, 2, 4)

        logits = torch.einsum("bhqd,bhqkd->bhqk", queries, keys) * self.scale
        weights = logits.softmax(dim=-1)
        attended = torch.einsum(
            "bhqk,bhqkd->bhqd", self.dropout(weights), values
        )  # (B, heads, HW, D)

        attended = attended.permute(0, 2, 1, 3).reshape(
            batch, height, width, channels
        )
        return attended.permute(0, 3, 1, 2).contiguous()

    def forward(self, features: Tensor) -> Tensor:
        """Refine a clip of feature maps with temporal neighbourhood attention.

        Args:
            features: Feature maps of shape ``(B, T, C, H, W)`` for one pyramid
                level, where ``C`` equals ``dim``.  Frames are ordered
                chronologically.

        Returns:
            Refined features of the same shape.
        """
        if features.dim() != 5:
            raise ValueError(
                "TemporalNeighborhoodReasoning expects (B, T, C, H, W), got a "
                f"tensor with {features.dim()} dimensions."
            )
        batch, frames, channels, height, width = features.shape
        if channels != self.dim:
            raise ValueError(f"Expected {self.dim} channels, got {channels}.")

        queries = self._project(self.query, features)
        key_values = self._project(self.key_value, features)
        keys, values = key_values.chunk(2, dim=2)

        refined: List[Tensor] = []
        for frame, source in enumerate(neighbour_frame_indices(frames)):
            attended = self._attention(
                queries[:, frame],
                keys[:, source],
                values[:, source],
            )
            refined.append(attended)

        return features + self.dropout(torch.stack(refined, dim=1))
