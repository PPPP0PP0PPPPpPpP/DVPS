"""Multi-scale harmonisation, mask-feature fusion and the query decoder.

Paper references
----------------
Sec. III-A: the pyramid levels are projected to a common
width ``c'`` "via unbiased convolution followed by group normalization layers";
Fig. 2 shows a decoder that turns the features into per-frame masks.

The concrete layout follows the code base that DVPS builds on (LGRNet):
``output/VIS/sunseg/pvt/pvt.py`` configures ``d_model = 64``, 1x1 bias-free
projections with ``gn_32`` for the ``res3, res4, res5`` levels, an FPN step
that builds the ``res2`` mask features, and a Mask2Former-video query decoder
with 10 queries, 3 layers, 8 heads and a 2048-wide feed-forward network.

``TODO(paper-unspecified)``: the paper does not describe the harmonisation
width, the decoder layout, the number of queries or the position encoding.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class PyramidProjection(nn.Module):
    """Project pyramid levels to a shared width (Sec. III-A).

    Each level goes through a bias-free ("unbiased") 1x1 convolution and a
    group normalization, as in the LGRNet configuration (``gn_32``).
    """

    def __init__(
        self,
        in_channels: Sequence[int],
        embed_dim: int,
        norm_groups: int = 32,
    ) -> None:
        super().__init__()
        widths = tuple(int(width) for width in in_channels)
        if not widths:
            raise ValueError("in_channels must contain at least one level.")
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be positive, got {embed_dim}.")
        if norm_groups <= 0 or embed_dim % norm_groups != 0:
            raise ValueError(
                f"norm_groups must divide embed_dim; got norm_groups={norm_groups} "
                f"and embed_dim={embed_dim}."
            )

        self.in_channels = widths
        self.embed_dim = int(embed_dim)
        self.norm_groups = int(norm_groups)
        self.projections = nn.ModuleList(
            nn.Conv2d(width, self.embed_dim, kernel_size=1, bias=False)
            for width in self.in_channels
        )
        self.normalizations = nn.ModuleList(
            nn.GroupNorm(self.norm_groups, self.embed_dim)
            for _ in self.in_channels
        )

    def forward(self, pyramid: Sequence[Tensor]) -> List[Tensor]:
        if len(pyramid) != len(self.projections):
            raise ValueError(
                f"Expected {len(self.projections)} levels, got {len(pyramid)}."
            )
        projected = []
        for index, (projection, normalization, level) in enumerate(
            zip(self.projections, self.normalizations, pyramid)
        ):
            if level.shape[1] != self.in_channels[index]:
                raise ValueError(
                    f"Level {index} has {level.shape[1]} channels, expected "
                    f"{self.in_channels[index]}."
                )
            projected.append(normalization(projection(level)))
        return projected


class MaskFeatureFusion(nn.Module):
    """FPN step that builds the mask-scale features ``res2``.

    The reference encoder builds the finest mask features by laterally
    projecting the backbone's stride-4 level and adding the upsampled encoded
    stride-8 level, followed by group normalization.
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        norm_groups: int = 32,
    ) -> None:
        super().__init__()
        if norm_groups <= 0 or embed_dim % norm_groups != 0:
            raise ValueError(
                f"norm_groups must divide embed_dim; got norm_groups={norm_groups} "
                f"and embed_dim={embed_dim}."
            )
        self.lateral = nn.Conv2d(in_channels, embed_dim, kernel_size=1, bias=False)
        self.lateral_norm = nn.GroupNorm(norm_groups, embed_dim)
        self.output_norm = nn.GroupNorm(norm_groups, embed_dim)

    def forward(self, finest_level: Tensor, encoded_finest: Tensor) -> Tensor:
        """Fuse the backbone's finest level with the encoded stride-8 level.

        Args:
            finest_level: Backbone level ``res2`` of shape ``(N, C, H/4, W/4)``.
            encoded_finest: Encoded ``res3`` level of shape ``(N, c', H/8, W/8)``.

        Returns:
            Mask features of shape ``(N, c', H/4, W/4)``.
        """
        lateral = self.lateral_norm(self.lateral(finest_level))
        upsampled = F.interpolate(
            encoded_finest,
            size=lateral.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return self.output_norm(lateral + upsampled)


def _sine_embedding(
    length: int,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
    temperature: float = 10000.0,
) -> Tensor:
    """One-dimensional sinusoidal embedding of shape ``(length, dim)``."""
    if dim % 2 != 0:
        raise ValueError(f"dim must be even, got {dim}.")
    positions = torch.arange(length, device=device, dtype=torch.float32)
    frequencies = torch.exp(
        torch.arange(dim // 2, device=device, dtype=torch.float32)
        * (-math.log(temperature) / (dim // 2))
    )
    angles = positions[:, None] * frequencies[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=-1).to(dtype)


class PositionEmbedding3D(nn.Module):
    """Sinusoidal encoding of (time, height, width) positions.

    ``TODO(paper-unspecified)``: the paper does not describe a position
    encoding; this is the standard sine encoding used by video query decoders
    (the reference implementation uses a 3D sine encoding as well).
    """

    def __init__(self, dim: int, temperature: float = 10000.0) -> None:
        super().__init__()
        if dim <= 0 or dim % 2 != 0:
            raise ValueError(f"dim must be a positive even number, got {dim}.")
        self.dim = int(dim)
        self.temperature = float(temperature)
        self.height_channels = self.dim // 2
        self.width_channels = self.dim - self.height_channels

    def forward(
        self,
        frames: int,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Return an encoding of shape ``(1, dim, frames, height, width)``."""
        device = torch.device("cpu") if device is None else device
        time = _sine_embedding(
            frames, self.dim, device, dtype, self.temperature
        )
        vertical = _sine_embedding(
            height, self.height_channels, device, dtype, self.temperature
        )
        horizontal = _sine_embedding(
            width, self.width_channels, device, dtype, self.temperature
        )
        spatial = torch.cat(
            [
                vertical[:, None, :].expand(height, width, -1),
                horizontal[None, :, :].expand(height, width, -1),
            ],
            dim=-1,
        )  # (height, width, dim)
        encoding = spatial[None, :, :, :] + time[:, None, None, :]
        return encoding.permute(3, 0, 1, 2).unsqueeze(0)


class Mask2FormerBlock(nn.Module):
    """Cross attention (optionally mask-guided), self attention and FFN."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.cross_attention = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=False
        )
        self.cross_norm = nn.LayerNorm(dim)
        self.self_attention = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=False
        )
        self.self_norm = nn.LayerNorm(dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, dim),
        )
        self.ffn_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        queries: Tensor,
        query_positions: Tensor,
        memory: Tensor,
        memory_positions: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Refine ``(Q, B, C)`` queries against ``(M, B, C)`` memory tokens."""
        cross = self.cross_attention(
            queries + query_positions,
            memory + memory_positions,
            memory,
            attn_mask=attention_mask,
            need_weights=False,
        )[0]
        queries = self.cross_norm(queries + self.dropout(cross))

        keys = queries + query_positions
        self_attended = self.self_attention(
            keys, keys, queries, need_weights=False
        )[0]
        queries = self.self_norm(queries + self.dropout(self_attended))

        queries = self.ffn_norm(queries + self.dropout(self.feed_forward(queries)))
        return queries


class MaskHead(nn.Module):
    """Three-layer MLP mapping a query to a mask embedding (Mask2Former style)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
        )

    def forward(self, queries: Tensor) -> Tensor:
        return self.layers(queries)


class QueryMaskDecoder(nn.Module):
    """Mask2Former-video style query decoder (LGRNet configuration).

    A set of learnable queries (10 by default) is refined over three layers of
    cross attention against the multi-scale encoded features, self attention
    and a feed-forward network.  Each layer predicts a class distribution and
    a mask per query; the predicted masks guide the cross attention of the
    following layer (Mask2Former masked attention).

    Args:
        embed_dim: Feature width ``c'`` (64 in the reference configuration).
        num_queries: Number of learnable queries (10 in the reference).
        num_layers: Number of decoder layers (3 in the reference).
        num_heads: Attention heads (8 in the reference).
        ffn_dim: Feed-forward width (2048 in the reference).
        mask_stride: Spatial stride of the mask features (4 in the reference).
        dropout: Dropout probability of the attention layers.
    """

    def __init__(
        self,
        embed_dim: int = 64,
        num_queries: int = 10,
        num_layers: int = 3,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        mask_stride: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads "
                f"({num_heads})."
            )
        if num_queries < 1 or num_layers < 1:
            raise ValueError("num_queries and num_layers must be positive.")
        if mask_stride < 1:
            raise ValueError(f"mask_stride must be positive, got {mask_stride}.")

        self.embed_dim = int(embed_dim)
        self.num_queries = int(num_queries)
        self.num_layers = int(num_layers)
        self.mask_stride = int(mask_stride)

        self.query_features = nn.Embedding(self.num_queries, self.embed_dim)
        self.query_positions = nn.Embedding(self.num_queries, self.embed_dim)
        nn.init.trunc_normal_(self.query_features.weight, std=0.02)
        nn.init.trunc_normal_(self.query_positions.weight, std=0.02)

        self.position_encoding = PositionEmbedding3D(self.embed_dim)
        self.level_embeddings = nn.Embedding(self.num_layers, self.embed_dim)
        self.layers = nn.ModuleList(
            Mask2FormerBlock(self.embed_dim, num_heads, ffn_dim, dropout=dropout)
            for _ in range(self.num_layers)
        )
        self.mask_head = MaskHead(self.embed_dim)
        self.query_norm = nn.LayerNorm(self.embed_dim)

    def _mask_logits(self, queries: Tensor, mask_features: Tensor) -> Tensor:
        """Predict ``(B, Q, T, h, w)`` mask logits from ``(Q, B, C)`` queries."""
        mask_embeddings = self.mask_head(self.query_norm(queries))
        mask_embeddings = mask_embeddings.transpose(0, 1).contiguous()
        return torch.einsum(
            "bqc,bcthw->bqthw", mask_embeddings, mask_features
        )

    def _attention_mask(
        self,
        mask_logits: Tensor,
        target_size: Sequence[int],
        num_heads: int,
    ) -> Tensor:
        """Build the mask-guided attention mask for the next layer.

        Args:
            mask_logits: ``(B, Q, T, h, w)`` logits of the previous layer.
            target_size: Spatial size of the next memory level.

        Returns:
            Boolean mask of shape ``(B * heads, Q, T * target_h * target_w)``
            where ``True`` entries are masked out.
        """
        batch, num_queries, frames, height, width = mask_logits.shape
        masks = mask_logits.reshape(batch * num_queries, frames, height, width)
        masks = F.interpolate(
            masks, size=tuple(target_size), mode="bilinear", align_corners=False
        )
        background = (masks.sigmoid() < 0.5).reshape(
            batch, num_queries, frames * target_size[0] * target_size[1]
        )
        empty = background.all(dim=-1, keepdim=True)
        background = background & ~empty
        return (
            background.unsqueeze(1)
            .repeat(1, num_heads, 1, 1)
            .reshape(batch * num_heads, num_queries, -1)
        )

    def forward(
        self,
        memory_scales: Sequence[Tensor],
        mask_features: Tensor,
    ) -> dict:
        """Decode a clip.

        Args:
            memory_scales: Encoded pyramid levels ordered coarse-to-fine;
                each has shape ``(B, c', T, h, w)``.
            mask_features: Mask-scale features of shape ``(B, c', T, H/4, W/4)``.

        Returns:
            A dictionary with ``pred_masks`` of shape ``(B, T, Q, H, W)``
            (mask logits).
        """
        if not memory_scales:
            raise ValueError("memory_scales must contain at least one level.")
        if mask_features.dim() != 5:
            raise ValueError("mask_features must be (B, c', T, h, w).")

        batch, channels, frames, _, _ = mask_features.shape
        if channels != self.embed_dim:
            raise ValueError(
                f"mask_features has {channels} channels, expected {self.embed_dim}."
            )

        memories: List[Tensor] = []
        memory_positions: List[Tensor] = []
        memory_sizes: List[tuple] = []
        for level, features in enumerate(memory_scales):
            if features.shape[0] != batch or features.shape[2] != frames:
                raise ValueError(
                    "Every memory level must share (B, T) with mask_features."
                )
            if features.shape[1] != self.embed_dim:
                raise ValueError(
                    f"Memory level {level} has {features.shape[1]} channels, "
                    f"expected {self.embed_dim}."
                )
            height, width = features.shape[-2:]
            memory_sizes.append((height, width))
            memories.append(
                features.permute(2, 0, 3, 4, 1).reshape(
                    frames * height * width, batch, self.embed_dim
                )
            )
            positions = self.position_encoding(
                frames, height, width, features.device, features.dtype
            )
            positions = positions.expand(batch, -1, -1, -1, -1)
            memory_positions.append(
                positions.permute(2, 0, 3, 4, 1).reshape(
                    frames * height * width, batch, self.embed_dim
                )
            )

        queries = self.query_features.weight[:, None, :].repeat(1, batch, 1)
        query_positions = self.query_positions.weight[:, None, :].repeat(
            1, batch, 1
        )

        mask_logits = self._mask_logits(queries, mask_features)

        for layer_index, layer in enumerate(self.layers):
            level = layer_index % len(memory_scales)
            attention_mask = self._attention_mask(
                mask_logits, memory_sizes[level], layer.cross_attention.num_heads
            )
            memory = memories[level] + self.level_embeddings.weight[level][
                None, None, :
            ]
            queries = layer(
                queries,
                query_positions,
                memory,
                memory_positions[level],
                attention_mask=attention_mask,
            )
            mask_logits = self._mask_logits(queries, mask_features)

        masks = F.interpolate(
            mask_logits.reshape(
                batch * self.num_queries, frames, *mask_logits.shape[-2:]
            ),
            scale_factor=self.mask_stride,
            mode="bilinear",
            align_corners=False,
        )
        masks = masks.reshape(batch, self.num_queries, frames, *masks.shape[-2:])
        masks = masks.permute(0, 2, 1, 3, 4).contiguous()
        return {"pred_masks": masks}
