"""Feature-pyramid backbones for DVPS.

Paper reference
---------------
Sec. III-A: features are extracted from a clip with a
"hierarchical feature extraction backbone" that produces ``S`` levels with
``c`` channels each.  The paper neither names the backbone nor gives its
configuration, so this release follows the configuration of the code base that
the paper builds on (LGRNet, ``output/VIS/sunseg/pvt/pvt.py`` and
``models/backbone/pvtv2.py``): a PVTv2 (B2 by default) pyramid with four levels
``res2 ... res5`` at strides ``4, 8, 16, 32`` and channel widths
``64, 128, 320, 512``.

No pre-trained weights are included (the release policy excludes them); the
backbone is randomly initialized unless the caller loads a state dict.

``TODO(paper-unspecified)``: the paper does not name the backbone, its depth,
widths or pre-training source.  :class:`HierarchicalBackbone` is the injection
contract for other backbones.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class HierarchicalBackbone(nn.Module):
    """Multi-scale image backbone consumed by DVPS.

    A subclass must expose:

    Attributes:
        out_channels: Channel width of every pyramid level, ordered from the
            finest level (highest spatial resolution) to the coarsest one.
        strides: Spatial stride of every pyramid level with respect to the
            network input, in the same order as ``out_channels``.

    ``forward`` must map a batch of images of shape ``(N, C_in, H, W)`` to one
    feature map per pyramid level, each of shape
    ``(N, out_channels[s], H / strides[s], W / strides[s])``.  DVPS applies the
    backbone frame by frame, so ``N`` is ``batch * frames``.
    """

    out_channels: Sequence[int]
    strides: Sequence[int]

    def forward(self, images: Tensor) -> Sequence[Tensor]:
        """Extract a feature pyramid from a batch of images."""
        raise NotImplementedError(
            "HierarchicalBackbone subclasses must implement forward(images)."
        )


class DropPath(nn.Module):
    """Stochastic depth (identity at evaluation time)."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= drop_prob <= 1.0:
            raise ValueError(f"drop_prob must be in [0, 1], got {drop_prob}.")
        self.drop_prob = float(drop_prob)

    def forward(self, tokens: Tensor) -> Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return tokens
        keep_prob = 1.0 - self.drop_prob
        shape = (tokens.shape[0],) + (1,) * (tokens.dim() - 1)
        mask = tokens.new_empty(shape).bernoulli_(keep_prob)
        return tokens * mask / keep_prob

    def extra_repr(self) -> str:
        return f"drop_prob={self.drop_prob}"


class OverlapPatchEmbed(nn.Module):
    """Overlapping convolution patch embedding used by PVTv2."""

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        patch_size: int,
        stride: int,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.projection = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=stride,
            padding=patch_size // 2,
        )
        self.normalization = nn.LayerNorm(embed_dim, eps=norm_eps)

    def forward(self, images: Tensor) -> tuple:
        features = self.projection(images)
        _, _, height, width = features.shape
        tokens = features.flatten(2).transpose(1, 2)
        return self.normalization(tokens), height, width


class SpatialReductionAttention(nn.Module):
    """PVTv2 spatial-reduction attention."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        sr_ratio: int,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(
                f"dim ({dim}) must be divisible by num_heads ({num_heads})."
            )
        if sr_ratio < 1:
            raise ValueError(f"sr_ratio must be positive, got {sr_ratio}.")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.sr_ratio = sr_ratio

        self.query = nn.Linear(dim, dim, bias=qkv_bias)
        self.key_value = nn.Linear(dim, 2 * dim, bias=qkv_bias)
        self.projection = nn.Linear(dim, dim)
        if sr_ratio > 1:
            self.reduction = nn.Conv2d(
                dim, dim, kernel_size=sr_ratio, stride=sr_ratio
            )
            self.reduction_norm = nn.LayerNorm(dim)

    def forward(self, tokens: Tensor, height: int, width: int) -> Tensor:
        batch, length, channels = tokens.shape
        queries = self.query(tokens).reshape(
            batch, length, self.num_heads, self.head_dim
        ).permute(0, 2, 1, 3)

        reduced = tokens
        if self.sr_ratio > 1:
            reduced = tokens.permute(0, 2, 1).reshape(
                batch, channels, height, width
            )
            reduced = self.reduction(reduced).flatten(2).permute(0, 2, 1)
            reduced = self.reduction_norm(reduced)
        keys_values = self.key_value(reduced).reshape(
            batch, -1, 2, self.num_heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        keys, values = keys_values[0], keys_values[1]

        logits = torch.matmul(queries, keys.transpose(-2, -1)) * self.scale
        attention = logits.softmax(dim=-1)
        attended = torch.matmul(attention, values).transpose(1, 2).reshape(
            batch, length, channels
        )
        return self.projection(attended)


class ConvFeedForward(nn.Module):
    """PVTv2 feed-forward network with a depthwise convolution."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.depthwise = nn.Conv2d(
            hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1,
            groups=hidden_dim,
        )
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, tokens: Tensor, height: int, width: int) -> Tensor:
        batch, length, _ = tokens.shape
        tokens = self.fc1(tokens)
        channels = tokens.shape[-1]
        tokens = tokens.transpose(1, 2).reshape(batch, channels, height, width)
        tokens = F.gelu(self.depthwise(tokens))
        tokens = tokens.flatten(2).transpose(1, 2)
        return self.fc2(tokens)


class PVTv2Block(nn.Module):
    """Pre-norm transformer block: spatial-reduction attention + conv FFN."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        sr_ratio: int,
        drop_path: float = 0.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=norm_eps)
        self.attention = SpatialReductionAttention(dim, num_heads, sr_ratio)
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim, eps=norm_eps)
        self.feed_forward = ConvFeedForward(dim, int(dim * mlp_ratio))

    def forward(self, tokens: Tensor, height: int, width: int) -> Tensor:
        tokens = tokens + self.drop_path(
            self.attention(self.norm1(tokens), height, width)
        )
        tokens = tokens + self.drop_path(
            self.feed_forward(self.norm2(tokens), height, width)
        )
        return tokens


class PVTv2Backbone(HierarchicalBackbone):
    """PVTv2 feature pyramid (B2 configuration by default).

    Four stages with strides 4, 8, 16 and 32; the stage outputs are the
    ``res2 ... res5`` levels used by DVPS.  The architecture follows PVTv2
    (Wang et al., "PVT v2: Improved baselines with pyramid vision
    transformer"); no pre-trained weights are loaded.

    Args:
        in_channels: Number of input image channels.
        embed_dims: Channel width of every stage.
        depths: Number of transformer blocks per stage.
        num_heads: Attention heads per stage.
        mlp_ratios: Feed-forward expansion ratio per stage.
        sr_ratios: Spatial-reduction ratio per stage.
        drop_path_rate: Maximum stochastic-depth probability (linearly
            increased over the blocks).
        norm_eps: Layer-normalization epsilon.
    """

    def __init__(
        self,
        in_channels: int = 3,
        embed_dims: Sequence[int] = (64, 128, 320, 512),
        depths: Sequence[int] = (3, 4, 6, 3),
        num_heads: Sequence[int] = (1, 2, 5, 8),
        mlp_ratios: Sequence[float] = (8.0, 8.0, 4.0, 4.0),
        sr_ratios: Sequence[int] = (8, 4, 2, 1),
        drop_path_rate: float = 0.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}.")
        widths = tuple(int(width) for width in embed_dims)
        stage_depths = tuple(int(depth) for depth in depths)
        stage_heads = tuple(int(head) for head in num_heads)
        stage_ratios = tuple(float(ratio) for ratio in mlp_ratios)
        stage_sr = tuple(int(ratio) for ratio in sr_ratios)
        lengths = {
            len(widths), len(stage_depths), len(stage_heads),
            len(stage_ratios), len(stage_sr),
        }
        if len(lengths) != 1 or not widths:
            raise ValueError(
                "embed_dims, depths, num_heads, mlp_ratios and sr_ratios must "
                "have the same non-zero length."
            )
        if any(width <= 0 for width in widths):
            raise ValueError(f"embed_dims must be positive: {widths}.")
        if any(depth < 1 for depth in stage_depths):
            raise ValueError(f"depths must be positive: {stage_depths}.")
        if any(head < 1 for head in stage_heads):
            raise ValueError(f"num_heads must be positive: {stage_heads}.")
        if any(sr < 1 for sr in stage_sr):
            raise ValueError(f"sr_ratios must be positive: {stage_sr}.")

        self._out_channels = widths
        self._strides = tuple(4 * (2 ** index) for index in range(len(widths)))

        # Overlapping patch embeddings: first stage 7x7/4, later stages 3x3/2.
        self.patch_embeddings = nn.ModuleList()
        for index, width in enumerate(widths):
            in_dim = in_channels if index == 0 else widths[index - 1]
            patch_size = 7 if index == 0 else 3
            self.patch_embeddings.append(
                OverlapPatchEmbed(
                    in_dim, width, patch_size=patch_size, stride=2 if index else 4,
                    norm_eps=norm_eps,
                )
            )

        total_blocks = sum(stage_depths)
        drop_paths = [
            drop_path_rate * index / max(total_blocks - 1, 1)
            for index in range(total_blocks)
        ]
        self.stages = nn.ModuleList()
        self.stage_norms = nn.ModuleList()
        offset = 0
        for index, width in enumerate(widths):
            self.stages.append(
                nn.ModuleList(
                    PVTv2Block(
                        width,
                        stage_heads[index],
                        stage_ratios[index],
                        stage_sr[index],
                        drop_path=drop_paths[offset + block],
                        norm_eps=norm_eps,
                    )
                    for block in range(stage_depths[index])
                )
            )
            self.stage_norms.append(nn.LayerNorm(width, eps=norm_eps))
            offset += stage_depths[index]

    @property
    def out_channels(self) -> tuple:
        return self._out_channels

    @property
    def strides(self) -> tuple:
        return self._strides

    def forward(self, images: Tensor) -> Sequence[Tensor]:
        features = []
        stage_input = images
        for patch_embed, blocks, norm in zip(
            self.patch_embeddings, self.stages, self.stage_norms
        ):
            tokens, height, width = patch_embed(stage_input)
            for block in blocks:
                tokens = block(tokens, height, width)
            tokens = norm(tokens)
            stage_output = (
                tokens.reshape(tokens.shape[0], height, width, -1)
                .permute(0, 3, 1, 2)
                .contiguous()
            )
            features.append(stage_output)
            stage_input = stage_output
        return features

    def extra_repr(self) -> str:
        return f"out_channels={self._out_channels}, strides={self._strides}"
