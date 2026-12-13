"""Compression layer between TNR and MAQ.

Paper reference
----------------
Sec. III-A: "Following temporal refinement by TNR,
features for each frame undergo dimensionality reduction using a learned
compression layer, generating compact key-value pairs that serve as inputs for
the subsequent motion anchor query (MAQ) module."

Fig. 2 draws this layer as an MLP placed on the TNR output, producing the
key/value stack consumed by both motion-anchor trackers.

``TODO(paper-unspecified)``: the paper does not give the width or
the depth of the MLP, nor whether it shares parameters across pyramid levels.
Here every level uses its own compression layer with a two-layer MLP.
"""

from __future__ import annotations

from typing import Optional

from torch import Tensor, nn


class KeyValueCompression(nn.Module):
    """Per-pixel MLP reducing TNR features to the MAQ key/value width."""

    def __init__(
        self,
        dim: int,
        out_dim: int,
        hidden_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        if dim <= 0 or out_dim <= 0:
            raise ValueError(
                f"dim and out_dim must be positive, got dim={dim}, out_dim={out_dim}."
            )
        hidden_dim = int(hidden_dim if hidden_dim is not None else dim)
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")

        self.dim = int(dim)
        self.out_dim = int(out_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.out_dim),
        )

    def forward(self, features: Tensor) -> Tensor:
        """Compress the channels of every pixel of a clip.

        Args:
            features: Feature maps of shape ``(B, T, C, H, W)``.

        Returns:
            Compressed feature maps of shape ``(B, T, out_dim, H, W)``.
        """
        if features.dim() != 5:
            raise ValueError(
                "KeyValueCompression expects (B, T, C, H, W), got a tensor with "
                f"{features.dim()} dimensions."
            )
        batch, frames, channels, height, width = features.shape
        if channels != self.dim:
            raise ValueError(f"Expected {self.dim} channels, got {channels}.")

        tokens = features.permute(0, 1, 3, 4, 2).reshape(
            batch * frames * height * width, channels
        )
        compressed = self.mlp(tokens).reshape(
            batch, frames, height, width, self.out_dim
        )
        return compressed.permute(0, 1, 4, 2, 3)
