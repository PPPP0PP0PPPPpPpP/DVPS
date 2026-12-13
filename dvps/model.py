"""DVPS: Decoupled Video Polyp Segmentation.

Paper reference
----------------
"DVPS: Decoupled Video Polyp Segmentation via Temporal Neighborhood Reasoning
and Motion Anchor Query", Sec. III-A and Fig. 2.  The model is
built on the code base it derives from (LGRNet for the backbone, harmonisation
and query decoder; DVIS-DAQ for the motion anchor trackers), following the
configuration in ``output/VIS/sunseg/pvt/pvt.py``: PVTv2 features, a common
width of 64, 10 decoder queries, 8 attention heads and a 2048-wide
feed-forward network.

Pipeline: a clip is processed frame by frame by the hierarchical backbone; the
encoded pyramid levels are projected to the common width ``c'``; a shared TNR
module refines them with temporal neighbourhood attention; a query decoder
produces the initial per-frame masks; a compression layer turns the refined
features into key/value tokens; the MAQ dual tracker refines the queries per
frame; the two tracker branches are rectified (Fig. 2) and the shared
mask/class head decodes the result; the best-scoring query provides the final
mask.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .backbone import HierarchicalBackbone, PVTv2Backbone
from .compression import KeyValueCompression
from .decoder import MaskFeatureFusion, PyramidProjection, QueryMaskDecoder
from .maq import MotionAnchorQuery
from .tnr import TemporalNeighborhoodReasoning


class DVPS(nn.Module):
    """Decoupled video polyp segmentation network.

    The defaults follow the paper and, for details the paper leaves open, the
    configuration of the code base it builds on: PVTv2 backbone, ``c' = 64``,
    10 decoder queries, 3 decoder layers, 8 heads, 2048-wide feed-forward
    networks, 6 motion anchor trackers and 256-wide tracker blocks.
    """

    def __init__(
        self,
        backbone: Optional[HierarchicalBackbone] = None,
        embed_dim: int = 64,
        norm_groups: int = 32,
        tnr_heads: int = 1,
        tnr_kernel_size: int = 5,
        tnr_dilation: int = 2,
        num_queries: int = 10,
        decoder_layers: int = 3,
        decoder_heads: int = 8,
        decoder_ffn_dim: int = 2048,
        kv_dim: int = 32,
        tracker_dim: int = 256,
        num_trackers: int = 6,
        tracker_heads: int = 8,
        tracker_ffn_dim: int = 2048,
        num_classes: int = 1,
        dropout: float = 0.0,
    ) -> None:
        """
        Args:
            backbone: Module implementing the pyramid contract of
                :class:`dvps.backbone.HierarchicalBackbone`.  When omitted, a
                PVTv2 backbone (B2 configuration, randomly initialized) is
                used.  ``TODO(paper-unspecified)``: the paper does not name
                the backbone and no pre-trained weights are released.
            embed_dim: Common width ``c'`` of Sec. III-A (64 in the reference).
            norm_groups: Group-normalization groups of the projections and the
                mask-feature fusion (32 in the reference, ``gn_32``).
            tnr_heads: Attention heads of the TNR module; Eq. (1) and Fig. 3(c)
                describe one attention map, so the default is one.  The
                reference implementation uses eight heads.
            tnr_kernel_size: Neighbourhood size ``k`` of Eq. 1 (5 in the paper).
            tnr_dilation: Neighbourhood dilation ``d`` of Eq. 1 (2 in the paper).
            num_queries: Number of decoder and motion anchor queries (10 in the
                reference).
            decoder_layers: Number of query decoder layers (3 in the reference).
            decoder_heads: Attention heads of the decoder (8).
            decoder_ffn_dim: Feed-forward width of the decoder (2048).
            kv_dim: Width of the key/value tokens produced by the compression
                layer; it is smaller than ``c'`` as required by "reduced in
                dimension" (Sec. III-A).
            tracker_dim: Width of the motion anchor query/tracker blocks (256
                in the reference; the paper reports 46.27M parameters, which
                matches a 256-wide six-layer dual tracker).
            num_trackers: Number ``N`` of tracker blocks per MAQ branch (6 in
                the paper).
            tracker_heads: Attention heads of the MAQ trackers (8).
            tracker_ffn_dim: Feed-forward width of the MAQ trackers (2048).
            num_classes: Number of foreground classes (1 for polyp
                segmentation).
            dropout: Dropout probability of the decoder and tracker blocks.
        """
        super().__init__()

        if backbone is None:
            backbone = PVTv2Backbone()
        backbone_channels = self._backbone_channels(backbone)
        num_scales = len(backbone_channels)
        if num_scales < 2:
            raise ValueError(
                "DVPS needs at least two pyramid levels (one mask level and one "
                f"encoded level); the backbone provides {num_scales}."
            )
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be positive, got {embed_dim}.")
        if kv_dim <= 0 or kv_dim >= embed_dim:
            raise ValueError(
                f"kv_dim must be in (0, embed_dim) so that the compression "
                f"layer reduces the dimension; got kv_dim={kv_dim} and "
                f"embed_dim={embed_dim}."
            )
        if tracker_dim <= 0:
            raise ValueError(f"tracker_dim must be positive, got {tracker_dim}.")

        self.backbone = backbone
        self.backbone_channels = tuple(backbone_channels)
        self.embed_dim = int(embed_dim)
        self.kv_dim = int(kv_dim)
        self.tracker_dim = int(tracker_dim)
        self.num_queries = int(num_queries)
        self.num_scales = int(num_scales)
        self.mask_stride = int(backbone.strides[0])

        encoded_channels = backbone_channels[1:]
        self.projection = PyramidProjection(
            encoded_channels, self.embed_dim, norm_groups=norm_groups
        )
        self.tnr = TemporalNeighborhoodReasoning(
            self.embed_dim,
            num_heads=tnr_heads,
            kernel_size=tnr_kernel_size,
            dilation=tnr_dilation,
            dropout=dropout,
        )
        self.mask_fusion = MaskFeatureFusion(
            backbone_channels[0], self.embed_dim, norm_groups=norm_groups
        )
        self.compression = nn.ModuleList(
            KeyValueCompression(self.embed_dim, self.kv_dim)
            for _ in encoded_channels
        )
        self.decoder = QueryMaskDecoder(
            embed_dim=self.embed_dim,
            num_queries=self.num_queries,
            num_layers=decoder_layers,
            num_heads=decoder_heads,
            ffn_dim=decoder_ffn_dim,
            mask_stride=self.mask_stride,
            dropout=dropout,
        )
        self.maq = MotionAnchorQuery(
            feature_dim=self.embed_dim,
            dim=self.tracker_dim,
            kv_dim=self.kv_dim,
            mask_dim=self.embed_dim,
            num_queries=self.num_queries,
            num_trackers=num_trackers,
            num_heads=tracker_heads,
            ffn_dim=tracker_ffn_dim,
            num_classes=num_classes,
            mask_stride=self.mask_stride,
            dropout=dropout,
        )

    @staticmethod
    def _backbone_channels(backbone: nn.Module) -> List[int]:
        """Read and validate the channel widths of the backbone pyramid."""
        if not isinstance(backbone, nn.Module):
            raise TypeError(
                "backbone must be a torch.nn.Module exposing out_channels and "
                f"strides, got {type(backbone).__name__}."
            )
        out_channels = getattr(backbone, "out_channels", None)
        strides = getattr(backbone, "strides", None)
        if out_channels is None or strides is None:
            raise TypeError(
                "backbone must expose out_channels and strides describing its "
                "feature pyramid (see dvps.backbone.HierarchicalBackbone)."
            )
        channels = [int(channel) for channel in out_channels]
        step = [int(stride) for stride in strides]
        if not channels:
            raise ValueError("backbone.out_channels must not be empty.")
        if len(channels) != len(step):
            raise ValueError(
                "backbone.out_channels and backbone.strides must have the same "
                f"length, got {len(channels)} and {len(step)}."
            )
        if any(channel <= 0 for channel in channels):
            raise ValueError(f"backbone.out_channels must be positive: {channels}.")
        if any(stride <= 0 for stride in step):
            raise ValueError(f"backbone.strides must be positive: {step}.")
        if any(coarser <= finer for finer, coarser in zip(step, step[1:])):
            raise ValueError(
                "backbone.strides must increase from the finest to the coarsest "
                f"level, got {step}."
            )
        return channels

    @staticmethod
    def _validate_pyramid(
        pyramid: Sequence[Tensor],
        num_scales: int,
        batch_size: int,
        out_channels: Sequence[int],
    ) -> None:
        """Check that the backbone returned the promised pyramid."""
        if isinstance(pyramid, Tensor) or not isinstance(pyramid, (list, tuple)):
            raise TypeError(
                "backbone must return a sequence of feature maps, got "
                f"{type(pyramid).__name__}."
            )
        if len(pyramid) != num_scales:
            raise ValueError(
                f"backbone returned {len(pyramid)} levels, expected {num_scales}."
            )
        for level, (feature, channels) in enumerate(zip(pyramid, out_channels)):
            if feature.dim() != 4:
                raise ValueError(
                    f"backbone level {level} must be a (N, C, H, W) tensor, got "
                    f"{feature.dim()} dimensions."
                )
            if feature.shape[0] != batch_size:
                raise ValueError(
                    f"backbone level {level} has batch size {feature.shape[0]}, "
                    f"expected {batch_size}."
                )
            if feature.shape[1] != channels:
                raise ValueError(
                    f"backbone level {level} has {feature.shape[1]} channels, "
                    f"expected {channels}."
                )

    @staticmethod
    def _resize_masks(masks: Tensor, height: int, width: int) -> Tensor:
        """Resample ``(B, T, A, h, w)`` logits to ``(B, T, A, H, W)``."""
        if masks.shape[-2:] == (height, width):
            return masks
        batch, frames, anchors, _, _ = masks.shape
        resized = F.interpolate(
            masks.reshape(batch * frames * anchors, 1, *masks.shape[-2:]),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        return resized.reshape(batch, frames, anchors, height, width)

    def forward(self, clips: Tensor) -> dict:
        """Run one forward pass over a clip.

        Args:
            clips: Video clip of shape ``(B, T, C_in, H, W)``.

        Returns:
            A dictionary with:

            * ``mask_logits``: final per-frame predictions at the input
              resolution, shape ``(B, T, 1, H, W)``;
            * ``query_mask_logits``: rectified per-query logits of the motion
              anchor queries, shape ``(B, T, Q, H, W)``;
            * ``query_class_logits``: rectified per-query class logits,
              shape ``(B, T, Q, num_classes+1)``;
            * ``initial_query_mask_logits``: the decoder masks ``M^T`` used by
              MAQ, shape ``(B, T, Q, H, W)``.
        """
        if clips.dim() != 5:
            raise ValueError(
                "DVPS expects a clip of shape (B, T, C, H, W), got a tensor with "
                f"{clips.dim()} dimensions."
            )
        batch, frames, _, height, width = clips.shape
        if frames < 1:
            raise ValueError(f"A clip needs at least one frame, got {frames}.")

        images = clips.reshape(batch * frames, *clips.shape[2:])
        pyramid = self.backbone(images)
        self._validate_pyramid(
            pyramid, self.num_scales, batch * frames, self.backbone_channels
        )
        encoded = self.projection(pyramid[1:])
        encoded_frames = [
            level.reshape(batch, frames, *level.shape[1:]) for level in encoded
        ]
        refined = [self.tnr(level) for level in encoded_frames]

        # Mask-scale features ``res2`` from the finest backbone level and the
        # finest encoded level (the FPN step of the reference encoder).
        finest_backbone = pyramid[0].reshape(batch, frames, *pyramid[0].shape[1:])
        mask_features = self.mask_fusion(
            finest_backbone.reshape(batch * frames, *finest_backbone.shape[2:]),
            refined[0].reshape(batch * frames, *refined[0].shape[2:]),
        )
        mask_features = mask_features.reshape(
            batch, frames, *mask_features.shape[1:]
        )

        # Query decoder over the encoded (TNR-refined) levels, coarse-to-fine.
        memory_scales = [
            level.permute(0, 2, 1, 3, 4) for level in reversed(refined)
        ]
        decoder_output = self.decoder(
            memory_scales, mask_features.permute(0, 2, 1, 3, 4)
        )
        initial_masks = self._resize_masks(
            decoder_output["pred_masks"], height, width
        )

        # Compression layer (Sec. III-A) and the per-frame key/value memory.
        memory = torch.cat(
            [
                compression(level).permute(0, 1, 3, 4, 2).reshape(
                    batch, frames, -1, self.kv_dim
                )
                for compression, level in zip(self.compression, refined)
            ],
            dim=2,
        )

        predictions = self.maq(
            refined_features=refined[0],
            masks=initial_masks.sigmoid(),
            mask_features=mask_features,
            memory=memory,
        )

        return {
            "mask_logits": self._resize_masks(
                predictions["mask_logits"], height, width
            ),
            "query_mask_logits": self._resize_masks(
                predictions["query_mask_logits"], height, width
            ),
            "query_class_logits": predictions["query_class_logits"],
            "initial_query_mask_logits": initial_masks,
        }

    def extra_repr(self) -> str:
        return (
            f"embed_dim={self.embed_dim}, kv_dim={self.kv_dim}, "
            f"tracker_dim={self.tracker_dim}, num_scales={self.num_scales}, "
            f"num_queries={self.num_queries}, "
            f"num_trackers={len(self.maq.forward_trackers)}, "
            f"decoder_layers={len(self.decoder.layers)}"
        )
