"""DVPS: Decoupled Video Polyp Segmentation.

Public entry points
-------------------
``DVPS``
    The full model of Fig. 2 (backbone, TNR, query decoder, compression, MAQ).
``HierarchicalBackbone``
    Contract the injected feature-pyramid backbone must satisfy.
``PVTv2Backbone``
    PVTv2 feature pyramid (B2 configuration) used when no backbone is given;
    randomly initialized, no pre-trained weights.
``PyramidProjection``
    Bias-free 1x1 convolution plus group normalization to the common width
    ``c'`` (Sec. III-A).
``MaskFeatureFusion``
    FPN step that builds the mask-scale features ``res2``.
``QueryMaskDecoder``
    Mask2Former-video style query decoder with 10 queries and 3 layers.
``TemporalNeighborhoodReasoning``
    The TNR module (Sec. III-B, Fig. 3).
``KeyValueCompression``
    The compression layer between TNR and MAQ (Sec. III-A).
``MotionAnchorQuery``
    The MAQ module: forward/retract queries, the dual tracker and the
    rectified response (Sec. III-C, Fig. 4).
``MotionAnchorTracker``
    One tracker block of the MAQ dual tracker.
``AnchorRectifier``
    The Rectify step that fuses the forward and retract responses.
"""

from .backbone import HierarchicalBackbone, PVTv2Backbone
from .compression import KeyValueCompression
from .decoder import (
    MaskFeatureFusion,
    QueryMaskDecoder,
    PyramidProjection,
)
from .maq import AnchorRectifier, MotionAnchorQuery, MotionAnchorTracker
from .model import DVPS
from .tnr import TemporalNeighborhoodReasoning, neighbour_frame_indices

__all__ = [
    "AnchorRectifier",
    "DVPS",
    "HierarchicalBackbone",
    "KeyValueCompression",
    "MaskFeatureFusion",
    "MotionAnchorQuery",
    "MotionAnchorTracker",
    "PVTv2Backbone",
    "PyramidProjection",
    "QueryMaskDecoder",
    "TemporalNeighborhoodReasoning",
    "neighbour_frame_indices",
]
