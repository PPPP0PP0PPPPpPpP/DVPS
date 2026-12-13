"""Motion Anchor Query (MAQ) module.

Paper references
----------------
Sec. III-C and Fig. 4.  The module builds two families of
motion anchor queries and runs two trackers over the compressed key/value
features:

*Forward queries* -- every polyp region of the current frame is a candidate
for a newly appearing target.  The query features are learnable embeddings of
dimension ``Q``; the query position embeddings come from the candidate
features obtained by mask pooling,

    F^T_mask = MLP(MP(R^T, M^T))                                                (Eq. 3)

where ``R^T`` are the TNR-refined features of frame ``T``, ``M^T`` the mask
predicted by the backbone network and ``MP`` the mask-pooling operator.

*Retract queries* -- the currently tracked regions are candidates for
retraction.  Their position embeddings use the momentum-weighted candidate
features of CTVIS,

    F^T_mask = (1 - alpha) F^{T-1}_mask + alpha F^T_mask                        (Eq. 4)
    alpha = max(0, 1 / (T - 1) * sum_{t=1}^{T-1} cosine(F^t_mask, F^T_mask))    (Eq. 5)

*Dual tracker* -- the forward tracker consumes ``MAQ_Forward`` and the
retract tracker consumes ``MAQ_Retract``; both are stacks of ``N`` blocks
built from cross attention, self attention and a feed-forward network
(Fig. 4).  The paper states that the softmax of the retract tracker operates
on the query-number dimension ``N`` so that several motion anchor queries do
not segment the same target; this is implemented by normalizing the cross
attention over the query axis for the retract branch and over the memory axis
for the forward branch.

Fig. 2 places the "Rectify" step between the MAQ trackers and the final
decoder.  This implementation rectifies the two branches' query features with
an element-wise maximum and then applies the shared mask/class head, which
plays the role of that decoder; the best-scoring query provides the final
prediction.

The tracker blocks follow the reference code base (DVIS-DAQ / the LGRNet-DVPS
adapter): six blocks per branch, eight heads, a 2048-wide feed-forward network
and 256-wide blocks (the width that reproduces the 46.27M parameters reported
in the paper on top of LGRNet's 27.65M).

``TODO(paper-unspecified)``: the paper gives no equation for the "Rectify"
step (Fig. 2/4 lists tracked, newly appeared, error and background regions);
the element-wise maximum is the conservative union.  The mask used as the
"currently tracked region" is the previous frame's decoder mask.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class MultiHeadAttention(nn.Module):
    """Multi-head attention used by the motion anchor trackers.

    ``memory_dim`` allows the key/value tokens to have a different width from
    the queries (the compression layer produces narrower tokens than the
    tracker blocks).

    Two normalization modes are supported:

    ``normalize_over_queries=False``
        Ordinary attention: the softmax runs over the memory tokens, so every
        query retrieves a weighted sum of the image features.
    ``normalize_over_queries=True``
        The softmax runs over the queries instead (the "query number ``N``
        dimension" of Sec. III-C): every memory token distributes its mass over
        the motion anchor queries and each query aggregates the memory with
        weights that are afterwards renormalized over the memory axis.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        dropout: float = 0.0,
        normalize_over_queries: bool = False,
        memory_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}.")
        if num_heads <= 0 or dim % num_heads != 0:
            raise ValueError(
                f"num_heads must divide dim; got num_heads={num_heads}, dim={dim}."
            )
        if not 0.0 <= dropout <= 1.0:
            raise ValueError(f"dropout must be in [0, 1], got {dropout}.")

        self.dim = int(dim)
        self.memory_dim = int(dim if memory_dim is None else memory_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.scale = float(self.head_dim) ** -0.5
        self.normalize_over_queries = bool(normalize_over_queries)

        self.query = nn.Linear(self.dim, self.dim)
        self.key = nn.Linear(self.memory_dim, self.dim)
        self.value = nn.Linear(self.memory_dim, self.dim)
        self.output = nn.Linear(self.dim, self.dim)
        self.attention_dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: Tensor,
        key: Optional[Tensor] = None,
        value: Optional[Tensor] = None,
    ) -> Tensor:
        """Attend from ``(B, Nq, C)`` queries to ``(B, Nm, Cm)`` memory."""
        if query.dim() != 3:
            raise ValueError(
                "MultiHeadAttention expects tokens of shape (B, N, C), got a "
                f"tensor with {query.dim()} dimensions."
            )
        key = query if key is None else key
        value = key if value is None else value
        if key.shape != value.shape:
            raise ValueError(
                f"key and value shapes differ: {tuple(key.shape)} vs "
                f"{tuple(value.shape)}."
            )
        batch, num_queries, channels = query.shape
        num_memory = key.shape[1]
        if channels != self.dim or key.shape[2] != self.memory_dim:
            raise ValueError(
                f"Expected query channels {self.dim} and memory channels "
                f"{self.memory_dim}, got {channels} and {key.shape[2]}."
            )

        q = self.query(query).reshape(
            batch, num_queries, self.num_heads, self.head_dim
        ).transpose(1, 2)
        k = self.key(key).reshape(
            batch, num_memory, self.num_heads, self.head_dim
        ).transpose(1, 2)
        v = self.value(value).reshape(
            batch, num_memory, self.num_heads, self.head_dim
        ).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        if self.normalize_over_queries:
            weights = logits.transpose(-1, -2).softmax(dim=-1)
            weights = weights / weights.sum(dim=-2, keepdim=True).clamp_min(1e-6)
            weights = self.attention_dropout(weights)
            aggregated = torch.einsum("bhmq,bhmd->bhqd", weights, v)
        else:
            weights = logits.softmax(dim=-1)
            weights = self.attention_dropout(weights)
            aggregated = torch.matmul(weights, v)

        aggregated = aggregated.transpose(1, 2).reshape(
            batch, num_queries, self.dim
        )
        return self.output(aggregated)


class FeedForward(nn.Module):
    """Two-layer feed-forward network used inside the trackers."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, tokens: Tensor) -> Tensor:
        return self.layers(tokens)


class MotionAnchorTracker(nn.Module):
    """One tracker block of the MAQ dual tracker (Fig. 4)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        memory_dim: int,
        dropout: float = 0.0,
        normalize_over_queries: bool = False,
    ) -> None:
        super().__init__()
        self.cross_attention = MultiHeadAttention(
            dim,
            num_heads,
            dropout=dropout,
            normalize_over_queries=normalize_over_queries,
            memory_dim=memory_dim,
        )
        self.cross_norm = nn.LayerNorm(dim)
        self.self_attention = MultiHeadAttention(dim, num_heads, dropout=dropout)
        self.self_norm = nn.LayerNorm(dim)
        self.feed_forward = FeedForward(dim, ffn_dim, dropout=dropout)
        self.feed_forward_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries: Tensor, memory: Tensor) -> Tensor:
        """Refine ``(B, Nq, C)`` query tokens against ``(B, Nm, Cm)`` memory."""
        queries = self.cross_norm(
            queries + self.dropout(self.cross_attention(queries, memory, memory))
        )
        queries = self.self_norm(
            queries + self.dropout(self.self_attention(queries))
        )
        queries = self.feed_forward_norm(
            queries + self.dropout(self.feed_forward(queries))
        )
        return queries


class AnchorRectifier(nn.Module):
    """Union of the forward and retract responses (the "Rectify" step).

    Fig. 2 places "Rectify" between the MAQ trackers and the final decoder; its
    legend distinguishes tracked, newly appeared, error and background regions.
The paper gives no equation for the fusion, so the conservative
    union is used: the element-wise maximum of the two branches.  It is applied
    to the tracked queries, before the shared mask/class head that plays the
    role of the final decoder.

    ``TODO(paper-unspecified)``: this fusion rule is an interpretation of the
    figure, not an equation of the paper.
    """

    def forward(self, forward: Tensor, retract: Tensor) -> Tensor:
        """Fuse two branch tensors element-wise."""
        if forward.shape != retract.shape:
            raise ValueError(
                "forward and retract tensors must have the same shape; got "
                f"{tuple(forward.shape)} and {tuple(retract.shape)}."
            )
        return torch.maximum(forward, retract)


class MotionAnchorQuery(nn.Module):
    """Dual-tracker motion anchor query module (Sec. III-C, Fig. 4)."""

    def __init__(
        self,
        feature_dim: int,
        dim: int,
        kv_dim: int,
        mask_dim: int,
        num_queries: int = 10,
        num_trackers: int = 6,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        num_classes: int = 1,
        mask_stride: int = 4,
        dropout: float = 0.0,
    ) -> None:
        """
        Args:
            feature_dim: Width ``c'`` of the TNR-refined features ``R^T`` that
                are mask-pooled into the query position embeddings.
            dim: Query/tracker width.  ``TODO(paper-unspecified)``: the paper
                does not state it; 256 is used because it reproduces the
                reported 46.27M parameters on top of LGRNet's 27.65M.
            kv_dim: Width of the compressed key/value tokens.
            mask_dim: Width of the mask features used to decode masks.
            num_queries: Number of motion anchor queries, one per decoder mask
                (10 in the reference configuration).
            num_trackers: Number ``N`` of tracker blocks per branch (6 in the
                paper).
            num_heads: Number of attention heads (8 in the reference).
            ffn_dim: Width of the tracker feed-forward networks (2048).
            num_classes: Number of foreground classes (1 for polyps).
            mask_stride: Spatial stride of the mask features (4).
            dropout: Dropout probability inside the tracker blocks.
        """
        super().__init__()
        if feature_dim <= 0 or dim <= 0 or kv_dim <= 0 or mask_dim <= 0:
            raise ValueError(
                "feature_dim, dim, kv_dim and mask_dim must all be positive."
            )
        if num_queries < 1 or num_trackers < 1:
            raise ValueError("num_queries and num_trackers must be positive.")

        self.feature_dim = int(feature_dim)
        self.dim = int(dim)
        self.kv_dim = int(kv_dim)
        self.mask_dim = int(mask_dim)
        self.num_queries = int(num_queries)
        self.num_trackers = int(num_trackers)
        self.mask_stride = int(mask_stride)
        self.num_classes = int(num_classes)

        # Learnable query features (Sec. III-C), one embedding per anchor.
        self.forward_query_embedding = nn.Embedding(self.num_queries, self.dim)
        self.retract_query_embedding = nn.Embedding(self.num_queries, self.dim)
        nn.init.trunc_normal_(self.forward_query_embedding.weight, std=0.02)
        nn.init.trunc_normal_(self.retract_query_embedding.weight, std=0.02)

        def position_mlp() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(self.feature_dim, self.dim),
                nn.GELU(),
                nn.Linear(self.dim, self.dim),
                nn.GELU(),
                nn.Linear(self.dim, self.dim),
            )

        self.forward_position = position_mlp()
        self.retract_position = position_mlp()

        self.forward_trackers = nn.ModuleList(
            MotionAnchorTracker(
                self.dim,
                num_heads,
                ffn_dim,
                self.kv_dim,
                dropout=dropout,
                normalize_over_queries=False,
            )
            for _ in range(self.num_trackers)
        )
        self.retract_trackers = nn.ModuleList(
            MotionAnchorTracker(
                self.dim,
                num_heads,
                ffn_dim,
                self.kv_dim,
                dropout=dropout,
                normalize_over_queries=True,
            )
            for _ in range(self.num_trackers)
        )
        self.class_head = nn.Linear(self.dim, self.num_classes + 1)
        self.mask_head = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.dim, self.dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.dim, self.mask_dim),
        )
        self.query_norm = nn.LayerNorm(self.dim)
        self.rectifier = AnchorRectifier()

    @staticmethod
    def _mask_pool(features: Tensor, masks: Tensor) -> Tensor:
        """Mask-pooling operator ``MP`` of Eq. 3 for one frame.

        Args:
            features: Features of one frame, shape ``(B, C, h, w)``.
            masks: Foreground probabilities of shape ``(B, Q, H, W)``.

        Returns:
            Pooled descriptors of shape ``(B, Q, C)``.
        """
        if features.dim() != 4 or masks.dim() != 4:
            raise ValueError(
                "Mask pooling expects (B, C, h, w) features and (B, Q, H, W) masks."
            )
        if masks.shape[0] != features.shape[0]:
            raise ValueError("features and masks must share the batch size.")
        weights = F.interpolate(
            masks,
            size=features.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).clamp(min=0.0, max=1.0)
        pooled = torch.einsum("bqhw,bchw->bqc", weights, features)
        denominator = weights.sum(dim=(-2, -1)).clamp_min(1e-6)
        return pooled / denominator.unsqueeze(-1)

    @staticmethod
    def _momentum_weight(current: Tensor, history: Sequence[Tensor]) -> Tensor:
        """Momentum weight ``alpha`` of Eq. 5, per query."""
        past = torch.stack(list(history), dim=1)                 # (B, t, Q, C)
        similarity = F.cosine_similarity(past, current.unsqueeze(1), dim=-1)
        return similarity.mean(dim=1).clamp_min(0.0).unsqueeze(-1)  # (B, Q, 1)

    def _run_trackers(
        self,
        trackers: Sequence[MotionAnchorTracker],
        queries: Tensor,
        memory: Tensor,
    ) -> Tensor:
        for tracker in trackers:
            queries = tracker(queries, memory)
        return queries

    def _decode(self, queries: Tensor, mask_features: Tensor) -> dict:
        """Apply the shared mask/class head (the decoder of Fig. 2).

        Args:
            queries: ``(B, Q, C)`` rectified queries.
            mask_features: ``(B, Cm, h, w)`` mask-scale features.

        Returns:
            ``class_logits`` of shape ``(B, Q, num_classes+1)`` and
            ``mask_logits`` of shape ``(B, Q, H, W)``.
        """
        normalized = self.query_norm(queries)
        class_logits = self.class_head(normalized)
        mask_embeddings = self.mask_head(normalized)
        mask_logits = torch.einsum(
            "bqc,bchw->bqhw", mask_embeddings, mask_features
        )
        mask_logits = F.interpolate(
            mask_logits,
            scale_factor=self.mask_stride,
            mode="bilinear",
            align_corners=False,
        )
        return {"class_logits": class_logits, "mask_logits": mask_logits}

    def forward(
        self,
        refined_features: Tensor,
        masks: Tensor,
        mask_features: Tensor,
        memory: Tensor,
    ) -> dict:
        """Track a clip frame by frame and rectify the two branch responses.

        Frames are processed in chronological order, as described in Sec. III-C:
        frame ``t`` builds its forward queries from the mask ``M^t`` of the same
        frame and its retract queries from the momentum state that accumulates
        the tracked regions of the preceding frames.

        Args:
            refined_features: TNR-refined features ``R^T`` of the finest
                encoded level, shape ``(B, T, feature_dim, h, w)``.
            masks: Decoder masks ``M^T`` of shape ``(B, T, Q, H, W)``
                (foreground probabilities).
            mask_features: Mask-scale features of shape ``(B, T, mask_dim, h, w)``.
            memory: Compressed key/value tokens of every clip frame, shape
                ``(B, T, Nm, kv_dim)``; frame ``t`` attends to ``memory[:, t]``.

        Returns:
            A dictionary with the rectified per-query mask logits
            (``(B, T, Q, H, W)``), the per-query class logits
            (``(B, T, Q, num_classes+1)``) and the final predictions obtained
            from the best query (``(B, T, 1, H, W)``).
        """
        if refined_features.dim() != 5 or masks.dim() != 5:
            raise ValueError("MAQ expects 5-D refined features and masks.")
        if mask_features.dim() != 5:
            raise ValueError("MAQ expects 5-D mask features.")
        if memory.dim() != 4:
            raise ValueError("MAQ expects memory of shape (B, T, Nm, kv_dim).")
        if refined_features.shape[2] != self.feature_dim:
            raise ValueError(
                f"refined_features has {refined_features.shape[2]} channels, "
                f"expected {self.feature_dim}."
            )
        if masks.shape[2] != self.num_queries:
            raise ValueError(
                f"masks has {masks.shape[2]} queries, expected {self.num_queries}."
            )
        if mask_features.shape[2] != self.mask_dim:
            raise ValueError(
                f"mask_features has {mask_features.shape[2]} channels, "
                f"expected {self.mask_dim}."
            )
        if memory.shape[-1] != self.kv_dim:
            raise ValueError(
                f"memory has {memory.shape[-1]} channels, expected {self.kv_dim}."
            )
        if (
            refined_features.shape[:2] != masks.shape[:2]
            or refined_features.shape[:2] != mask_features.shape[:2]
            or refined_features.shape[:2] != memory.shape[:2]
        ):
            raise ValueError(
                "refined_features, masks, mask_features and memory must share "
                "(B, T); got "
                f"{tuple(refined_features.shape[:2])}, {tuple(masks.shape[:2])}, "
                f"{tuple(mask_features.shape[:2])}, {tuple(memory.shape[:2])}."
            )

        frames = refined_features.shape[1]
        frame_masks: List[Tensor] = []
        frame_classes: List[Tensor] = []

        running: Optional[Tensor] = None
        history: List[Tensor] = []
        tracked_mask: Optional[Tensor] = None

        for frame in range(frames):
            refined = refined_features[:, frame]
            current_mask = masks[:, frame]
            memory_frame = memory[:, frame]
            mask_feature_frame = mask_features[:, frame]

            forward_candidate = self._mask_pool(refined, current_mask)
            if frame == 0:
                # No region is tracked yet: initialise the retract state with
                # the candidate of the first frame.
                retract_candidate = forward_candidate
                running = retract_candidate
                history = [retract_candidate]
            else:
                # "Currently tracked regions": the previous frame's masks.
                retract_candidate = self._mask_pool(refined, tracked_mask)
                alpha = self._momentum_weight(retract_candidate, history)
                running = (1.0 - alpha) * running + alpha * retract_candidate
                history.append(retract_candidate)
            tracked_mask = current_mask

            forward_queries = self.forward_query_embedding.weight.unsqueeze(0)
            forward_queries = forward_queries + self.forward_position(
                forward_candidate
            )
            retract_queries = self.retract_query_embedding.weight.unsqueeze(0)
            retract_queries = retract_queries + self.retract_position(running)

            forward_queries = self._run_trackers(
                self.forward_trackers, forward_queries, memory_frame
            )
            retract_queries = self._run_trackers(
                self.retract_trackers, retract_queries, memory_frame
            )

            # "Rectify" the two branches, then apply the shared decoder head.
            queries = self.rectifier(forward_queries, retract_queries)
            prediction = self._decode(queries, mask_feature_frame)
            frame_masks.append(prediction["mask_logits"])
            frame_classes.append(prediction["class_logits"])

        query_masks = torch.stack(frame_masks, dim=1)
        query_classes = torch.stack(frame_classes, dim=1)

        foreground = query_classes.softmax(dim=-1)[..., 1]      # (B, T, Q)
        best = foreground.argmax(dim=2)                          # (B, T)
        batch, num_frames, _, height, width = query_masks.shape
        gather_index = best.reshape(batch, num_frames, 1, 1, 1).expand(
            batch, num_frames, 1, height, width
        )
        final_masks = torch.gather(query_masks, 2, gather_index)

        return {
            "mask_logits": final_masks,
            "query_mask_logits": query_masks,
            "query_class_logits": query_classes,
        }
