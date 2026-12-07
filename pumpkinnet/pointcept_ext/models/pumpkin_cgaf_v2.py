"""
CGAF V2 feature module.

Frozen integration position:
    final decoded PT-v3m2 point feature
        -> CGAF V2
        -> segmentation head / DDSemi projector

The module does not replace or wrap the PT-v3m2 backbone.
"""

from __future__ import annotations

from typing import Dict, Optional

import pointops
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


class CausalFeatureDecompositionV2(nn.Module):
    def __init__(
        self,
        feature_channels: int,
        hidden_channels: int = 64,
    ) -> None:
        super().__init__()

        self.feature_channels = int(feature_channels)
        self.hidden_channels = int(hidden_channels)

        if self.feature_channels <= 0:
            raise ValueError(
                "feature_channels必须大于0"
            )

        if self.hidden_channels <= 0:
            raise ValueError(
                "hidden_channels必须大于0"
            )

        self.stable_projection = nn.Sequential(
            nn.LayerNorm(self.feature_channels),
            nn.Linear(
                self.feature_channels,
                self.hidden_channels,
            ),
            nn.GELU(),
            nn.Linear(
                self.hidden_channels,
                self.feature_channels,
            ),
        )

        self.nuisance_projection = nn.Sequential(
            nn.LayerNorm(self.feature_channels),
            nn.Linear(
                self.feature_channels,
                self.hidden_channels,
            ),
            nn.GELU(),
            nn.Linear(
                self.hidden_channels,
                self.feature_channels,
            ),
        )

    def forward(
        self,
        feature: torch.Tensor,
    ):
        stable_feature = (
            self.stable_projection(feature)
        )

        nuisance_feature = (
            self.nuisance_projection(feature)
        )

        return (
            stable_feature,
            nuisance_feature,
        )


class PointChannelAttentionFusionV2(nn.Module):
    """
    Point-wise channel attention.

    The operation has no cross-point dependency, so point
    chunking preserves its exact mathematical definition.
    Activation checkpointing recomputes each gate chunk
    during backward to reduce saved activation memory.
    """

    def __init__(
        self,
        feature_channels: int,
        reduction: int = 4,
        chunk_size: int = 4096,
        use_checkpoint: bool = True,
    ) -> None:
        super().__init__()

        self.feature_channels = int(
            feature_channels
        )

        self.reduction = int(
            reduction
        )

        self.chunk_size = int(
            chunk_size
        )

        self.use_checkpoint = bool(
            use_checkpoint
        )

        if self.feature_channels <= 0:
            raise ValueError(
                "feature_channels必须大于0"
            )

        if self.reduction <= 0:
            raise ValueError(
                "attention reduction必须大于0"
            )

        if self.chunk_size <= 0:
            raise ValueError(
                "attention chunk_size必须大于0"
            )

        hidden_channels = max(
            self.feature_channels
            // self.reduction,
            1,
        )

        self.gate = nn.Sequential(
            nn.LayerNorm(
                self.feature_channels * 2
            ),
            nn.Linear(
                self.feature_channels * 2,
                hidden_channels,
            ),
            nn.GELU(),
            nn.Linear(
                hidden_channels,
                self.feature_channels,
            ),
            nn.Sigmoid(),
        )

    def _fuse_chunk(
        self,
        original_feature: torch.Tensor,
        stable_feature: torch.Tensor,
    ) -> torch.Tensor:
        attention = self.gate(
            torch.cat(
                [
                    original_feature,
                    stable_feature,
                ],
                dim=1,
            )
        )

        # Frozen definition:
        # Fca = A * Fc + (1 - A) * F
        return (
            attention * stable_feature
            + (
                1.0 - attention
            ) * original_feature
        )

    def forward(
        self,
        original_feature: torch.Tensor,
        stable_feature: torch.Tensor,
    ) -> torch.Tensor:
        if original_feature.ndim != 2:
            raise ValueError(
                "original_feature必须为[N,C]"
            )

        if stable_feature.ndim != 2:
            raise ValueError(
                "stable_feature必须为[N,C]"
            )

        if (
            original_feature.shape
            != stable_feature.shape
        ):
            raise ValueError(
                "注意力输入形状不一致："
                f"{original_feature.shape} != "
                f"{stable_feature.shape}"
            )

        if (
            original_feature.shape[1]
            != self.feature_channels
        ):
            raise ValueError(
                "注意力特征维度错误："
                f"{original_feature.shape[1]}"
                f" != {self.feature_channels}"
            )

        output_parts = []

        for start in range(
            0,
            len(original_feature),
            self.chunk_size,
        ):
            end = min(
                start + self.chunk_size,
                len(original_feature),
            )

            original_chunk = (
                original_feature[
                    start:end
                ]
            )

            stable_chunk = (
                stable_feature[
                    start:end
                ]
            )

            if (
                self.use_checkpoint
                and self.training
                and torch.is_grad_enabled()
            ):
                fused_chunk = checkpoint(
                    self._fuse_chunk,
                    original_chunk,
                    stable_chunk,
                    use_reentrant=False,
                )
            else:
                fused_chunk = (
                    self._fuse_chunk(
                        original_chunk,
                        stable_chunk,
                    )
                )

            output_parts.append(
                fused_chunk
            )

        fused_feature = torch.cat(
            output_parts,
            dim=0,
        )

        if not torch.isfinite(
            fused_feature
        ).all():
            raise RuntimeError(
                "attention输出包含NaN或Inf"
            )

        return fused_feature


class GrowthRelationAggregationV2(nn.Module):
    def __init__(
        self,
        feature_channels: int,
        num_neighbors: int = 16,
        hidden_channels: int = 64,
        chunk_size: int = 1024,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()

        self.feature_channels = int(
            feature_channels
        )

        self.num_neighbors = int(
            num_neighbors
        )

        self.hidden_channels = int(
            hidden_channels
        )

        self.chunk_size = int(
            chunk_size
        )

        self.use_checkpoint = bool(
            use_checkpoint
        )

        if self.num_neighbors <= 0:
            raise ValueError(
                "growth_knn必须大于0"
            )

        if self.hidden_channels <= 0:
            raise ValueError(
                "growth_hidden_channels必须大于0"
            )

        if self.chunk_size <= 0:
            raise ValueError(
                "growth_chunk_size必须大于0"
            )

        # Relation input:
        # relative xyz (3)
        # + neighbour feature difference (C)
        self.relation_mlp = nn.Sequential(
            nn.Linear(
                self.feature_channels + 3,
                self.hidden_channels,
            ),
            nn.GELU(),
            nn.Linear(
                self.hidden_channels,
                self.feature_channels,
            ),
        )

    @staticmethod
    def _validate_offset(
        offset: torch.Tensor,
        point_count: int,
    ) -> None:
        if offset.ndim != 1:
            raise ValueError(
                "offset必须为一维张量"
            )

        if len(offset) == 0:
            raise ValueError(
                "offset不能为空"
            )

        if int(offset[-1].item()) != int(
            point_count
        ):
            raise ValueError(
                "offset末值与点数不一致："
                f"{int(offset[-1].item())}"
                f" != {point_count}"
            )

    def _query_knn(
        self,
        coord: torch.Tensor,
        offset: torch.Tensor,
    ) -> torch.Tensor:
        """
        Batch-isolated pointops KNN.

        Returns [N, K] without the centre point.
        """

        self._validate_offset(
            offset,
            len(coord),
        )

        coord_fp32 = (
            coord.detach()
            .float()
            .contiguous()
        )

        offset_int = (
            offset.detach()
            .int()
            .contiguous()
        )

        query_k = (
            self.num_neighbors + 1
        )

        with torch.no_grad():
            index_all, _ = (
                pointops.knn_query(
                    query_k,
                    coord_fp32,
                    offset_int,
                )
            )

        index_all = index_all.long()

        point_count = int(
            coord.shape[0]
        )

        self_index = torch.arange(
            point_count,
            device=coord.device,
            dtype=torch.long,
        )

        if torch.all(
            index_all[:, 0]
            == self_index
        ):
            return index_all[
                :,
                1 :
                self.num_neighbors + 1,
            ].contiguous()

        non_self = (
            index_all
            != self_index.unsqueeze(1)
        )

        non_self_count = (
            non_self.sum(dim=1)
        )

        if torch.any(
            non_self_count
            < self.num_neighbors
        ):
            raise RuntimeError(
                "KNN中有效非自身邻居不足"
            )

        candidate_position = (
            torch.arange(
                query_k,
                device=coord.device,
            )
            .view(1, -1)
            .expand(
                point_count,
                -1,
            )
        )

        invalid_position = (
            torch.full_like(
                candidate_position,
                query_k,
            )
        )

        candidate_position = (
            torch.where(
                non_self,
                candidate_position,
                invalid_position,
            )
        )

        selected_position = (
            torch.argsort(
                candidate_position,
                dim=1,
            )[
                :,
                : self.num_neighbors,
            ]
        )

        return torch.gather(
            index_all,
            dim=1,
            index=selected_position,
        ).contiguous()

    def _aggregate_chunk(
        self,
        feature: torch.Tensor,
        coord: torch.Tensor,
        index_chunk: torch.Tensor,
        center_index: torch.Tensor,
    ) -> torch.Tensor:
        center_feature = (
            feature[center_index]
            .unsqueeze(1)
        )

        neighbor_feature = (
            feature[index_chunk]
        )

        feature_difference = (
            neighbor_feature
            - center_feature
        )

        center_coord = (
            coord[center_index]
            .unsqueeze(1)
        )

        neighbor_coord = (
            coord[index_chunk]
        )

        relative_coord = (
            neighbor_coord
            - center_coord
        ).to(
            dtype=feature.dtype
        )

        relation_input = torch.cat(
            [
                relative_coord,
                feature_difference,
            ],
            dim=2,
        )

        relation_feature = (
            self.relation_mlp(
                relation_input
            )
        )

        # Frozen aggregation contract:
        # MLP + max aggregation.
        return relation_feature.max(
            dim=1
        ).values

    def forward(
        self,
        coord: torch.Tensor,
        offset: torch.Tensor,
        feature: torch.Tensor,
    ) -> torch.Tensor:
        if feature.ndim != 2:
            raise ValueError(
                "growth feature必须为[N,C]"
            )

        if coord.ndim != 2:
            raise ValueError(
                "coord必须为[N,3]"
            )

        if coord.shape[1] != 3:
            raise ValueError(
                "coord第二维必须为3"
            )

        if len(coord) != len(feature):
            raise ValueError(
                "coord与feature点数不一致"
            )

        if (
            feature.shape[1]
            != self.feature_channels
        ):
            raise ValueError(
                "growth feature维度错误"
            )

        neighbor_index = (
            self._query_knn(
                coord,
                offset,
            )
        )

        output_parts = []

        for start in range(
            0,
            len(feature),
            self.chunk_size,
        ):

            end = min(
                start + self.chunk_size,
                len(feature),
            )

            index_chunk = (
                neighbor_index[start:end]
            )

            center_index = torch.arange(
                start,
                end,
                device=feature.device,
                dtype=torch.long,
            )

            if (
                self.use_checkpoint
                and self.training
                and torch.is_grad_enabled()
            ):
                aggregated = checkpoint(
                    self._aggregate_chunk,
                    feature,
                    coord,
                    index_chunk,
                    center_index,
                    use_reentrant=False,
                )
            else:
                aggregated = (
                    self._aggregate_chunk(
                        feature,
                        coord,
                        index_chunk,
                        center_index,
                    )
                )

            output_parts.append(
                aggregated
            )

        result = torch.cat(
            output_parts,
            dim=0,
        )

        if not torch.isfinite(
            result
        ).all():
            raise RuntimeError(
                "growth输出包含NaN或Inf"
            )

        return result


class PumpkinCGAFV2(nn.Module):
    """
    Causal-inspired attention-fusion growth module.

    This is a causal-inference-inspired counterfactual
    feature intervention, not strict SCM identification.
    """

    def __init__(
        self,
        feature_channels: int,
        causal_enabled: bool = True,
        attention_enabled: bool = False,
        growth_enabled: bool = False,
        causal_hidden_channels: int = 64,
        intervention_probability: float = 0.5,
        causal_consistency_max_points: int = 16384,
        attention_reduction: int = 4,
        attention_chunk_size: int = 4096,
        attention_use_checkpoint: bool = True,
        causal_residual_scale_init: float = 0.1,
        growth_hidden_channels: int = 64,
        growth_knn: int = 16,
        growth_aggregation: str = "max",
        growth_chunk_size: int = 1024,
        growth_use_checkpoint: bool = True,
        growth_residual_scale_init: float = 0.1,
    ) -> None:
        super().__init__()

        self.feature_channels = int(
            feature_channels
        )

        self.causal_enabled = bool(
            causal_enabled
        )

        self.attention_enabled = bool(
            attention_enabled
        )

        self.growth_enabled = bool(
            growth_enabled
        )

        self.growth_use_checkpoint = bool(
            growth_use_checkpoint
        )

        self.intervention_probability = (
            float(
                intervention_probability
            )
        )

        self.causal_consistency_max_points = int(
            causal_consistency_max_points
        )

        if self.causal_consistency_max_points <= 0:
            raise ValueError(
                "causal_consistency_max_points"
                "必须大于0"
            )

        self.growth_aggregation = str(
            growth_aggregation
        )

        if not (
            0.0
            <= self.intervention_probability
            <= 1.0
        ):
            raise ValueError(
                "intervention_probability"
                "必须位于[0,1]"
            )

        if (
            self.attention_enabled
            and not self.causal_enabled
        ):
            raise ValueError(
                "注意力融合要求开启因果特征"
            )

        if self.growth_aggregation != "max":
            raise ValueError(
                "CGAF V2仅允许growth_aggregation=max"
            )

        if self.causal_enabled:
            self.causal_decomposition = (
                CausalFeatureDecompositionV2(
                    feature_channels=(
                        self.feature_channels
                    ),
                    hidden_channels=(
                        causal_hidden_channels
                    ),
                )
            )

            self.causal_residual_scale = (
                nn.Parameter(
                    torch.tensor(
                        float(
                            causal_residual_scale_init
                        ),
                        dtype=torch.float32,
                    )
                )
            )
        else:
            self.causal_decomposition = None

            self.register_parameter(
                "causal_residual_scale",
                None,
            )

        if self.attention_enabled:
            self.attention_fusion = (
                PointChannelAttentionFusionV2(
                    feature_channels=(
                        self.feature_channels
                    ),
                    reduction=(
                        attention_reduction
                    ),
                    chunk_size=(
                        attention_chunk_size
                    ),
                    use_checkpoint=(
                        attention_use_checkpoint
                    ),
                )
            )
        else:
            self.attention_fusion = None

        if self.growth_enabled:
            self.growth_relation = (
                GrowthRelationAggregationV2(
                    feature_channels=(
                        self.feature_channels
                    ),
                    num_neighbors=(
                        growth_knn
                    ),
                    hidden_channels=(
                        growth_hidden_channels
                    ),
                    chunk_size=(
                        growth_chunk_size
                    ),
                    use_checkpoint=(
                        growth_use_checkpoint
                    ),
                )
            )

            self.growth_residual_scale = (
                nn.Parameter(
                    torch.tensor(
                        float(
                            growth_residual_scale_init
                        ),
                        dtype=torch.float32,
                    )
                )
            )
        else:
            self.growth_relation = None

            self.register_parameter(
                "growth_residual_scale",
                None,
            )

    @staticmethod
    def _validate_inputs(
        feature: torch.Tensor,
        coord: torch.Tensor,
        offset: torch.Tensor,
    ) -> None:
        if feature.ndim != 2:
            raise ValueError(
                "feature必须为[N,C]"
            )

        if coord.ndim != 2:
            raise ValueError(
                "coord必须为[N,3]"
            )

        if coord.shape[1] != 3:
            raise ValueError(
                "coord第二维必须为3"
            )

        if len(feature) != len(coord):
            raise ValueError(
                "feature与coord点数不一致"
            )

        if offset.ndim != 1:
            raise ValueError(
                "offset必须为一维"
            )

        if (
            len(offset) == 0
            or int(offset[-1].item())
            != len(feature)
        ):
            raise ValueError(
                "offset与点数不一致"
            )

    def _select_consistency_indices(
        self,
        offset: torch.Tensor,
    ):
        total_points = int(
            offset[-1].item()
        )

        selected_count = min(
            total_points,
            self.causal_consistency_max_points,
        )

        if selected_count >= total_points:
            selected_index = torch.arange(
                total_points,
                device=offset.device,
                dtype=torch.long,
            )
        else:
            selected_index = torch.randperm(
                total_points,
                device=offset.device,
            )[:selected_count]

            selected_index = torch.sort(
                selected_index
            ).values

        batch_index = torch.bucketize(
            selected_index,
            offset.long(),
            right=True,
        )

        selected_batch_count = torch.bincount(
            batch_index,
            minlength=len(offset),
        )

        selected_offset = torch.cumsum(
            selected_batch_count,
            dim=0,
        ).to(
            dtype=offset.dtype
        )

        return (
            selected_index,
            selected_offset,
        )

    def _intervene_nuisance(
        self,
        nuisance_feature: torch.Tensor,
        offset: torch.Tensor,
    ) -> torch.Tensor:
        result = nuisance_feature.clone()

        start = 0

        for end_value in (
            offset.detach()
            .cpu()
            .tolist()
        ):
            end = int(end_value)
            count = end - start

            if count > 1:
                permutation = torch.randperm(
                    count,
                    device=(
                        nuisance_feature.device
                    ),
                )

                shuffled = (
                    nuisance_feature[
                        start:end
                    ][permutation]
                )

                intervention_mask = (
                    torch.rand(
                        count,
                        1,
                        device=(
                            nuisance_feature.device
                        ),
                    )
                    < self.intervention_probability
                )

                result[start:end] = (
                    torch.where(
                        intervention_mask,
                        shuffled,
                        nuisance_feature[
                            start:end
                        ],
                    )
                )

            start = end

        return result

    def _forward_growth_relation(
        self,
        coord: torch.Tensor,
        offset: torch.Tensor,
        feature: torch.Tensor,
    ) -> torch.Tensor:
        if self.growth_relation is None:
            raise RuntimeError(
                "Growth模块未初始化"
            )

        return self.growth_relation(
            coord=coord,
            offset=offset,
            feature=feature,
        )

    def forward(
        self,
        feature: torch.Tensor,
        coord: torch.Tensor,
        offset: torch.Tensor,
        compute_counterfactual: bool = False,
    ) -> Dict[
        str,
        Optional[torch.Tensor],
    ]:
        self._validate_inputs(
            feature,
            coord,
            offset,
        )

        original_feature = feature

        stable_feature = None
        nuisance_feature = None
        factual_aux_feature = None
        counterfactual_aux_feature = None

        enhanced_feature = (
            original_feature
        )

        if self.causal_enabled:
            # 主分割路径仍对全部点计算稳定因果特征。
            stable_feature = (
                self.causal_decomposition
                .stable_projection(
                    original_feature
                )
            )

            if self.attention_enabled:
                causal_feature = (
                    self.attention_fusion(
                        original_feature,
                        stable_feature,
                    )
                )
            else:
                causal_feature = (
                    stable_feature
                )

            enhanced_feature = (
                original_feature
                + self.causal_residual_scale.to(
                    dtype=(
                        original_feature.dtype
                    )
                )
                * (
                    causal_feature
                    - original_feature
                )
            )

            if compute_counterfactual:
                # JS辅助路径使用有界随机子集。
                # 主segmentation、projector和DDSemi路径仍为全量P160K。
                (
                    consistency_index,
                    consistency_offset,
                ) = (
                    self._select_consistency_indices(
                        offset
                    )
                )

                original_consistency = (
                    original_feature.index_select(
                        0,
                        consistency_index,
                    )
                )

                stable_consistency = (
                    stable_feature.index_select(
                        0,
                        consistency_index,
                    )
                )

                nuisance_feature = (
                    self.causal_decomposition
                    .nuisance_projection(
                        original_consistency
                    )
                )

                intervened_nuisance = (
                    self._intervene_nuisance(
                        nuisance_feature,
                        consistency_offset,
                    )
                )

                factual_causal = (
                    stable_consistency
                    + nuisance_feature
                )

                counterfactual_causal = (
                    stable_consistency
                    + intervened_nuisance
                )

                causal_scale = (
                    self.causal_residual_scale.to(
                        dtype=(
                            original_consistency.dtype
                        )
                    )
                )

                factual_aux_feature = (
                    original_consistency
                    + causal_scale
                    * (
                        factual_causal
                        - original_consistency
                    )
                )

                counterfactual_aux_feature = (
                    original_consistency
                    + causal_scale
                    * (
                        counterfactual_causal
                        - original_consistency
                    )
                )

        if self.growth_enabled:
            growth_residual = (
                self._forward_growth_relation(
                    coord,
                    offset,
                    enhanced_feature,
                )
            )

            enhanced_feature = (
                enhanced_feature
                + self.growth_residual_scale.to(
                    dtype=(
                        enhanced_feature.dtype
                    )
                )
                * growth_residual
            )

        if not torch.isfinite(
            enhanced_feature
        ).all():
            raise RuntimeError(
                "CGAF V2输出包含NaN或Inf"
            )

        return {
            "feature": enhanced_feature,
            "stable_feature": (
                stable_feature
            ),
            "nuisance_feature": (
                nuisance_feature
            ),
            "factual_aux_feature": (
                factual_aux_feature
            ),
            "counterfactual_aux_feature": (
                counterfactual_aux_feature
            ),
        }
