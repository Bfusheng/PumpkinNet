"""
PT-v3m2 + RandLA-style Local Feature Aggregation + RIGD.

实验定义
--------
E2-A:
    rigd_mode="zero"
    标准 RandLA LocSE + 零值 RIGD 占位。

E2-B:
    rigd_mode="real"
    标准 RandLA LocSE + 真实旋转不变局部几何描述子。

两组网络结构、参数数量和初始化完全一致，仅 RIGD 输入值不同。

注意：
1. 该模块增强 PT-v3m2，不以完整 RandLA-Net 替换 PT-v3m2。
2. RIGD 描述子旋转不变，但整个网络仍含标准 LocSE，
   因此应称为“旋转不变几何增强”，不能声称整个模型严格旋转不变。
3. KNN 使用 pointops CUDA，禁止改成 torch.cdist。
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import pointops

from pointcept.models.builder import MODELS
from pointcept.models.point_transformer_v3.point_transformer_v3m2_sonata import (
    PointTransformerV3,
)


class SharedMLP(nn.Module):
    """逐邻域边共享的 MLP。"""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, out_channels),
            nn.LayerNorm(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RandLAAttentivePooling(nn.Module):
    """
    RandLA 风格局部空间编码与注意力池化。

    输入：
        feature: [N, C]
        geometry: [M, K, G]，按 chunk 输入
        index: [M, K]

    输出：
        pooled: [M, C]
    """

    def __init__(
        self,
        feature_channels: int,
        geometry_channels: int,
        geometry_hidden_channels: int,
    ) -> None:
        super().__init__()

        self.geometry_encoder = SharedMLP(
            in_channels=geometry_channels,
            hidden_channels=geometry_hidden_channels,
            out_channels=geometry_hidden_channels,
        )

        fusion_channels = (
            feature_channels
            + geometry_hidden_channels
        )

        self.value_mlp = nn.Sequential(
            nn.Linear(fusion_channels, feature_channels),
            nn.LayerNorm(feature_channels),
            nn.GELU(),
            nn.Linear(feature_channels, feature_channels),
        )

        self.attention_mlp = nn.Sequential(
            nn.Linear(fusion_channels, feature_channels),
            nn.GELU(),
            nn.Linear(feature_channels, 1),
        )

        self.output_norm = nn.LayerNorm(feature_channels)

    def forward(
        self,
        full_feature: torch.Tensor,
        center_feature: torch.Tensor,
        neighbor_index: torch.Tensor,
        geometry: torch.Tensor,
    ) -> torch.Tensor:
        neighbor_feature = full_feature[neighbor_index]

        geometry_feature = self.geometry_encoder(
            geometry
        )

        fusion = torch.cat(
            [
                neighbor_feature,
                geometry_feature,
            ],
            dim=-1,
        )

        value = self.value_mlp(fusion)
        attention = self.attention_mlp(fusion)
        attention = F.softmax(attention, dim=1)

        pooled = torch.sum(
            attention * value,
            dim=1,
        )

        # RandLA 风格残差聚合。
        pooled = self.output_norm(
            pooled + center_feature
        )

        return pooled


class PumpkinRandLFARIGD(nn.Module):
    """
    南瓜幼苗局部特征聚合模块。

    标准 LocSE：
        [p_i, p_j, p_j-p_i, ||p_j-p_i||]，共 10 维。

    RIGD：
        1. 归一化点对距离；
        2. 方向与中心法向夹角绝对余弦；
        3. 方向与邻居法向夹角绝对余弦；
        4. 中心与邻居法向夹角绝对余弦；
        5-8. 中心点 Linearity/Planarity/Scattering/Curvature；
        9-12. 邻居点对应四种局部形状特征。

    总几何输入：
        10 维 LocSE + 12 维 RIGD = 22 维。
    """

    VALID_RIGD_MODES = {
        "zero",
        "real",
    }

    def __init__(
        self,
        feature_channels: int,
        num_neighbors: int = 16,
        geometry_hidden_channels: int = 32,
        chunk_size: int = 16384,
        rigd_mode: str = "zero",
        epsilon: float = 1.0e-6,
        zero_init_output: bool = True,
        use_checkpoint: bool = True,
    ) -> None:
        super().__init__()

        if num_neighbors <= 0:
            raise ValueError(
                "num_neighbors 必须大于 0"
            )

        if chunk_size <= 0:
            raise ValueError(
                "chunk_size 必须大于 0"
            )

        if rigd_mode not in self.VALID_RIGD_MODES:
            raise ValueError(
                f"不支持 rigd_mode={rigd_mode!r}，"
                f"应为 {sorted(self.VALID_RIGD_MODES)}"
            )

        self.feature_channels = int(
            feature_channels
        )
        self.num_neighbors = int(
            num_neighbors
        )
        self.geometry_hidden_channels = int(
            geometry_hidden_channels
        )
        self.chunk_size = int(
            chunk_size
        )
        self.rigd_mode = str(
            rigd_mode
        )
        self.epsilon = float(
            epsilon
        )
        self.use_checkpoint = bool(
            use_checkpoint
        )

        self.standard_locse_dim = 10
        self.rigd_dim = 12
        self.geometry_channels = (
            self.standard_locse_dim
            + self.rigd_dim
        )

        # 两级 LFA，参数在 E2-A 与 E2-B 中完全相同。
        self.lfa_stage1 = RandLAAttentivePooling(
            feature_channels=self.feature_channels,
            geometry_channels=self.geometry_channels,
            geometry_hidden_channels=(
                self.geometry_hidden_channels
            ),
        )

        self.lfa_stage2 = RandLAAttentivePooling(
            feature_channels=self.feature_channels,
            geometry_channels=self.geometry_channels,
            geometry_hidden_channels=(
                self.geometry_hidden_channels
            ),
        )

        # 零初始化残差适配器：
        # 训练开始时严格保持原 C1-R PT-v3m2 行为。
        self.output_adapter = nn.Sequential(
            nn.LayerNorm(self.feature_channels),
            nn.Linear(
                self.feature_channels,
                self.feature_channels,
            ),
        )

        if zero_init_output:
            output_linear = self.output_adapter[-1]
            nn.init.zeros_(output_linear.weight)
            if output_linear.bias is not None:
                nn.init.zeros_(output_linear.bias)
            nn.init.zeros_(output_linear.bias)

    @staticmethod
    def _autocast_disabled(
        device: torch.device,
    ):
        device_type = device.type

        return torch.autocast(
            device_type=device_type,
            enabled=False,
        )

    def _query_knn(
        self,
        coord: torch.Tensor,
        offset: torch.Tensor,
    ) -> torch.Tensor:
        """
        使用 pointops CUDA 构建批次隔离的 KNN。

        返回：
            [N, K]，不包含中心点自身。
        """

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

        query_k = self.num_neighbors + 1

        with torch.no_grad():
            with self._autocast_disabled(
                coord.device
            ):
                index_all, _ = pointops.knn_query(
                    query_k,
                    coord_fp32,
                    offset_int,
                )

        index_all = index_all.long()

        point_count = coord.shape[0]
        self_index = torch.arange(
            point_count,
            device=coord.device,
            dtype=torch.long,
        )

        # pointops 自查询通常将自身放在第一位。
        if torch.all(
            index_all[:, 0] == self_index
        ):
            return index_all[
                :,
                1 : self.num_neighbors + 1,
            ].contiguous()

        # 回退路径：显式剔除自身。
        non_self = (
            index_all
            != self_index.unsqueeze(1)
        )

        non_self_count = non_self.sum(dim=1)

        if torch.any(
            non_self_count
            < self.num_neighbors
        ):
            raise RuntimeError(
                "KNN 结果中有效非自身邻居数量不足"
            )

        candidate_position = torch.arange(
            query_k,
            device=coord.device,
        ).view(1, -1).expand(
            point_count,
            -1,
        )


        invalid_position = torch.full_like(
            candidate_position,
            query_k,
        )

        candidate_position = torch.where(
            non_self,
            candidate_position,
            invalid_position,
        )

        selected_position = torch.argsort(
            candidate_position,
            dim=1,
        )[:, : self.num_neighbors]

        return torch.gather(
            index_all,
            dim=1,
            index=selected_position,
        ).contiguous()

    def _compute_point_shape_descriptor(
        self,
        coord: torch.Tensor,
        neighbor_index: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算每个点的 PCA 法向和四维形状描述子。

        返回：
            normal: [N, 3]
            shape: [N, 4]
                Linearity
                Planarity
                Scattering
                Curvature
        """

        coord_fp32 = (
            coord.detach()
            .float()
            .contiguous()
        )

        point_count = coord_fp32.shape[0]

        normal = torch.empty(
            (point_count, 3),
            device=coord.device,
            dtype=torch.float32,
        )

        shape = torch.empty(
            (point_count, 4),
            device=coord.device,
            dtype=torch.float32,
        )

        with torch.no_grad():
            with self._autocast_disabled(
                coord.device
            ):
                for start in range(
                    0,
                    point_count,
                    self.chunk_size,
                ):
                    end = min(
                        start + self.chunk_size,
                        point_count,
                    )

                    index_chunk = neighbor_index[
                        start:end
                    ]

                    center = coord_fp32[
                        start:end
                    ].unsqueeze(1)

                    neighbor = coord_fp32[
                        index_chunk
                    ]

                    relative = neighbor - center

                    local_scale = torch.linalg.vector_norm(
                        relative,
                        dim=-1,
                    ).mean(
                        dim=1,
                        keepdim=True,
                    ).clamp_min(
                        self.epsilon
                    )

                    relative_normalized = (
                        relative
                        / local_scale.unsqueeze(-1)
                    )

                    covariance = torch.matmul(
                        relative_normalized.transpose(
                            1,
                            2,
                        ),
                        relative_normalized,
                    ) / float(
                        self.num_neighbors
                    )

                    eigenvalue, eigenvector = (
                        torch.linalg.eigh(
                            covariance
                        )
                    )

                    eigenvalue = torch.clamp(
                        eigenvalue,
                        min=0.0,
                    )

                    # eigh 升序：
                    # λ_small <= λ_middle <= λ_large
                    lambda_small = eigenvalue[:, 0]
                    lambda_middle = eigenvalue[:, 1]
                    lambda_large = eigenvalue[:, 2]

                    denominator_large = (
                        lambda_large
                        .clamp_min(self.epsilon)
                    )

                    linearity = (
                        lambda_large
                        - lambda_middle
                    ) / denominator_large

                    planarity = (
                        lambda_middle
                        - lambda_small
                    ) / denominator_large

                    scattering = (
                        lambda_small
                        / denominator_large
                    )

                    curvature = (
                        lambda_small
                        / (
                            lambda_small
                            + lambda_middle
                            + lambda_large
                        ).clamp_min(
                            self.epsilon
                        )
                    )

                    shape_chunk = torch.stack(
                        [
                            linearity,
                            planarity,
                            scattering,
                            curvature,
                        ],
                        dim=-1,
                    )

                    normal_chunk = eigenvector[
                        :,
                        :,
                        0,
                    ]

                    normal[start:end] = (
                        torch.nan_to_num(
                            normal_chunk,
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0,
                        )
                    )

                    shape[start:end] = (
                        torch.nan_to_num(
                            shape_chunk,
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0,
                        )
                    )

        return normal, shape

    def _build_geometry_chunk(
        self,
        coord: torch.Tensor,
        neighbor_index: torch.Tensor,
        start: int,
        end: int,
        normal: Optional[torch.Tensor],
        shape: Optional[torch.Tensor],
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        coord_fp32 = coord.float()

        index_chunk = neighbor_index[
            start:end
        ]

        center_coord = coord_fp32[
            start:end
        ].unsqueeze(1)

        neighbor_coord = coord_fp32[
            index_chunk
        ]

        relative = (
            neighbor_coord
            - center_coord
        )

        distance = torch.linalg.vector_norm(
            relative,
            dim=-1,
            keepdim=True,
        )

        center_expand = center_coord.expand(
            -1,
            self.num_neighbors,
            -1,
        )

        # 标准 RandLA LocSE，10 维。
        standard_locse = torch.cat(
            [
                center_expand,
                neighbor_coord,
                relative,
                distance,
            ],
            dim=-1,
        )

        if self.rigd_mode == "zero":
            rigd = torch.zeros(
                (
                    end - start,
                    self.num_neighbors,
                    self.rigd_dim,
                ),
                device=coord.device,
                dtype=torch.float32,
            )

        else:
            if normal is None or shape is None:
                raise RuntimeError(
                    "real RIGD 模式缺少法向或形状描述子"
                )

            local_scale = distance.mean(
                dim=1,
                keepdim=True,
            ).clamp_min(
                self.epsilon
            )

            normalized_distance = (
                distance / local_scale
            )

            direction = (
                relative
                / distance.clamp_min(
                    self.epsilon
                )
            )

            center_normal = normal[
                start:end
            ].unsqueeze(1).expand(
                -1,
                self.num_neighbors,
                -1,
            )

            neighbor_normal = normal[
                index_chunk
            ]

            direction_center_cos = torch.abs(
                torch.sum(
                    direction * center_normal,
                    dim=-1,
                    keepdim=True,
                )
            )

            direction_neighbor_cos = torch.abs(
                torch.sum(
                    direction * neighbor_normal,
                    dim=-1,
                    keepdim=True,
                )
            )

            normal_cos = torch.abs(
                torch.sum(
                    center_normal * neighbor_normal,
                    dim=-1,
                    keepdim=True,
                )
            )

            center_shape = shape[
                start:end
            ].unsqueeze(1).expand(
                -1,
                self.num_neighbors,
                -1,
            )

            neighbor_shape = shape[
                index_chunk
            ]

            rigd = torch.cat(
                [
                    normalized_distance,
                    direction_center_cos,
                    direction_neighbor_cos,
                    normal_cos,
                    center_shape,
                    neighbor_shape,
                ],
                dim=-1,
            )

            rigd = torch.nan_to_num(
                rigd,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

        geometry = torch.cat(
            [
                standard_locse,
                rigd,
            ],
            dim=-1,
        )

        if geometry.shape[-1] != (
            self.geometry_channels
        ):
            raise RuntimeError(
                "局部几何编码维度错误："
                f"{geometry.shape[-1]} "
                f"!= {self.geometry_channels}"
            )

        return geometry.to(
            dtype=output_dtype
        )


    def _run_lfa_stage(
        self,
        stage: RandLAAttentivePooling,
        coord: torch.Tensor,
        full_feature: torch.Tensor,
        neighbor_index: torch.Tensor,
        normal: Optional[torch.Tensor],
        shape: Optional[torch.Tensor],
    ) -> torch.Tensor:
        point_count = full_feature.shape[0]

        output_chunks = []

        for start in range(
            0,
            point_count,
            self.chunk_size,
        ):
            end = min(
                start + self.chunk_size,
                point_count,
            )

            # chunk_start/chunk_end 必须通过默认参数固定。
            # 否则 checkpoint 在 backward 重算时会读取循环结束后的值。
            def forward_chunk(
                input_feature: torch.Tensor,
                chunk_start: int = start,
                chunk_end: int = end,
            ) -> torch.Tensor:
                geometry = self._build_geometry_chunk(
                    coord=coord,
                    neighbor_index=neighbor_index,
                    start=chunk_start,
                    end=chunk_end,
                    normal=normal,
                    shape=shape,
                    output_dtype=input_feature.dtype,
                )

                return stage(
                    full_feature=input_feature,
                    center_feature=input_feature[
                        chunk_start:chunk_end
                    ],
                    neighbor_index=neighbor_index[
                        chunk_start:chunk_end
                    ],
                    geometry=geometry,
                )

            should_checkpoint = (
                self.use_checkpoint
                and self.training
                and torch.is_grad_enabled()
                and full_feature.requires_grad
            )

            if should_checkpoint:
                pooled = checkpoint(
                    forward_chunk,
                    full_feature,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                pooled = forward_chunk(
                    full_feature
                )

            output_chunks.append(pooled)

        return torch.cat(
            output_chunks,
            dim=0,
        )

    def compute_rigd_descriptor(
        self,
        coord: torch.Tensor,
        offset: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        供旋转不变性单元测试使用。

        返回：
            neighbor_index: [N, K]
            rigd: [N, K, 12]
        """

        neighbor_index = self._query_knn(
            coord,
            offset,
        )

        normal, shape = (
            self._compute_point_shape_descriptor(
                coord,
                neighbor_index,
            )
        )

        rigd_chunks = []

        original_mode = self.rigd_mode
        self.rigd_mode = "real"

        try:
            for start in range(
                0,
                coord.shape[0],
                self.chunk_size,
            ):
                end = min(
                    start + self.chunk_size,
                    coord.shape[0],
                )

                geometry = self._build_geometry_chunk(
                    coord=coord,
                    neighbor_index=neighbor_index,
                    start=start,
                    end=end,
                    normal=normal,
                    shape=shape,
                    output_dtype=torch.float32,
                )

                rigd_chunks.append(
                    geometry[
                        :,
                        :,
                        self.standard_locse_dim :,
                    ]
                )
        finally:
            self.rigd_mode = original_mode

        return (
            neighbor_index,
            torch.cat(rigd_chunks, dim=0),
        )

    def forward(
        self,
        coord: torch.Tensor,
        offset: torch.Tensor,
        feature: torch.Tensor,
    ) -> torch.Tensor:
        if feature.ndim != 2:
            raise ValueError(
                "feature 必须为 [N, C]"
            )

        if feature.shape[1] != (
            self.feature_channels
        ):
            raise ValueError(
                "输入特征维度错误："
                f"{feature.shape[1]} "
                f"!= {self.feature_channels}"
            )

        neighbor_index = self._query_knn(
            coord,
            offset,
        )

        normal = None
        shape = None

        if self.rigd_mode == "real":
            normal, shape = (
                self._compute_point_shape_descriptor(
                    coord,
                    neighbor_index,
                )
            )

        stage1_feature = self._run_lfa_stage(
            stage=self.lfa_stage1,
            coord=coord,
            full_feature=feature,
            neighbor_index=neighbor_index,
            normal=normal,
            shape=shape,
        )

        stage2_feature = self._run_lfa_stage(
            stage=self.lfa_stage2,
            coord=coord,
            full_feature=stage1_feature,
            neighbor_index=neighbor_index,
            normal=normal,
            shape=shape,
        )

        # 初始时为全零，不改变原 PT-v3m2 输出。
        residual = self.output_adapter(
            stage2_feature
        )

        return residual


class RandLFAEnhancedEmbedding(nn.Module):
    """
    保持原 PT-v3m2 Embedding 参数键名：

        embedding.stem.linear.weight
        embedding.stem.linear.bias
        embedding.stem.norm.*

    新模块只增加：
        embedding.local_enhancer.*
    """

    def __init__(
        self,
        original_embedding: nn.Module,
        randlfa_cfg: Dict,
    ) -> None:
        super().__init__()

        self.in_channels = (
            original_embedding.in_channels
        )
        self.embed_channels = (
            original_embedding.embed_channels
        )

        # 保留原模块名称，保证 C1-R 权重键兼容。
        self.stem = original_embedding.stem
        self.mask_token = (
            original_embedding.mask_token
        )

        self.local_enhancer = (
            PumpkinRandLFARIGD(
                feature_channels=(
                    self.embed_channels
                ),
                **randlfa_cfg,
            )
        )

    def forward(self, point):
        point = self.stem(point)

        if "mask" in point.keys():
            if self.mask_token is None:
                raise RuntimeError(
                    "point 中存在 mask，"
                    "但 embedding.mask_token 未启用"
                )

            point.feat = torch.where(
                point.mask.unsqueeze(-1),
                self.mask_token.to(
                    point.feat.dtype
                ),
                point.feat,
            )

        local_residual = (
            self.local_enhancer(
                coord=point.coord,
                offset=point.offset,
                feature=point.feat,
            )
        )

        point.feat = (
            point.feat
            + local_residual
        )

        return point


@MODELS.register_module(
    "PT-v3m2-RandLFA-v1"
)
class PointTransformerV3RandLFAV1(
    PointTransformerV3
):
    """
    PT-v3m2 的 RandLA-LFA 局部几何增强版本。

    除 Embedding 后增加零初始化局部残差外，
    Encoder、Decoder、Seg Head 和 DDSemi 均保持原结构。
    """

    def __init__(
        self,
        randlfa_cfg: Optional[Dict] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        if randlfa_cfg is None:
            randlfa_cfg = {}

        self.embedding = (
            RandLFAEnhancedEmbedding(
                original_embedding=(
                    self.embedding
                ),
                randlfa_cfg=randlfa_cfg,
            )
        )
