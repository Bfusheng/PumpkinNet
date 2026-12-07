"""
Dual-space hardness sampling for Pumpkin DDSemi v2.

Stage 5:
1. Geometric-space hardness:
   mean Euclidean distance to spatial k-nearest neighbours.
2. Feature-space hardness:
   mean cosine distance to k-nearest class memory features.
3. Robustly normalize both hardness measurements.
4. Fuse the two spaces into a point-wise weight.
5. Reweight only the intra-branch point-to-anchor loss.

Cross-branch loss remains unweighted.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import torch_cluster

from pointcept.models.utils import offset2batch

from .builder import MODELS
from .pumpkin_ddsemi_dual_view_geom_v2 import (
    PumpkinDDSemiDualViewGeomSegmentorV2,
)


@MODELS.register_module(
    "PumpkinDDSemiHardnessSegmentorV2"
)
class PumpkinDDSemiHardnessSegmentorV2(
    PumpkinDDSemiDualViewGeomSegmentorV2
):
    def __init__(
        self,
        *args,
        geometry_knn=16,
        feature_knn=16,
        feature_distance_chunk_size=4096,
        hardness_quantile_low=0.05,
        hardness_quantile_high=0.95,
        geometry_hardness_weight=0.5,
        feature_hardness_weight=0.5,
        hardness_strength=1.0,
        hardness_weight_min=0.5,
        hardness_weight_max=2.0,
        **kwargs,
    ):
        super().__init__(
            *args,
            **kwargs,
        )

        self.geometry_knn = int(
            geometry_knn
        )

        self.feature_knn = int(
            feature_knn
        )

        self.feature_distance_chunk_size = int(
            feature_distance_chunk_size
        )

        self.hardness_quantile_low = float(
            hardness_quantile_low
        )

        self.hardness_quantile_high = float(
            hardness_quantile_high
        )

        self.geometry_hardness_weight = float(
            geometry_hardness_weight
        )

        self.feature_hardness_weight = float(
            feature_hardness_weight
        )

        self.hardness_strength = float(
            hardness_strength
        )

        self.hardness_weight_min = float(
            hardness_weight_min
        )

        self.hardness_weight_max = float(
            hardness_weight_max
        )

        if self.geometry_knn <= 0:
            raise ValueError(
                "geometry_knn必须大于0"
            )

        if self.feature_knn <= 0:
            raise ValueError(
                "feature_knn必须大于0"
            )

        if (
            self.feature_distance_chunk_size
            <= 0
        ):
            raise ValueError(
                "feature_distance_chunk_size"
                "必须大于0"
            )

        if not (
            0.0
            <= self.hardness_quantile_low
            < self.hardness_quantile_high
            <= 1.0
        ):
            raise ValueError(
                "困难度分位数范围错误"
            )

        if (
            self.geometry_hardness_weight
            < 0
        ):
            raise ValueError(
                "geometry_hardness_weight"
                "不能小于0"
            )

        if (
            self.feature_hardness_weight
            < 0
        ):
            raise ValueError(
                "feature_hardness_weight"
                "不能小于0"
            )

        if (
            self.geometry_hardness_weight
            + self.feature_hardness_weight
            <= 0
        ):
            raise ValueError(
                "两个困难空间的权重之和"
                "必须大于0"
            )

        if self.hardness_strength < 0:
            raise ValueError(
                "hardness_strength不能小于0"
            )

        if (
            self.hardness_weight_min
            <= 0
        ):
            raise ValueError(
                "hardness_weight_min必须大于0"
            )

        if (
            self.hardness_weight_max
            < self.hardness_weight_min
        ):
            raise ValueError(
                "hardness_weight_max不能小于"
                "hardness_weight_min"
            )

    @staticmethod
    def _validate_point_tensor(
        tensor,
        expected_points,
        name,
    ):
        if tensor.ndim != 2:
            raise ValueError(
                f"{name}必须为二维张量，"
                f"实际为{tensor.shape}"
            )

        if len(tensor) != int(
            expected_points
        ):
            raise ValueError(
                f"{name}点数不一致："
                f"{len(tensor)} != "
                f"{expected_points}"
            )

        if not torch.isfinite(
            tensor
        ).all():
            raise RuntimeError(
                f"{name}包含NaN或Inf"
            )

    @staticmethod
    def _valid_label_mask(
        labels,
        num_classes,
        ignore_index,
    ):
        labels = labels.reshape(
            -1
        ).long()

        return (
            (labels != ignore_index)
            & (labels >= 0)
            & (labels < num_classes)
        )

    def _robust_normalize(
        self,
        values,
        valid_mask,
    ):
        """
        Map valid hardness values approximately into [0, 1].

        The lower and upper quantiles reduce the effect of extreme outliers.
        Invalid points receive zero hardness.
        """

        values = (
            values.detach()
            .float()
            .reshape(-1)
        )

        valid_mask = (
            valid_mask.reshape(-1)
            .bool()
        )

        if len(values) != len(
            valid_mask
        ):
            raise ValueError(
                "values与valid_mask长度不一致"
            )

        result = torch.zeros_like(
            values
        )

        valid_values = values[
            valid_mask
        ]

        if len(valid_values) == 0:
            return result

        if len(valid_values) == 1:
            result[
                valid_mask
            ] = 0.5

            return result

        lower = torch.quantile(
            valid_values,
            self.hardness_quantile_low,
        )

        upper = torch.quantile(
            valid_values,
            self.hardness_quantile_high,
        )

        scale = (
            upper - lower
        ).clamp_min(
            1e-6
        )

        normalized = (
            (
                valid_values - lower
            )
            / scale
        ).clamp(
            min=0.0,
            max=1.0,
        )

        result[
            valid_mask
        ] = normalized

        return result

    @torch.no_grad()
    def compute_geometry_hardness(
        self,
        coord,
        offset,
    ):
        """
        A geometrically sparse point has a larger average spatial
        k-neighbour distance and therefore a larger hardness value.
        """

        self._validate_point_tensor(
            coord,
            len(coord),
            "coord",
        )

        if coord.shape[1] != 3:
            raise ValueError(
                "coord第二维必须为3"
            )

        total_points = int(
            len(coord)
        )

        if total_points <= 1:
            return torch.zeros(
                total_points,
                device=coord.device,
                dtype=torch.float32,
            )

        batch = offset2batch(
            offset
        ).to(
            device=coord.device
        )

        if len(batch) != total_points:
            raise RuntimeError(
                "offset生成的batch长度错误"
            )

        # 每个batch的点数决定可使用的最大k。
        batch_count = torch.bincount(
            batch
        )

        minimum_points = int(
            batch_count.min().item()
        )

        neighbour_count = min(
            self.geometry_knn,
            minimum_points - 1,
        )

        if neighbour_count <= 0:
            return torch.zeros(
                total_points,
                device=coord.device,
                dtype=torch.float32,
            )

        edge_index = (
            torch_cluster.knn_graph(
                x=coord.detach().float(),
                k=neighbour_count,
                batch=batch,
                loop=False,
                flow="source_to_target",
            )
        )

        source = edge_index[0]
        target = edge_index[1]

        edge_distance = (
            coord[
                source
            ].float()
            - coord[
                target
            ].float()
        ).norm(
            p=2,
            dim=1,
        )

        distance_sum = torch.zeros(
            total_points,
            device=coord.device,
            dtype=torch.float32,
        )

        neighbour_sum = torch.zeros(
            total_points,
            device=coord.device,
            dtype=torch.float32,
        )

        distance_sum.index_add_(
            0,
            target,
            edge_distance,
        )

        neighbour_sum.index_add_(
            0,
            target,
            torch.ones_like(
                edge_distance
            ),
        )

        mean_distance = (
            distance_sum
            / neighbour_sum.clamp_min(
                1.0
            )
        )

        if not torch.isfinite(
            mean_distance
        ).all():
            raise RuntimeError(
                "几何困难度包含NaN或Inf"
            )

        return mean_distance

    @torch.no_grad()
    def _class_memory_knn_distance(
        self,
        query,
        class_memory,
    ):
        """
        Mean cosine distance from each query feature to its nearest
        features in the corresponding class memory.
        """

        if query.ndim != 2:
            raise ValueError(
                "query必须为二维张量"
            )

        if class_memory.ndim != 2:
            raise ValueError(
                "class_memory必须为二维张量"
            )

        if (
            query.shape[1]
            != self.projection_dim
        ):
            raise ValueError(
                "query投影维度错误"
            )

        if (
            class_memory.shape[1]
            != self.projection_dim
        ):
            raise ValueError(
                "class_memory投影维度错误"
            )

        if len(query) == 0:
            return torch.empty(
                0,
                device=query.device,
                dtype=torch.float32,
            )

        if len(class_memory) == 0:
            return torch.ones(
                len(query),
                device=query.device,
                dtype=torch.float32,
            )

        query = F.normalize(
            query.detach().float(),
            p=2,
            dim=1,
            eps=1e-12,
        )

        class_memory = F.normalize(
            class_memory.detach().float(),
            p=2,
            dim=1,
            eps=1e-12,
        )

        neighbour_count = min(
            self.feature_knn,
            len(class_memory),
        )

        output_parts = []

        for start in range(
            0,
            len(query),
            self.feature_distance_chunk_size,
        ):
            end = min(
                start
                + self.feature_distance_chunk_size,
                len(query),
            )

            similarity = (
                query[
                    start:end
                ]
                @ class_memory.transpose(
                    0,
                    1,
                )
            )

            nearest_similarity = (
                torch.topk(
                    similarity,
                    k=neighbour_count,
                    dim=1,
                    largest=True,
                    sorted=False,
                ).values
            )

            mean_cosine_distance = (
                1.0
                - nearest_similarity.mean(
                    dim=1
                )
            ).clamp_min(
                0.0
            )

            output_parts.append(
                mean_cosine_distance
            )

        result = torch.cat(
            output_parts,
            dim=0,
        )

        if not torch.isfinite(
            result
        ).all():
            raise RuntimeError(
                "特征kNN距离包含NaN或Inf"
            )

        return result

    @torch.no_grad()
    def compute_feature_hardness(
        self,
        embedding,
        labels,
    ):
        """
        Feature-space sparsity is estimated inside the predicted class.
        A point far from its nearest same-class memory features is harder.
        """

        labels = labels.reshape(
            -1
        ).long()

        self._validate_point_tensor(
            embedding,
            len(labels),
            "embedding",
        )

        if (
            embedding.shape[1]
            != self.projection_dim
        ):
            raise ValueError(
                "embedding维度错误"
            )

        result = torch.zeros(
            len(labels),
            device=embedding.device,
            dtype=torch.float32,
        )

        valid_mask = (
            self._valid_label_mask(
                labels,
                self.num_classes,
                self.ignore_index,
            )
        )

        for class_index in range(
            self.num_classes
        ):
            class_mask = (
                valid_mask
                & (
                    labels
                    == class_index
                )
            )

            if not torch.any(
                class_mask
            ):
                continue

            class_memory = (
                self.get_class_memory(
                    class_index
                )
            )

            if len(class_memory) == 0:
                result[
                    class_mask
                ] = 1.0

                continue

            class_distance = (
                self._class_memory_knn_distance(
                    embedding[
                        class_mask
                    ],
                    class_memory,
                )
            )

            result[
                class_mask
            ] = class_distance

        if not torch.isfinite(
            result
        ).all():
            raise RuntimeError(
                "特征困难度包含NaN或Inf"
            )

        return result

    @torch.no_grad()
    def build_dual_space_weight(
        self,
        coord,
        offset,
        embedding,
        labels,
    ):
        labels = labels.reshape(
            -1
        ).long()

        valid_mask = (
            self._valid_label_mask(
                labels,
                self.num_classes,
                self.ignore_index,
            )
        )

        geometry_raw = (
            self.compute_geometry_hardness(
                coord,
                offset,
            )
        )

        feature_raw = (
            self.compute_feature_hardness(
                embedding,
                labels,
            )
        )

        geometry_normalized = (
            self._robust_normalize(
                geometry_raw,
                valid_mask,
            )
        )

        feature_normalized = (
            self._robust_normalize(
                feature_raw,
                valid_mask,
            )
        )

        denominator = (
            self.geometry_hardness_weight
            + self.feature_hardness_weight
        )

        combined_hardness = (
            self.geometry_hardness_weight
            * geometry_normalized
            + self.feature_hardness_weight
            * feature_normalized
        ) / denominator

        # Start from 1 and emphasize hard samples.
        raw_weight = (
            1.0
            + self.hardness_strength
            * combined_hardness
        )

        point_weight = torch.ones_like(
            raw_weight
        )

        if torch.any(
            valid_mask
        ):
            valid_weight = raw_weight[
                valid_mask
            ]

            # Keep the valid-point average at one so the global scale of
            # the contrastive loss is not changed solely by reweighting.
            valid_weight = (
                valid_weight
                / valid_weight.mean()
                .clamp_min(1e-6)
            )

            valid_weight = (
                valid_weight.clamp(
                    min=(
                        self.hardness_weight_min
                    ),
                    max=(
                        self.hardness_weight_max
                    ),
                )
            )

            # Renormalize after clipping.
            valid_weight = (
                valid_weight
                / valid_weight.mean()
                .clamp_min(1e-6)
            )

            point_weight[
                valid_mask
            ] = valid_weight

        point_weight = (
            point_weight.detach()
        )

        return {
            "geometry_hardness_raw": (
                geometry_raw
            ),
            "feature_hardness_raw": (
                feature_raw
            ),
            "geometry_hardness": (
                geometry_normalized
            ),
            "feature_hardness": (
                feature_normalized
            ),
            "combined_hardness": (
                combined_hardness
            ),
            "point_weight": (
                point_weight
            ),
            "valid_mask": valid_mask,
        }

    @staticmethod
    def _masked_statistics(
        tensor,
        mask,
    ):
        tensor = tensor.detach().float()
        mask = mask.reshape(-1).bool()

        selected = tensor[
            mask
        ]

        if len(selected) == 0:
            return {
                "count": 0,
                "min": 0.0,
                "mean": 0.0,
                "max": 0.0,
                "std": 0.0,
            }

        return {
            "count": int(
                len(selected)
            ),
            "min": float(
                selected.min().item()
            ),
            "mean": float(
                selected.mean().item()
            ),
            "max": float(
                selected.max().item()
            ),
            "std": float(
                selected.std(
                    unbiased=False
                ).item()
            ),
        }

    def compute_dual_view_anchor_losses(
        self,
        unlabeled_dict,
    ):
        # Parent computes the geometry-aware views, embeddings,
        # pseudo labels, unweighted intra loss and cross loss.
        output = (
            super().compute_dual_view_anchor_losses(
                unlabeled_dict
            )
        )

        labels = output[
            "consensus_pseudo_label"
        ]

        weight_result1 = (
            self.build_dual_space_weight(
                coord=output[
                    "view1_coord"
                ],
                offset=unlabeled_dict[
                    "offset"
                ],
                embedding=output[
                    "embedding1"
                ],
                labels=labels,
            )
        )

        weight_result2 = (
            self.build_dual_space_weight(
                coord=output[
                    "view2_coord"
                ],
                offset=unlabeled_dict[
                    "offset"
                ],
                embedding=output[
                    "embedding2"
                ],
                labels=labels,
            )
        )

        weighted_intra_loss1 = (
            self.point_to_anchor_loss(
                output[
                    "embedding1"
                ],
                labels,
                point_weight=(
                    weight_result1[
                        "point_weight"
                    ]
                ),
            )
        )

        weighted_intra_loss2 = (
            self.point_to_anchor_loss(
                output[
                    "embedding2"
                ],
                labels,
                point_weight=(
                    weight_result2[
                        "point_weight"
                    ]
                ),
            )
        )

        weighted_intra_loss = (
            weighted_intra_loss1
            + weighted_intra_loss2
        ) * 0.5

        unweighted_intra_loss = (
            output[
                "intra_loss"
            ]
        )

        # Cross loss is deliberately left unchanged.
        cross_loss = output[
            "cross_loss"
        ]

        output.update(
            {
                "intra_loss_unweighted": (
                    unweighted_intra_loss
                ),
                "intra_loss_weighted": (
                    weighted_intra_loss
                ),
                "intra_loss": (
                    weighted_intra_loss
                ),
                "intra_loss_view1_weighted": (
                    weighted_intra_loss1
                ),
                "intra_loss_view2_weighted": (
                    weighted_intra_loss2
                ),
                "cross_loss_unweighted": (
                    cross_loss
                ),
                "geometry_hardness_view1": (
                    weight_result1[
                        "geometry_hardness"
                    ]
                ),
                "geometry_hardness_view2": (
                    weight_result2[
                        "geometry_hardness"
                    ]
                ),
                "feature_hardness_view1": (
                    weight_result1[
                        "feature_hardness"
                    ]
                ),
                "feature_hardness_view2": (
                    weight_result2[
                        "feature_hardness"
                    ]
                ),
                "combined_hardness_view1": (
                    weight_result1[
                        "combined_hardness"
                    ]
                ),
                "combined_hardness_view2": (
                    weight_result2[
                        "combined_hardness"
                    ]
                ),
                "hardness_weight_view1": (
                    weight_result1[
                        "point_weight"
                    ]
                ),
                "hardness_weight_view2": (
                    weight_result2[
                        "point_weight"
                    ]
                ),
                "hardness_valid_mask": (
                    weight_result1[
                        "valid_mask"
                    ]
                ),
                "geometry_statistics_view1": (
                    self._masked_statistics(
                        weight_result1[
                            "geometry_hardness"
                        ],
                        weight_result1[
                            "valid_mask"
                        ],
                    )
                ),
                "geometry_statistics_view2": (
                    self._masked_statistics(
                        weight_result2[
                            "geometry_hardness"
                        ],
                        weight_result2[
                            "valid_mask"
                        ],
                    )
                ),
                "feature_statistics_view1": (
                    self._masked_statistics(
                        weight_result1[
                            "feature_hardness"
                        ],
                        weight_result1[
                            "valid_mask"
                        ],
                    )
                ),
                "feature_statistics_view2": (
                    self._masked_statistics(
                        weight_result2[
                            "feature_hardness"
                        ],
                        weight_result2[
                            "valid_mask"
                        ],
                    )
                ),
                "combined_statistics_view1": (
                    self._masked_statistics(
                        weight_result1[
                            "combined_hardness"
                        ],
                        weight_result1[
                            "valid_mask"
                        ],
                    )
                ),
                "combined_statistics_view2": (
                    self._masked_statistics(
                        weight_result2[
                            "combined_hardness"
                        ],
                        weight_result2[
                            "valid_mask"
                        ],
                    )
                ),
                "weight_statistics_view1": (
                    self._masked_statistics(
                        weight_result1[
                            "point_weight"
                        ],
                        weight_result1[
                            "valid_mask"
                        ],
                    )
                ),
                "weight_statistics_view2": (
                    self._masked_statistics(
                        weight_result2[
                            "point_weight"
                        ],
                        weight_result2[
                            "valid_mask"
                        ],
                    )
                ),
            }
        )

        return output
