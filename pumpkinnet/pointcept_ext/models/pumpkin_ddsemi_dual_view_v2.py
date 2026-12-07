"""
Dual-view and point-to-anchor components for Pumpkin DDSemi v2.

Stage 4 scope:
1. Construct two correspondence-preserving views.
2. Generate branch and consensus pseudo labels.
3. Compute intra-view and cross-view point-to-anchor losses.
4. Keep sparse grid coordinates and point order unchanged.

This is still an intermediate implementation. Dual-space hardness sampling
and the formal training trainer are added in later stages.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .builder import MODELS
from .pumpkin_ddsemi_v2 import (
    PumpkinDDSemiSegmentorV2,
)


@MODELS.register_module(
    "PumpkinDDSemiDualViewSegmentorV2"
)
class PumpkinDDSemiDualViewSegmentorV2(
    PumpkinDDSemiSegmentorV2
):
    def __init__(
        self,
        *args,
        view_feature_noise_std=0.01,
        view_feature_drop_prob=0.05,
        view_coord_jitter_std=0.002,
        pseudo_conf_threshold=0.95,
        contrast_temperature=0.1,
        **kwargs,
    ):
        super().__init__(
            *args,
            **kwargs,
        )

        self.view_feature_noise_std = float(
            view_feature_noise_std
        )

        self.view_feature_drop_prob = float(
            view_feature_drop_prob
        )

        self.view_coord_jitter_std = float(
            view_coord_jitter_std
        )

        self.pseudo_conf_threshold = float(
            pseudo_conf_threshold
        )

        self.contrast_temperature = float(
            contrast_temperature
        )

        if self.view_feature_noise_std < 0:
            raise ValueError(
                "view_feature_noise_std不能小于0"
            )

        if not (
            0.0
            <= self.view_feature_drop_prob
            < 1.0
        ):
            raise ValueError(
                "view_feature_drop_prob必须位于[0,1)"
            )

        if self.view_coord_jitter_std < 0:
            raise ValueError(
                "view_coord_jitter_std不能小于0"
            )

        if not (
            0.0
            < self.pseudo_conf_threshold
            <= 1.0
        ):
            raise ValueError(
                "pseudo_conf_threshold必须位于(0,1]"
            )

        if self.contrast_temperature <= 0:
            raise ValueError(
                "contrast_temperature必须大于0"
            )

    @staticmethod
    def _clone_input_dict(
        input_dict,
    ):
        result = {}

        for key, value in input_dict.items():
            if isinstance(
                value,
                torch.Tensor,
            ):
                result[key] = value.clone()
            else:
                result[key] = value

        return result

    def _make_corresponding_view(
        self,
        input_dict,
    ):
        view = self._clone_input_dict(
            input_dict
        )

        if "feat" not in view:
            raise KeyError(
                "无标签输入缺少feat"
            )

        if "coord" not in view:
            raise KeyError(
                "无标签输入缺少coord"
            )

        if "grid_coord" not in view:
            raise KeyError(
                "无标签输入缺少grid_coord"
            )

        feature = view[
            "feat"
        ].float()

        coord = view[
            "coord"
        ].float()

        # 独立颜色/特征噪声。
        if (
            self.view_feature_noise_std
            > 0
        ):
            feature = (
                feature
                + torch.randn_like(
                    feature
                )
                * self.view_feature_noise_std
            )

        # 只遮挡特征，不删除点，保持严格逐点对应。
        if (
            self.view_feature_drop_prob
            > 0
        ):
            drop_mask = (
                torch.rand(
                    feature.shape[0],
                    device=feature.device,
                )
                < self.view_feature_drop_prob
            )

            feature = feature.clone()
            feature[
                drop_mask
            ] = 0.0

        # coord用于后续几何困难度；
        # grid_coord保持不变，避免重新体素化和对应关系破坏。
        if (
            self.view_coord_jitter_std
            > 0
        ):
            coord = (
                coord
                + torch.randn_like(
                    coord
                )
                * self.view_coord_jitter_std
            )

        view[
            "feat"
        ] = feature

        view[
            "coord"
        ] = coord

        return view

    def build_dual_views(
        self,
        input_dict,
    ):
        view1 = (
            self._make_corresponding_view(
                input_dict
            )
        )

        view2 = (
            self._make_corresponding_view(
                input_dict
            )
        )

        if (
            view1["feat"].shape
            != view2["feat"].shape
        ):
            raise RuntimeError(
                "双视图feat形状不一致"
            )

        if (
            view1["coord"].shape
            != view2["coord"].shape
        ):
            raise RuntimeError(
                "双视图coord形状不一致"
            )

        if not torch.equal(
            view1["grid_coord"],
            view2["grid_coord"],
        ):
            raise RuntimeError(
                "双视图grid_coord发生变化，"
                "逐点对应无法保证"
            )

        if not torch.equal(
            view1["offset"],
            view2["offset"],
        ):
            raise RuntimeError(
                "双视图offset不一致"
            )

        return view1, view2

    def anchors_ready(
        self,
    ):
        return bool(
            torch.all(
                self.class_anchor_valid
            ).item()
        )

    def anchor_logits(
        self,
        embedding,
    ):
        if not self.anchors_ready():
            raise RuntimeError(
                "类别Anchor尚未全部准备完成"
            )

        embedding = F.normalize(
            embedding.float(),
            p=2,
            dim=1,
            eps=1e-12,
        )

        anchors = F.normalize(
            self.class_anchors.float(),
            p=2,
            dim=1,
            eps=1e-12,
        )

        logits = (
            embedding
            @ anchors.transpose(
                0,
                1,
            )
        ) / self.contrast_temperature

        if not torch.isfinite(
            logits
        ).all():
            raise RuntimeError(
                "anchor logits包含NaN或Inf"
            )

        return logits

    def generate_branch_pseudo_labels(
        self,
        seg_logits,
    ):
        probability = torch.softmax(
            seg_logits.detach().float(),
            dim=1,
        )

        confidence, label = (
            probability.max(
                dim=1
            )
        )

        pseudo_label = torch.full_like(
            label,
            self.ignore_index,
        )

        valid_mask = (
            confidence
            >= self.pseudo_conf_threshold
        )

        pseudo_label[
            valid_mask
        ] = label[
            valid_mask
        ]

        return {
            "pseudo_label": (
                pseudo_label
            ),
            "confidence": confidence,
            "valid_mask": valid_mask,
            "probability": probability,
        }

    def generate_consensus_pseudo_labels(
        self,
        seg_logits1,
        seg_logits2,
    ):
        probability1 = torch.softmax(
            seg_logits1.detach().float(),
            dim=1,
        )

        probability2 = torch.softmax(
            seg_logits2.detach().float(),
            dim=1,
        )

        probability = (
            probability1
            + probability2
        ) * 0.5

        confidence, label = (
            probability.max(
                dim=1
            )
        )

        branch_label1 = (
            probability1.argmax(
                dim=1
            )
        )

        branch_label2 = (
            probability2.argmax(
                dim=1
            )
        )

        agreement_mask = (
            branch_label1
            == branch_label2
        )

        confidence_mask = (
            confidence
            >= self.pseudo_conf_threshold
        )

        valid_mask = (
            agreement_mask
            & confidence_mask
        )

        pseudo_label = torch.full_like(
            label,
            self.ignore_index,
        )

        pseudo_label[
            valid_mask
        ] = label[
            valid_mask
        ]

        return {
            "pseudo_label": (
                pseudo_label
            ),
            "confidence": confidence,
            "agreement_mask": (
                agreement_mask
            ),
            "valid_mask": valid_mask,
            "probability": probability,
        }

    def point_to_anchor_loss(
        self,
        embedding,
        labels,
        point_weight=None,
    ):
        labels = labels.reshape(
            -1
        ).long()

        anchor_logits = (
            self.anchor_logits(
                embedding
            )
        )

        if (
            len(anchor_logits)
            != len(labels)
        ):
            raise ValueError(
                "embedding与labels长度不一致"
            )

        per_point_loss = (
            F.cross_entropy(
                anchor_logits,
                labels,
                ignore_index=(
                    self.ignore_index
                ),
                reduction="none",
            )
        )

        valid_mask = (
            labels
            != self.ignore_index
        )

        if not torch.any(
            valid_mask
        ):
            return (
                anchor_logits.sum()
                * 0.0
            )

        valid_loss = per_point_loss[
            valid_mask
        ]

        if point_weight is not None:
            point_weight = (
                point_weight.reshape(
                    -1
                )
                .float()
            )

            if (
                len(point_weight)
                != len(labels)
            ):
                raise ValueError(
                    "point_weight与labels长度不一致"
                )

            valid_weight = (
                point_weight[
                    valid_mask
                ]
            )

            valid_weight = (
                valid_weight
                / valid_weight.mean()
                .clamp_min(1e-6)
            )

            valid_loss = (
                valid_loss
                * valid_weight
            )

        return valid_loss.mean()

    def compute_dual_view_anchor_losses(
        self,
        unlabeled_dict,
    ):
        if not self.anchors_ready():
            raise RuntimeError(
                "计算双视图损失前必须先建立"
                "两个类别的有效Anchor"
            )

        view1, view2 = (
            self.build_dual_views(
                unlabeled_dict
            )
        )

        (
            feature1,
            embedding1,
            seg_logits1,
        ) = self.encode(
            view1
        )

        (
            feature2,
            embedding2,
            seg_logits2,
        ) = self.encode(
            view2
        )

        branch1 = (
            self.generate_branch_pseudo_labels(
                seg_logits1
            )
        )

        branch2 = (
            self.generate_branch_pseudo_labels(
                seg_logits2
            )
        )

        consensus = (
            self.generate_consensus_pseudo_labels(
                seg_logits1,
                seg_logits2,
            )
        )

        # 分支内：两个分支均使用一致性伪标签对齐类别Anchor。
        intra_loss1 = (
            self.point_to_anchor_loss(
                embedding1,
                consensus[
                    "pseudo_label"
                ],
            )
        )

        intra_loss2 = (
            self.point_to_anchor_loss(
                embedding2,
                consensus[
                    "pseudo_label"
                ],
            )
        )

        intra_loss = (
            intra_loss1
            + intra_loss2
        ) * 0.5

        # 跨分支：View 1由View 2伪标签监督，
        # View 2由View 1伪标签监督。
        cross_loss1 = (
            self.point_to_anchor_loss(
                embedding1,
                branch2[
                    "pseudo_label"
                ],
            )
        )

        cross_loss2 = (
            self.point_to_anchor_loss(
                embedding2,
                branch1[
                    "pseudo_label"
                ],
            )
        )

        cross_loss = (
            cross_loss1
            + cross_loss2
        ) * 0.5

        total_points = max(
            int(
                seg_logits1.shape[0]
            ),
            1,
        )

        consensus_valid_count = int(
            consensus[
                "valid_mask"
            ].sum().item()
        )

        branch1_valid_count = int(
            branch1[
                "valid_mask"
            ].sum().item()
        )

        branch2_valid_count = int(
            branch2[
                "valid_mask"
            ].sum().item()
        )

        agreement_count = int(
            consensus[
                "agreement_mask"
            ].sum().item()
        )

        return {
            "intra_loss": intra_loss,
            "cross_loss": cross_loss,
            "intra_loss_view1": (
                intra_loss1
            ),
            "intra_loss_view2": (
                intra_loss2
            ),
            "cross_loss_view1": (
                cross_loss1
            ),
            "cross_loss_view2": (
                cross_loss2
            ),
            "feature1": feature1,
            "feature2": feature2,
            "embedding1": embedding1,
            "embedding2": embedding2,
            "seg_logits1": seg_logits1,
            "seg_logits2": seg_logits2,
            "view1_coord": (
                view1["coord"]
            ),
            "view2_coord": (
                view2["coord"]
            ),
            "consensus_pseudo_label": (
                consensus[
                    "pseudo_label"
                ]
            ),
            "consensus_valid_count": (
                consensus_valid_count
            ),
            "consensus_valid_ratio": (
                consensus_valid_count
                / total_points
            ),
            "branch1_valid_count": (
                branch1_valid_count
            ),
            "branch2_valid_count": (
                branch2_valid_count
            ),
            "agreement_count": (
                agreement_count
            ),
            "agreement_ratio": (
                agreement_count
                / total_points
            ),
        }