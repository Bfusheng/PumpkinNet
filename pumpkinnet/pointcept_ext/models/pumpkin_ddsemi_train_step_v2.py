"""
Memory-efficient train-step interface for Pumpkin DDSemi v2.

Main purposes:
1. Class-balanced point-to-anchor loss.
2. Labeled GT anchor loss for training the random projection head.
3. No-gradient target generation for two unlabeled views.
4. Sequential branch forward/backward to avoid retaining two SpUNet graphs.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .builder import MODELS
from .pumpkin_ddsemi_hardness_v2 import (
    PumpkinDDSemiHardnessSegmentorV2,
)


@MODELS.register_module(
    "PumpkinDDSemiTrainStepSegmentorV2"
)
class PumpkinDDSemiTrainStepSegmentorV2(
    PumpkinDDSemiHardnessSegmentorV2
):
    def balanced_point_to_anchor_loss(
        self,
        embedding,
        labels,
        point_weight=None,
    ):
        """
        Calculate one mean loss for each valid class and then average classes.

        This prevents the non-stem majority from overwhelming the stem class.
        """

        labels = labels.reshape(-1).long()

        anchor_logits = self.anchor_logits(
            embedding
        )

        if len(anchor_logits) != len(labels):
            raise ValueError(
                "embedding与labels长度不一致"
            )

        per_point_loss = F.cross_entropy(
            anchor_logits,
            labels,
            ignore_index=self.ignore_index,
            reduction="none",
        )

        if point_weight is not None:
            point_weight = (
                point_weight.reshape(-1)
                .float()
            )

            if len(point_weight) != len(labels):
                raise ValueError(
                    "point_weight与labels长度不一致"
                )

            if not torch.isfinite(
                point_weight
            ).all():
                raise RuntimeError(
                    "point_weight包含NaN或Inf"
                )

        class_losses = []
        class_counts = {}

        for class_index in range(
            self.num_classes
        ):
            class_mask = (
                labels == class_index
            )

            class_count = int(
                class_mask.sum().item()
            )

            class_counts[
                class_index
            ] = class_count

            if class_count == 0:
                continue

            class_loss = per_point_loss[
                class_mask
            ]

            if point_weight is None:
                class_loss = class_loss.mean()
            else:
                class_weight = (
                    point_weight[
                        class_mask
                    ]
                )

                class_loss = (
                    (
                        class_loss
                        * class_weight
                    ).sum()
                    / class_weight.sum()
                    .clamp_min(1e-6)
                )

            class_losses.append(
                class_loss
            )

        if not class_losses:
            zero_loss = (
                anchor_logits.sum()
                * 0.0
            )

            return (
                zero_loss,
                class_counts,
            )

        loss = torch.stack(
            class_losses
        ).mean()

        return (
            loss,
            class_counts,
        )

    def compute_labeled_training_loss(
        self,
        labeled_dict,
        labeled_anchor_weight=0.1,
        update_memory=True,
        refresh_anchor=True,
        max_samples_per_class=None,
    ):
        """
        Supervised segmentation loss plus a GT point-to-anchor loss.

        The memory update uses detached embeddings, while the labeled anchor
        loss propagates gradients into the projection head and backbone.
        """

        (
            feature,
            embedding,
            seg_logits,
        ) = self.encode(
            labeled_dict
        )

        supervised_loss = (
            self.student.criteria(
                seg_logits,
                labeled_dict["segment"],
            )
        )

        inserted = {
            class_index: 0
            for class_index in range(
                self.num_classes
            )
        }

        anchor_statistics = None

        if update_memory:
            inserted = (
                self.update_memory_bank(
                    embedding,
                    labeled_dict[
                        "segment"
                    ],
                    max_samples_per_class=(
                        max_samples_per_class
                    ),
                )
            )

            if (
                refresh_anchor
                or not self.anchors_ready()
            ):
                anchor_statistics = (
                    self.refresh_anchors()
                )

        if self.anchors_ready():
            (
                labeled_anchor_loss,
                labeled_class_counts,
            ) = (
                self.balanced_point_to_anchor_loss(
                    embedding,
                    labeled_dict[
                        "segment"
                    ],
                )
            )
        else:
            labeled_anchor_loss = (
                supervised_loss
                * 0.0
            )

            labeled_class_counts = {
                class_index: 0
                for class_index in range(
                    self.num_classes
                )
            }

        total_loss = (
            supervised_loss
            + float(
                labeled_anchor_weight
            )
            * labeled_anchor_loss
        )

        return {
            "loss": total_loss,
            "supervised_loss": (
                supervised_loss
            ),
            "labeled_anchor_loss": (
                labeled_anchor_loss
            ),
            "labeled_class_counts": (
                labeled_class_counts
            ),
            "memory_inserted": inserted,
            "anchor_statistics": (
                anchor_statistics
            ),
            "feature": feature,
            "embedding": embedding,
            "seg_logits": seg_logits,
        }

    @torch.no_grad()
    def prepare_unlabeled_training_targets(
        self,
        unlabeled_dict,
    ):
        """
        Generate detached pseudo targets and hardness weights.

        This method should be called with the model temporarily in eval mode
        so the no-gradient target passes do not update BatchNorm statistics.
        """

        if not self.anchors_ready():
            raise RuntimeError(
                "无标签训练前类别Anchor尚未准备完成"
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

        consensus_labels = (
            consensus[
                "pseudo_label"
            ].detach()
        )

        branch1_labels = (
            branch1[
                "pseudo_label"
            ].detach()
        )

        branch2_labels = (
            branch2[
                "pseudo_label"
            ].detach()
        )

        weight_result1 = (
            self.build_dual_space_weight(
                coord=view1["coord"],
                offset=view1["offset"],
                embedding=embedding1,
                labels=consensus_labels,
            )
        )

        weight_result2 = (
            self.build_dual_space_weight(
                coord=view2["coord"],
                offset=view2["offset"],
                embedding=embedding2,
                labels=consensus_labels,
            )
        )

        total_points = max(
            int(
                len(consensus_labels)
            ),
            1,
        )

        consensus_valid_count = int(
            consensus[
                "valid_mask"
            ].sum().item()
        )

        agreement_count = int(
            consensus[
                "agreement_mask"
            ].sum().item()
        )

        pseudo_class_counts = {
            class_index: int(
                (
                    consensus_labels
                    == class_index
                ).sum().item()
            )
            for class_index in range(
                self.num_classes
            )
        }

        statistics = {
            "total_points": total_points,
            "consensus_valid_count": (
                consensus_valid_count
            ),
            "consensus_valid_ratio": (
                consensus_valid_count
                / total_points
            ),
            "agreement_count": (
                agreement_count
            ),
            "agreement_ratio": (
                agreement_count
                / total_points
            ),
            "pseudo_class_counts": (
                pseudo_class_counts
            ),
            "weight_view1": (
                self._masked_statistics(
                    weight_result1[
                        "point_weight"
                    ],
                    weight_result1[
                        "valid_mask"
                    ],
                )
            ),
            "weight_view2": (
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

        # The first branch is supervised by:
        # - consensus labels for intra-branch loss;
        # - branch-2 labels for cross-branch loss.

        # The second branch uses the reverse pairing.
        result = {
            "view1": view1,
            "view2": view2,
            "consensus_labels": (
                consensus_labels
            ),
            "branch1_labels": (
                branch1_labels
            ),
            "branch2_labels": (
                branch2_labels
            ),
            "weight_view1": (
                weight_result1[
                    "point_weight"
                ].detach()
            ),
            "weight_view2": (
                weight_result2[
                    "point_weight"
                ].detach()
            ),
            "statistics": statistics,
        }

        del feature1
        del feature2
        del embedding1
        del embedding2
        del seg_logits1
        del seg_logits2
        del branch1
        del branch2
        del consensus
        del weight_result1
        del weight_result2

        return result

    def compute_unlabeled_branch_training_loss(
        self,
        view,
        consensus_labels,
        opposite_branch_labels,
        point_weight,
        intra_loss_weight=1.0,
        cross_loss_weight=1.0,
    ):
        """
        Compute one branch only.

        The trainer calls this method twice and performs backward after each
        call, so only one SpUNet gradient graph is held in memory at a time.
        """

        (
            feature,
            embedding,
            seg_logits,
        ) = self.encode(
            view
        )

        (
            intra_loss,
            intra_class_counts,
        ) = (
            self.balanced_point_to_anchor_loss(
                embedding,
                consensus_labels,
                point_weight=point_weight,
            )
        )

        (
            cross_loss,
            cross_class_counts,
        ) = (
            self.balanced_point_to_anchor_loss(
                embedding,
                opposite_branch_labels,
                point_weight=None,
            )
        )

        total_loss = (
            float(intra_loss_weight)
            * intra_loss
            + float(cross_loss_weight)
            * cross_loss
        )

        return {
            "loss": total_loss,
            "intra_loss": intra_loss,
            "cross_loss": cross_loss,
            "intra_class_counts": (
                intra_class_counts
            ),
            "cross_class_counts": (
                cross_class_counts
            ),
            "feature": feature,
            "embedding": embedding,
            "seg_logits": seg_logits,
        }
