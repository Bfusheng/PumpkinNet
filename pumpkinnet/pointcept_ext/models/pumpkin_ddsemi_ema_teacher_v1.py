"""
EMA Teacher-guided Pumpkin DDSemi V1.

Differences from PumpkinDDSemiTrainStepSegmentorV2:
1. Student remains the only trainable network.
2. An EMA Teacher generates all unlabeled pseudo targets.
3. Teacher and Student share the GT-derived DDSemi memory bank and anchors.
4. Evaluation forward uses the EMA Teacher.
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from pointcept.models.utils.structure import Point
from pointcept.utils.pumpkin_pseudo_diagnostics import pseudo_counts

from .builder import MODELS
from .pumpkin_ddsemi_train_step_v2 import (
    PumpkinDDSemiTrainStepSegmentorV2,
)


@MODELS.register_module(
    "PumpkinDDSemiEMATeacherSegmentorV1"
)
class PumpkinDDSemiEMATeacherSegmentorV1(
    PumpkinDDSemiTrainStepSegmentorV2
):
    def __init__(
        self,
        *args,
        ema_decay_max=0.999,
        **kwargs,
    ):
        super().__init__(
            *args,
            **kwargs,
        )

        self.ema_decay_max = float(
            ema_decay_max
        )

        if not (
            0.0
            <= self.ema_decay_max
            < 1.0
        ):
            raise ValueError(
                "ema_decay_max必须位于[0, 1)"
            )

        # Teacher includes both the complete supervised
        # segmentor and the DDSemi projection head.
        self.teacher_student = copy.deepcopy(
            self.student
        )

        self.teacher_projector = copy.deepcopy(
            self.projector
        )

        self.register_buffer(
            "ema_updates",
            torch.zeros(
                (),
                dtype=torch.long,
            ),
        )

        self.register_buffer(
            "last_ema_decay",
            torch.zeros(
                (),
                dtype=torch.float32,
            ),
        )

        self._freeze_teacher()

    def _freeze_teacher(self):
        self.teacher_student.requires_grad_(
            False
        )

        self.teacher_projector.requires_grad_(
            False
        )

        self.teacher_student.eval()
        self.teacher_projector.eval()

    def train(
        self,
        mode=True,
    ):
        # Student follows the requested mode.
        super().train(mode)

        # Teacher must remain in eval mode even when
        # trainer.model.train() recursively toggles children.
        self.teacher_student.eval()
        self.teacher_projector.eval()

        return self

    @staticmethod
    def _require_same_keys(
        source,
        target,
        object_name,
    ):
        source_keys = list(
            source.keys()
        )

        target_keys = list(
            target.keys()
        )

        if source_keys != target_keys:
            raise RuntimeError(
                f"{object_name}键不一致："
                f"source_only="
                f"{sorted(set(source_keys) - set(target_keys))}, "
                f"target_only="
                f"{sorted(set(target_keys) - set(source_keys))}"
            )

    @torch.no_grad()
    def initialize_teacher_from_student(
        self,
        reset_ema=True,
    ):
        self.teacher_student.load_state_dict(
            self.student.state_dict(),
            strict=True,
        )

        self.teacher_projector.load_state_dict(
            self.projector.state_dict(),
            strict=True,
        )

        if reset_ema:
            self.ema_updates.zero_()
            self.last_ema_decay.zero_()

        self._freeze_teacher()

        # Exact initialization audit.
        for name, student_value in (
            self.student.state_dict().items()
        ):
            teacher_value = (
                self.teacher_student.state_dict()[
                    name
                ]
            )

            if not torch.equal(
                student_value,
                teacher_value,
            ):
                raise RuntimeError(
                    "Teacher初始化不一致："
                    f"{name}"
                )

        for name, student_value in (
            self.projector.state_dict().items()
        ):
            teacher_value = (
                self.teacher_projector.state_dict()[
                    name
                ]
            )

            if not torch.equal(
                student_value,
                teacher_value,
            ):
                raise RuntimeError(
                    "Teacher projector初始化不一致："
                    f"{name}"
                )

    @torch.no_grad()
    def update_teacher_ema(
        self,
        decay_max=None,
    ):
        if decay_max is None:
            decay_max = self.ema_decay_max

        decay_max = float(
            decay_max
        )

        update_index = int(
            self.ema_updates.item()
        )

        # Zero-based schedule:
        # first successful update uses decay=0,
        # then gradually approaches decay_max.
        decay = min(
            1.0
            - 1.0
            / float(
                update_index + 1
            ),
            decay_max,
        )

        student_parameters = dict(
            self.student.named_parameters()
        )

        teacher_parameters = dict(
            self.teacher_student.named_parameters()
        )

        self._require_same_keys(
            student_parameters,
            teacher_parameters,
            "Teacher/Student parameters",
        )

        for name, student_parameter in (
            student_parameters.items()
        ):
            teacher_parameter = (
                teacher_parameters[name]
            )

            teacher_parameter.mul_(
                decay
            ).add_(
                student_parameter.detach(),
                alpha=1.0 - decay,
            )

        student_projector_parameters = dict(
            self.projector.named_parameters()
        )

        teacher_projector_parameters = dict(
            self.teacher_projector.named_parameters()
        )

        self._require_same_keys(
            student_projector_parameters,
            teacher_projector_parameters,
            "Teacher/Student projector parameters",
        )

        for name, student_parameter in (
            student_projector_parameters.items()
        ):
            teacher_parameter = (
                teacher_projector_parameters[
                    name
                ]
            )

            teacher_parameter.mul_(
                decay
            ).add_(
                student_parameter.detach(),
                alpha=1.0 - decay,
            )

        # Registered buffers such as normalization
        # statistics are copied directly, never averaged.
        student_buffers = dict(
            self.student.named_buffers()
        )

        teacher_buffers = dict(
            self.teacher_student.named_buffers()
        )

        self._require_same_keys(
            student_buffers,
            teacher_buffers,
            "Teacher/Student buffers",
        )

        for name, student_buffer in (
            student_buffers.items()
        ):
            teacher_buffers[name].copy_(
                student_buffer
            )

        student_projector_buffers = dict(
            self.projector.named_buffers()
        )

        teacher_projector_buffers = dict(
            self.teacher_projector.named_buffers()
        )

        self._require_same_keys(
            student_projector_buffers,
            teacher_projector_buffers,
            "Teacher/Student projector buffers",
        )

        for name, student_buffer in (
            student_projector_buffers.items()
        ):
            teacher_projector_buffers[
                name
            ].copy_(
                student_buffer
            )

        self.ema_updates.add_(1)

        self.last_ema_decay.fill_(
            decay
        )

        self._freeze_teacher()

        return float(decay)

    def teacher_encode(
        self,
        input_dict,
    ):
        point = Point(
            input_dict
        )

        backbone_output = (
            self.teacher_student.backbone(
                point
            )
        )

        feature = (
            self._restore_point_feature(
                backbone_output
            )
        )

        if feature.ndim != 2:
            raise RuntimeError(
                "Teacher点特征必须为二维张量："
                f"{feature.shape}"
            )

        if (
            feature.shape[1]
            != self.feature_dim
        ):
            raise RuntimeError(
                "Teacher点特征维度错误："
                f"{feature.shape[1]}"
                f" != {self.feature_dim}"
            )

        seg_logits = (
            self.teacher_student.seg_head(
                feature
            )
        )

        embedding = F.normalize(
            self.teacher_projector(
                feature.float()
            ),
            p=2,
            dim=1,
            eps=1e-12,
        )

        if not torch.isfinite(
            seg_logits
        ).all():
            raise RuntimeError(
                "Teacher seg_logits包含NaN或Inf"
            )

        if not torch.isfinite(
            embedding
        ).all():
            raise RuntimeError(
                "Teacher embedding包含NaN或Inf"
            )

        return (
            feature,
            embedding,
            seg_logits,
        )

    @torch.no_grad()
    def prepare_unlabeled_training_targets(
        self,
        unlabeled_dict,
    ):
        """
        Generate all pseudo labels with the EMA Teacher.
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
        ) = self.teacher_encode(
            view1
        )

        (
            feature2,
            embedding2,
            seg_logits2,
        ) = self.teacher_encode(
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
            "pseudo_source": "ema_teacher",
        }

        # Diagnostics only: no label/loss/threshold changes and no RNG consumption.
        self.last_pseudo_counts = pseudo_counts(branch1, branch2, consensus)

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

    def forward_teacher(
        self,
        input_dict,
        return_embedding=False,
    ):
        (
            feature,
            embedding,
            seg_logits,
        ) = self.teacher_encode(
            input_dict
        )

        output = {
            "seg_logits": seg_logits,
        }

        if "segment" in input_dict:
            supervised_loss = (
                self.teacher_student.criteria(
                    seg_logits,
                    input_dict[
                        "segment"
                    ],
                )
            )

            output["loss"] = supervised_loss
            output[
                "supervised_loss"
            ] = supervised_loss

        if return_embedding:
            output["feature"] = feature
            output["embedding"] = embedding

        return output

    def forward(
        self,
        input_dict,
        update_memory=False,
        return_embedding=False,
    ):
        # Normal validation/test inference uses Teacher.
        if not self.training:
            return self.forward_teacher(
                input_dict,
                return_embedding=(
                    return_embedding
                ),
            )

        # Training-specific direct forward remains Student.
        return super().forward(
            input_dict,
            update_memory=update_memory,
            return_embedding=return_embedding,
        )
