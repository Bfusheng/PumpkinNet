"""
EMA Teacher DDSemi + CGAF V2.

CGAF is attached to the complete supervised segmentor and
is applied after final decoded feature restoration and before
seg_head/projector for both Student and EMA Teacher.
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch
import torch.nn.functional as F

from pointcept.models.utils.structure import Point

from .builder import MODELS
from .pumpkin_cgaf_v2 import (
    PumpkinCGAFV2,
)
from .pumpkin_ddsemi_ema_teacher_v2 import (
    PumpkinDDSemiEMATeacherSegmentorV2,
)


@MODELS.register_module(
    "PumpkinDDSemiEMATeacherCGAFSegmentorV2"
)
class PumpkinDDSemiEMATeacherCGAFSegmentorV2(
    PumpkinDDSemiEMATeacherSegmentorV2
):
    evaluation_branch = "student"
    pseudo_label_branch = "ema_teacher"
    cgaf_insertion_position = (
        "final_decoded_feature_before_seg_head"
    )

    def __init__(
        self,
        *args,
        cgaf_cfg=None,
        **kwargs,
    ):
        super().__init__(
            *args,
            **kwargs,
        )

        if cgaf_cfg is None:
            raise ValueError(
                "CGAF V2模型必须提供cgaf_cfg"
            )

        cgaf_cfg = dict(
            cgaf_cfg
        )

        self.causal_loss_weight = float(
            cgaf_cfg.pop(
                "causal_loss_weight",
                0.01,
            )
        )

        if self.causal_loss_weight < 0:
            raise ValueError(
                "causal_loss_weight不能小于0"
            )

        self.student.cgaf_v2 = (
            PumpkinCGAFV2(
                feature_channels=(
                    self.feature_dim
                ),
                **cgaf_cfg,
            )
        )

        self.teacher_student.cgaf_v2 = (
            copy.deepcopy(
                self.student.cgaf_v2
            )
        )

        self.register_buffer(
            "last_causal_labeled",
            torch.zeros(
                (),
                dtype=torch.float32,
            ),
            persistent=False,
        )

        self.register_buffer(
            "last_causal_unlabeled_branch1",
            torch.zeros(
                (),
                dtype=torch.float32,
            ),
            persistent=False,
        )

        self.register_buffer(
            "last_causal_unlabeled_branch2",
            torch.zeros(
                (),
                dtype=torch.float32,
            ),
            persistent=False,
        )

        self.register_buffer(
            "last_causal_weighted_labeled",
            torch.zeros(
                (),
                dtype=torch.float32,
            ),
            persistent=False,
        )

        self.register_buffer(
            "last_causal_weighted_unlabeled_branch1",
            torch.zeros(
                (),
                dtype=torch.float32,
            ),
            persistent=False,
        )

        self.register_buffer(
            "last_causal_weighted_unlabeled_branch2",
            torch.zeros(
                (),
                dtype=torch.float32,
            ),
            persistent=False,
        )

        self._last_causal_loss = None
        self._unlabeled_branch_counter = 0

        # The parent froze the Teacher before CGAF was attached.
        # Freeze again so the newly attached Teacher CGAF is included.
        self._freeze_teacher()

    @staticmethod
    def _js_divergence(
        logits_a: torch.Tensor,
        logits_b: torch.Tensor,
    ) -> torch.Tensor:
        log_probability_a = (
            F.log_softmax(
                logits_a.float(),
                dim=1,
            )
        )

        log_probability_b = (
            F.log_softmax(
                logits_b.float(),
                dim=1,
            )
        )

        probability_a = (
            log_probability_a.exp()
        )

        probability_b = (
            log_probability_b.exp()
        )

        mixture_probability = (
            0.5
            * (
                probability_a
                + probability_b
            )
        )

        log_mixture = torch.log(
            mixture_probability.clamp_min(
                1.0e-8
            )
        )

        kl_a = (
            probability_a
            * (
                log_probability_a
                - log_mixture
            )
        ).sum(
            dim=1
        )

        kl_b = (
            probability_b
            * (
                log_probability_b
                - log_mixture
            )
        ).sum(
            dim=1
        )

        result = (
            0.5
            * (
                kl_a + kl_b
            )
        ).mean()

        if not torch.isfinite(
            result
        ):
            raise RuntimeError(
                "CGAF JS loss包含NaN或Inf"
            )

        return result

    def _encode_student_cgaf(
        self,
        input_dict,
    ):
        original_feature = (
            self.extract_feature(
                input_dict
            )
        )

        cgaf_output = (
            self.student.cgaf_v2(
                feature=original_feature,
                coord=input_dict["coord"],
                offset=input_dict["offset"],
                compute_counterfactual=(
                    self.training
                    and self.causal_loss_weight
                    > 0.0
                    and self.student.cgaf_v2
                    .causal_enabled
                ),
            )
        )

        feature = cgaf_output[
            "feature"
        ]

        seg_logits = (
            self.student.seg_head(
                feature
            )
        )

        embedding = F.normalize(
            self.projector(
                feature.float()
            ),
            p=2,
            dim=1,
            eps=1.0e-12,
        )

        factual_aux_feature = (
            cgaf_output[
                "factual_aux_feature"
            ]
        )

        counterfactual_aux_feature = (
            cgaf_output[
                "counterfactual_aux_feature"
            ]
        )

        if (
            factual_aux_feature
            is not None
            and counterfactual_aux_feature
            is not None
        ):
            factual_logits = (
                self.student.seg_head(
                    factual_aux_feature
                )
            )

            counterfactual_logits = (
                self.student.seg_head(
                    counterfactual_aux_feature
                )
            )

            causal_loss = (
                self._js_divergence(
                    factual_logits,
                    counterfactual_logits,
                )
            )
        else:
            causal_loss = (
                seg_logits.float().sum()
                * 0.0
            )

        self._last_causal_loss = (
            causal_loss
        )

        if not torch.isfinite(
            seg_logits
        ).all():
            raise RuntimeError(
                "Student seg_logits包含NaN或Inf"
            )

        if not torch.isfinite(
            embedding
        ).all():
            raise RuntimeError(
                "Student embedding包含NaN或Inf"
            )

        return (
            feature,
            embedding,
            seg_logits,
        )

    def encode(
        self,
        input_dict,
    ):
        return self._encode_student_cgaf(
            input_dict
        )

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

        original_feature = (
            self._restore_point_feature(
                backbone_output
            )
        )

        if original_feature.ndim != 2:
            raise RuntimeError(
                "Teacher点特征必须为二维"
            )

        if (
            original_feature.shape[1]
            != self.feature_dim
        ):
            raise RuntimeError(
                "Teacher点特征维度错误："
                f"{original_feature.shape[1]}"
                f" != {self.feature_dim}"
            )

        cgaf_output = (
            self.teacher_student.cgaf_v2(
                feature=original_feature,
                coord=input_dict["coord"],
                offset=input_dict["offset"],
                compute_counterfactual=False,
            )
        )

        feature = cgaf_output[
            "feature"
        ]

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
            eps=1.0e-12,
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

    def load_supervised_checkpoint(
        self,
        checkpoint_path,
        strict=True,
    ):
        checkpoint_path = Path(
            checkpoint_path
        )

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                "监督初始化不存在："
                f"{checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        state_dict = (
            self._extract_checkpoint_state(
                checkpoint
            )
        )

        load_result = (
            self.student.load_state_dict(
                state_dict,
                strict=False,
            )
        )

        allowed_missing_prefixes = (
            "backbone.embedding.local_enhancer.",
            "cgaf_v2.",
        )

        missing_keys = list(
            load_result.missing_keys
        )

        unexpected_keys = list(
            load_result.unexpected_keys
        )

        bad_missing_keys = [
            key
            for key in missing_keys
            if not key.startswith(
                allowed_missing_prefixes
            )
        ]

        if bool(strict) and (
            bad_missing_keys
            or unexpected_keys
        ):
            raise RuntimeError(
                "CGAF V2初始化兼容审计失败："
                f"bad_missing={bad_missing_keys}, "
                f"unexpected={unexpected_keys}"
            )

        print(
            "[CGAF V2 checkpoint compatibility] "
            f"allowed_missing_count={len(missing_keys)}, "
            f"bad_missing_count={len(bad_missing_keys)}, "
            f"unexpected_count={len(unexpected_keys)}"
        )

        return {
            "checkpoint_epoch": (
                checkpoint.get(
                    "epoch"
                )
                if isinstance(
                    checkpoint,
                    dict,
                )
                else None
            ),
            "best_metric_value": (
                checkpoint.get(
                    "best_metric_value"
                )
                if isinstance(
                    checkpoint,
                    dict,
                )
                else None
            ),
            "load_message": (
                load_result
            ),
        }

    def compute_labeled_training_loss(
        self,
        labeled_dict,
        labeled_anchor_weight=0.1,
        update_memory=True,
        refresh_anchor=True,
        max_samples_per_class=None,
    ):
        self._unlabeled_branch_counter = 0

        output = super().compute_labeled_training_loss(
            labeled_dict=labeled_dict,
            labeled_anchor_weight=(
                labeled_anchor_weight
            ),
            update_memory=update_memory,
            refresh_anchor=refresh_anchor,
            max_samples_per_class=(
                max_samples_per_class
            ),
        )

        causal_loss = (
            self._last_causal_loss
        )

        if causal_loss is None:
            causal_loss = (
                output["loss"]
                * 0.0
            )

        weighted_loss = (
            self.causal_loss_weight
            * causal_loss
        )

        output["loss"] = (
            output["loss"]
            + weighted_loss
        )

        output[
            "causal_consistency_loss"
        ] = causal_loss

        output[
            "causal_weighted_loss"
        ] = weighted_loss

        self.last_causal_labeled.copy_(
            causal_loss.detach().float()
        )

        self.last_causal_weighted_labeled.copy_(
            weighted_loss.detach().float()
        )

        return output

    def compute_unlabeled_branch_training_loss(
        self,
        view,
        consensus_labels,
        opposite_branch_labels,
        point_weight,
        intra_loss_weight=1.0,
        cross_loss_weight=1.0,
    ):
        output = (
            super()
            .compute_unlabeled_branch_training_loss(
                view=view,
                consensus_labels=(
                    consensus_labels
                ),
                opposite_branch_labels=(
                    opposite_branch_labels
                ),
                point_weight=point_weight,
                intra_loss_weight=(
                    intra_loss_weight
                ),
                cross_loss_weight=(
                    cross_loss_weight
                ),
            )
        )

        causal_loss = (
            self._last_causal_loss
        )

        if causal_loss is None:
            causal_loss = (
                output["loss"]
                * 0.0
            )

        weighted_loss = (
            self.causal_loss_weight
            * causal_loss
        )

        output["loss"] = (
            output["loss"]
            + weighted_loss
        )

        output[
            "causal_consistency_loss"
        ] = causal_loss

        output[
            "causal_weighted_loss"
        ] = weighted_loss

        if (
            self._unlabeled_branch_counter
            == 0
        ):
            self.last_causal_unlabeled_branch1.copy_(
                causal_loss.detach().float()
            )

            self.last_causal_weighted_unlabeled_branch1.copy_(
                weighted_loss.detach().float()
            )
        else:
            self.last_causal_unlabeled_branch2.copy_(
                causal_loss.detach().float()
            )

            self.last_causal_weighted_unlabeled_branch2.copy_(
                weighted_loss.detach().float()
            )

        self._unlabeled_branch_counter = (
            self._unlabeled_branch_counter
            + 1
        ) % 2

        return output
