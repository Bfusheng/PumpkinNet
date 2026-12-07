"""
EMA Teacher-guided Pumpkin DDSemi V2.

Protocol:
1. Student remains the only trainable network.
2. EMA Teacher generates unlabeled pseudo targets.
3. EMA Teacher remains frozen and in eval mode.
4. Validation and test forward use Student.
5. Teacher validation behavior remains preserved in V1.
"""

from __future__ import annotations

from .builder import MODELS
from .pumpkin_ddsemi_ema_teacher_v1 import (
    PumpkinDDSemiEMATeacherSegmentorV1,
)
from .pumpkin_ddsemi_train_step_v2 import (
    PumpkinDDSemiTrainStepSegmentorV2,
)


@MODELS.register_module(
    "PumpkinDDSemiEMATeacherSegmentorV2"
)
class PumpkinDDSemiEMATeacherSegmentorV2(
    PumpkinDDSemiEMATeacherSegmentorV1
):
    """
    EMA Teacher training with Student validation.

    Training:
        Uses the complete V1 training path. The EMA Teacher
        generates pseudo labels and the Student is optimized.

    Validation/test:
        Bypasses the V1 Teacher inference branch and directly
        invokes the original Student forward implementation.
    """

    evaluation_branch = "student"
    pseudo_label_branch = "ema_teacher"

    def forward(
        self,
        input_dict,
        update_memory=False,
        return_embedding=False,
    ):
        if not self.training:
            # Explicitly bypass V1.forward(), because V1 uses
            # forward_teacher() during validation and testing.
            return (
                PumpkinDDSemiTrainStepSegmentorV2.forward(
                    self,
                    input_dict,
                    update_memory=update_memory,
                    return_embedding=return_embedding,
                )
            )

        # Preserve the full V1 training path unchanged.
        return super().forward(
            input_dict,
            update_memory=update_memory,
            return_embedding=return_embedding,
        )
