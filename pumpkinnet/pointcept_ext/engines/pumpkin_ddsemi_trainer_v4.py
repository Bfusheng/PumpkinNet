"""
Pumpkin DDSemi Trainer V4.

Adds one EMA Teacher update after each successful Student optimizer step.
The underlying labeled/unlabeled data flow and losses remain identical to
PumpkinDDSemiTrainerV3.
"""

from __future__ import annotations

from .train import TRAINERS
from .pumpkin_ddsemi_trainer_v3 import (
    PumpkinDDSemiTrainerV3,
)


@TRAINERS.register_module(
    "PumpkinDDSemiTrainerV4"
)
class PumpkinDDSemiTrainerV4(
    PumpkinDDSemiTrainerV3
):
    def build_model(self):
        model = super().build_model()

        raw_model = (
            model.module
            if hasattr(
                model,
                "module",
            )
            else model
        )

        if not hasattr(
            raw_model,
            "initialize_teacher_from_student",
        ):
            raise AttributeError(
                "V4模型缺少"
                "initialize_teacher_from_student"
            )

        # Parent build_model has already loaded
        # semi_supervised.initial_weight into Student.
        raw_model.initialize_teacher_from_student(
            reset_ema=True
        )

        self.logger.info(
            "EMA Teacher initialized exactly "
            "from the supervised Student."
        )

        return model

    def __init__(
        self,
        *args,
        **kwargs,
    ):
        super().__init__(
            *args,
            **kwargs,
        )

        raw_model = self._raw_model()

        if not hasattr(
            raw_model,
            "teacher_student",
        ):
            raise AttributeError(
                "V4模型缺少teacher_student"
            )

        if not hasattr(
            raw_model,
            "teacher_projector",
        ):
            raise AttributeError(
                "V4模型缺少teacher_projector"
            )

        # Explicitly remove frozen Teacher tensors from
        # optimizer parameter lists.
        teacher_parameter_ids = {
            id(parameter)
            for parameter in (
                list(
                    raw_model.teacher_student.parameters()
                )
                + list(
                    raw_model.teacher_projector.parameters()
                )
            )
        }

        parameter_count_before = sum(
            len(group["params"])
            for group in self.optimizer.param_groups
        )

        for group in (
            self.optimizer.param_groups
        ):
            group["params"] = [
                parameter
                for parameter in group["params"]
                if id(parameter)
                not in teacher_parameter_ids
            ]

        parameter_count_after = sum(
            len(group["params"])
            for group in self.optimizer.param_groups
        )

        remaining_teacher_ids = {
            id(parameter)
            for group in self.optimizer.param_groups
            for parameter in group["params"]
        } & teacher_parameter_ids

        if remaining_teacher_ids:
            raise RuntimeError(
                "Teacher参数仍存在于optimizer中"
            )

        if any(
            parameter.requires_grad
            for parameter in (
                list(
                    raw_model.teacher_student.parameters()
                )
                + list(
                    raw_model.teacher_projector.parameters()
                )
            )
        ):
            raise RuntimeError(
                "Teacher参数未完全冻结"
            )

        self.logger.info(
            "DDSemi V4 optimizer audit: "
            f"parameters before={parameter_count_before}, "
            f"after={parameter_count_after}, "
            "teacher parameters excluded."
        )

    def run_step(self):
        # Parent V3/V2 performs:
        # backward -> optimizer.step -> scheduler.step.
        super().run_step()

        raw_model = self._raw_model()

        decay = (
            raw_model.update_teacher_ema()
        )

        self.storage.put_scalar(
            "ema_decay",
            decay,
        )

        self.storage.put_scalar(
            "ema_updates",
            int(
                raw_model.ema_updates.item()
            ),
        )

        global_step = (
            self._global_train_step()
        )

        if (
            global_step < 3
            or (
                global_step + 1
            ) % 50
            == 0
        ):
            self.logger.info(
                "EMA Teacher update: "
                f"global_step={global_step}, "
                f"ema_updates="
                f"{int(raw_model.ema_updates.item())}, "
                f"decay={decay:.9f}."
            )
