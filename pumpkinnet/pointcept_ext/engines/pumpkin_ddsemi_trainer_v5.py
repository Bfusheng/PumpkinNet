"""
Pumpkin DDSemi Trainer V5.

Training, backward, optimizer, scheduler and EMA behavior are inherited
unchanged from V4. V5 only exposes CGAF V2 causal-consistency audit scalars.
"""

from __future__ import annotations

from .train import TRAINERS
from .pumpkin_ddsemi_trainer_v4 import (
    PumpkinDDSemiTrainerV4,
)


@TRAINERS.register_module(
    "PumpkinDDSemiTrainerV5"
)
class PumpkinDDSemiTrainerV5(
    PumpkinDDSemiTrainerV4
):
    def run_step(self):
        super().run_step()

        raw_model = self._raw_model()

        required_names = (
            "last_causal_labeled",
            "last_causal_unlabeled_branch1",
            "last_causal_unlabeled_branch2",
            "last_causal_weighted_labeled",
            "last_causal_weighted_unlabeled_branch1",
            "last_causal_weighted_unlabeled_branch2",
        )

        for name in required_names:
            if not hasattr(
                raw_model,
                name,
            ):
                raise AttributeError(
                    "CGAF V2模型缺少日志字段："
                    f"{name}"
                )

        scalar_mapping = {
            "causal_labeled_loss": (
                raw_model
                .last_causal_labeled
            ),
            "causal_unlabeled_branch1_loss": (
                raw_model
                .last_causal_unlabeled_branch1
            ),
            "causal_unlabeled_branch2_loss": (
                raw_model
                .last_causal_unlabeled_branch2
            ),
            "causal_labeled_weighted_loss": (
                raw_model
                .last_causal_weighted_labeled
            ),
            "causal_unlabeled_branch1_weighted_loss": (
                raw_model
                .last_causal_weighted_unlabeled_branch1
            ),
            "causal_unlabeled_branch2_weighted_loss": (
                raw_model
                .last_causal_weighted_unlabeled_branch2
            ),
        }

        for key, value in (
            scalar_mapping.items()
        ):
            self.storage.put_scalar(
                key,
                float(
                    value.detach()
                    .float()
                    .item()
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
                "CGAF V2 causal audit: "
                f"global_step={global_step}, "
                "labeled="
                f"{float(raw_model.last_causal_labeled.item()):.8f}, "
                "branch1="
                f"{float(raw_model.last_causal_unlabeled_branch1.item()):.8f}, "
                "branch2="
                f"{float(raw_model.last_causal_unlabeled_branch2.item()):.8f}, "
                "weight="
                f"{float(raw_model.causal_loss_weight):.6f}."
            )
