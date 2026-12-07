"""
Pumpkin DDSemi Trainer V3.

Numerical execution change only:
- BF16 autocast remains enabled.
- GradScaler is disabled for BF16.
- DDSemi model, losses, optimizer, scheduler and data flow are unchanged.

A genuine non-finite unscaled gradient will still be rejected by the
existing V2 finite-gradient check.
"""

from __future__ import annotations

import torch

from .train import TRAINERS
from .pumpkin_ddsemi_trainer_v2 import (
    PumpkinDDSemiTrainerV2,
)


@TRAINERS.register_module(
    "PumpkinDDSemiTrainerV3"
)
class PumpkinDDSemiTrainerV3(
    PumpkinDDSemiTrainerV2
):
    def __init__(
        self,
        *args,
        **kwargs,
    ):
        super().__init__(
            *args,
            **kwargs,
        )

        enable_amp = bool(
            getattr(
                self.cfg,
                "enable_amp",
                False,
            )
        )

        amp_dtype = str(
            getattr(
                self.cfg,
                "amp_dtype",
                "",
            )
        ).lower()

        if (
            enable_amp
            and amp_dtype
            in {
                "bfloat16",
                "bf16",
                "torch.bfloat16",
            }
        ):
            # BF16 already has a wide exponent range.
            # Disable loss scaling while preserving BF16 autocast.
            try:
                self.scaler = torch.amp.GradScaler(
                    "cuda",
                    enabled=False,
                )
            except (AttributeError, TypeError):
                self.scaler = (
                    torch.cuda.amp.GradScaler(
                        enabled=False
                    )
                )

            if self.scaler.is_enabled():
                raise RuntimeError(
                    "BF16 GradScaler关闭失败"
                )

            self.logger.info(
                "DDSemi V3 numerical mode: "
                "BF16 autocast enabled, "
                "GradScaler disabled."
            )
