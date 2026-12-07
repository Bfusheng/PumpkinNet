"""
Pumpkin DDSemi Trainer V6.

Engineering-only GPU-memory mode for the C3-3 CGAF experiment.

The underlying Trainer V5 execution remains unchanged:

    labeled backward
    unlabeled view-1 backward
    unlabeled view-2 backward
    gradient clipping
    optimizer step
    scheduler step
    EMA Teacher update
    CGAF causal logging

V6 intercepts only the three backward calls:

1. Labeled gradients are copied to CPU phase-1 buffers and removed from GPU.
2. View-1 gradients are copied to CPU phase-2 buffers and removed from GPU.
3. After View-2 backward, the gradients are restored in the original order:

       labeled + view1 + view2

No loss, parameter, optimizer, scheduler, EMA or data formula is changed.
"""

from __future__ import annotations

from typing import Dict, Iterable, Set, Tuple

import torch

from .train import TRAINERS
from .pumpkin_ddsemi_trainer_v5 import (
    PumpkinDDSemiTrainerV5,
)


@TRAINERS.register_module(
    "PumpkinDDSemiTrainerV6"
)
class PumpkinDDSemiTrainerV6(
    PumpkinDDSemiTrainerV5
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

        offload_cfg = getattr(
            self.cfg,
            "cpu_gradient_offload",
            None,
        )

        if offload_cfg is None:
            raise AttributeError(
                "Trainer V6配置缺少"
                "cpu_gradient_offload"
            )

        self._cpu_gradient_offload_enabled = bool(
            getattr(
                offload_cfg,
                "enabled",
                False,
            )
        )

        if not self._cpu_gradient_offload_enabled:
            raise ValueError(
                "Trainer V6要求"
                "cpu_gradient_offload.enabled=True"
            )

        self._cpu_gradient_expected_backward_calls = int(
            getattr(
                offload_cfg,
                "expected_backward_calls",
                3,
            )
        )

        self._cpu_gradient_offload_after_calls = tuple(
            int(value)
            for value in getattr(
                offload_cfg,
                "offload_after_backward_calls",
                (1, 2),
            )
        )

        self._cpu_gradient_restore_after_call = int(
            getattr(
                offload_cfg,
                "restore_after_backward_call",
                3,
            )
        )

        self._cpu_gradient_empty_cache = bool(
            getattr(
                offload_cfg,
                "empty_cache_after_offload",
                True,
            )
        )

        if (
            self._cpu_gradient_expected_backward_calls
            != 3
        ):
            raise ValueError(
                "Trainer V6当前严格要求"
                "expected_backward_calls=3"
            )

        if (
            self._cpu_gradient_offload_after_calls
            != (1, 2)
        ):
            raise ValueError(
                "Trainer V6当前严格要求"
                "offload_after_backward_calls=(1, 2)"
            )

        if (
            self._cpu_gradient_restore_after_call
            != 3
        ):
            raise ValueError(
                "Trainer V6当前严格要求"
                "restore_after_backward_call=3"
            )

        self._cpu_gradient_parameters = (
            self._collect_optimizer_parameters()
        )

        if not self._cpu_gradient_parameters:
            raise RuntimeError(
                "Optimizer中没有可训练参数"
            )

        # Two independent buffers preserve the original
        # accumulation order:

        #     phase1 + phase2 + phase3

        # No phase1/phase2 addition is performed on CPU.
        self._cpu_gradient_phase_buffers: Tuple[
            Dict[int, torch.Tensor],
            Dict[int, torch.Tensor],
        ] = (
            {},
            {},
        )

        self._cpu_gradient_phase_valid: Tuple[
            Set[int],
            Set[int],
        ] = (
            set(),
            set(),
        )

        self._cpu_gradient_step_active = False
        self._cpu_gradient_backward_index = 0

        self._cpu_gradient_phase_bytes = [
            0,
            0,
        ]

        self._cpu_gradient_phase_tensor_count = [
            0,
            0,
        ]

        self._cpu_gradient_restored_bytes = 0
        self._cpu_gradient_restored_tensor_count = 0

        expected_gradient_bytes = sum(
            int(parameter.numel())
            * int(parameter.element_size())
            for parameter in (
                self._cpu_gradient_parameters
            )
        )

        self._cpu_gradient_expected_gpu_bytes = int(
            expected_gradient_bytes
        )

        self.logger.info(
            "DDSemi Trainer V6 CPU gradient offload: "
            f"optimizer_parameters="
            f"{len(self._cpu_gradient_parameters)}, "
            f"expected_gpu_gradient_mib="
            f"{expected_gradient_bytes / 1024 / 1024:.3f}, "
            "offload_after_calls=(1,2), "
            "restore_after_call=3, "
            "accumulation_order="
            "labeled+view1+view2."
        )

    def _collect_optimizer_parameters(
        self
    ) -> Tuple[torch.nn.Parameter, ...]:
        parameters = []
        seen = set()

        for group in self.optimizer.param_groups:
            for parameter in group["params"]:
                if not isinstance(
                    parameter,
                    torch.nn.Parameter,
                ):
                    raise TypeError(
                        "Optimizer参数不是"
                        "torch.nn.Parameter"
                    )

                identifier = id(parameter)

                if identifier in seen:
                    continue

                seen.add(identifier)

                if parameter.requires_grad:
                    parameters.append(
                        parameter
                    )

        return tuple(parameters)

    def _begin_cpu_gradient_offload_step(
        self
    ):
        if self._cpu_gradient_step_active:
            raise RuntimeError(
                "CPU gradient offload step"
                "重复开始"
            )

        self._cpu_gradient_step_active = True
        self._cpu_gradient_backward_index = 0

        for valid_set in (
            self._cpu_gradient_phase_valid
        ):
            valid_set.clear()

        self._cpu_gradient_phase_bytes = [
            0,
            0,
        ]

        self._cpu_gradient_phase_tensor_count = [
            0,
            0,
        ]

        self._cpu_gradient_restored_bytes = 0
        self._cpu_gradient_restored_tensor_count = 0

    def _copy_current_gradients_to_cpu_phase(
        self,
        phase_index: int,
    ):
        if phase_index not in (0, 1):
            raise IndexError(
                f"CPU gradient phase越界："
                f"{phase_index}"
            )

        buffers = (
            self._cpu_gradient_phase_buffers[
                phase_index
            ]
        )

        valid = (
            self._cpu_gradient_phase_valid[
                phase_index
            ]
        )

        phase_bytes = 0
        phase_tensor_count = 0

        for parameter in (
            self._cpu_gradient_parameters
        ):
            gradient = parameter.grad

            if gradient is None:
                continue

            if gradient.is_sparse:
                raise RuntimeError(
                    "Trainer V6暂不支持"
                    "sparse gradient"
                )

            if gradient.layout != torch.strided:
                raise RuntimeError(
                    "Trainer V6只支持"
                    "strided gradient"
                )

            identifier = id(parameter)

            buffer = buffers.get(
                identifier
            )

            if (
                buffer is None
                or buffer.shape
                != gradient.shape
                or buffer.dtype
                != gradient.dtype
            ):
                buffer = torch.empty_like(
                    gradient,
                    device="cpu",
                    memory_format=(
                        torch.preserve_format
                    ),
                )

                buffers[
                    identifier
                ] = buffer

            buffer.copy_(
                gradient.detach(),
                non_blocking=False,
            )

            valid.add(
                identifier
            )

            phase_bytes += (
                int(gradient.numel())
                * int(gradient.element_size())
            )

            phase_tensor_count += 1

            # Release the parameter gradient buffer from GPU.
            parameter.grad = None

        self._cpu_gradient_phase_bytes[
            phase_index
        ] = int(phase_bytes)

        self._cpu_gradient_phase_tensor_count[
            phase_index
        ] = int(phase_tensor_count)

        if self._cpu_gradient_empty_cache:
            torch.cuda.empty_cache()

    def _restore_cpu_gradients_to_cuda(
        self
    ):
        phase1_buffers = (
            self._cpu_gradient_phase_buffers[0]
        )

        phase2_buffers = (
            self._cpu_gradient_phase_buffers[1]
        )

        phase1_valid = (
            self._cpu_gradient_phase_valid[0]
        )

        phase2_valid = (
            self._cpu_gradient_phase_valid[1]
        )

        restored_bytes = 0
        restored_tensor_count = 0

        for parameter in (
            self._cpu_gradient_parameters
        ):
            identifier = id(parameter)

            has_phase1 = (
                identifier in phase1_valid
            )

            has_phase2 = (
                identifier in phase2_valid
            )

            view2_gradient = parameter.grad

            if (
                not has_phase1
                and not has_phase2
            ):
                # A View-2-only gradient can remain unchanged.
                continue

            merged_gradient = None

            if has_phase1:
                merged_gradient = (
                    phase1_buffers[
                        identifier
                    ].to(
                        device=parameter.device,
                        non_blocking=False,
                    )
                )

            if has_phase2:
                phase2_gradient = (
                    phase2_buffers[
                        identifier
                    ].to(
                        device=parameter.device,
                        non_blocking=False,
                    )
                )

                if merged_gradient is None:
                    merged_gradient = (
                        phase2_gradient
                    )
                else:
                    # Preserve original accumulation order:
                    # labeled + view1.
                    merged_gradient.add_(
                        phase2_gradient
                    )

                del phase2_gradient

            if view2_gradient is not None:
                if view2_gradient.is_sparse:
                    raise RuntimeError(
                        "Trainer V6暂不支持"
                        "sparse View-2 gradient"
                    )

                # Preserve original accumulation order:
                # (labeled + view1) + view2.
                merged_gradient.add_(
                    view2_gradient
                )

            parameter.grad = merged_gradient

            restored_bytes += (
                int(merged_gradient.numel())
                * int(
                    merged_gradient.element_size()
                )
            )

            restored_tensor_count += 1

        self._cpu_gradient_restored_bytes = int(
            restored_bytes
        )

        self._cpu_gradient_restored_tensor_count = int(
            restored_tensor_count
        )

        phase1_valid.clear()
        phase2_valid.clear()

    def _backward(
        self,
        loss,
    ):
        if not self._cpu_gradient_step_active:
            return super()._backward(
                loss
            )

        super()._backward(
            loss
        )

        self._cpu_gradient_backward_index += 1

        backward_index = (
            self._cpu_gradient_backward_index
        )

        if backward_index in (
            self._cpu_gradient_offload_after_calls
        ):
            self._copy_current_gradients_to_cpu_phase(
                phase_index=(
                    backward_index - 1
                ),
            )

        elif (
            backward_index
            == self._cpu_gradient_restore_after_call
        ):
            self._restore_cpu_gradients_to_cuda()

        elif (
            backward_index
            > self._cpu_gradient_expected_backward_calls
        ):
            raise RuntimeError(
                "Trainer V6检测到额外backward："
                f"{backward_index}"
            )

    def run_step(self):
        self._begin_cpu_gradient_offload_step()

        completed = False

        try:
            # Executes the unchanged V5 -> V4 -> V3 -> V2 chain.
            super().run_step()
            completed = True

        finally:
            self._cpu_gradient_step_active = False

            if not completed:
                for valid_set in (
                    self._cpu_gradient_phase_valid
                ):
                    valid_set.clear()

        if (
            self._cpu_gradient_backward_index
            != self._cpu_gradient_expected_backward_calls
        ):
            raise RuntimeError(
                "Trainer V6 backward次数错误："
                f"{self._cpu_gradient_backward_index}"
                " != "
                f"{self._cpu_gradient_expected_backward_calls}"
            )

        if any(
            self._cpu_gradient_phase_valid
        ):
            raise RuntimeError(
                "Trainer V6完成后仍存在"
                "未恢复的CPU梯度"
            )

        self.storage.put_scalar(
            "cpu_grad_phase1_mib",
            (
                self._cpu_gradient_phase_bytes[0]
                / 1024
                / 1024
            ),
        )

        self.storage.put_scalar(
            "cpu_grad_phase2_mib",
            (
                self._cpu_gradient_phase_bytes[1]
                / 1024
                / 1024
            ),
        )

        self.storage.put_scalar(
            "cpu_grad_restored_mib",
            (
                self._cpu_gradient_restored_bytes
                / 1024
                / 1024
            ),
        )

        self.storage.put_scalar(
            "cpu_grad_phase1_tensors",
            self._cpu_gradient_phase_tensor_count[0],
        )

        self.storage.put_scalar(
            "cpu_grad_phase2_tensors",
            self._cpu_gradient_phase_tensor_count[1],
        )

        self.storage.put_scalar(
            "cpu_grad_restored_tensors",
            self._cpu_gradient_restored_tensor_count,
        )

        global_step = self._global_train_step()

        if (
            global_step < 3
            or (
                global_step + 1
            ) % 50
            == 0
        ):
            self.logger.info(
                "DDSemi V6 CPU gradient audit: "
                f"global_step={global_step}, "
                f"backward_calls="
                f"{self._cpu_gradient_backward_index}, "
                f"phase1_mib="
                f"{self._cpu_gradient_phase_bytes[0] / 1024 / 1024:.3f}, "
                f"phase2_mib="
                f"{self._cpu_gradient_phase_bytes[1] / 1024 / 1024:.3f}, "
                f"restored_mib="
                f"{self._cpu_gradient_restored_bytes / 1024 / 1024:.3f}."
            )
