"""
Formal Pointcept trainer for Pumpkin DDSemi v2.

Each iteration consumes:
1. One labeled pumpkin plant.
2. One unlabeled pumpkin plant.
3. Labeled AMP forward/backward.
4. Unlabeled dual-view target generation in FP32 without gradients.
5. View-1 FP32 forward/backward.
6. View-2 FP32 forward/backward.
7. One optimizer and scheduler step.

The labeled loader determines epoch length. The unlabeled iterator persists
across epochs, so 324 unlabeled plants are covered every three 108-step epochs.
"""

from __future__ import annotations

from functools import partial

import torch
from packaging import version
from torch.utils.data import DataLoader

from pointcept.datasets import build_dataset
from pointcept.datasets.utils import point_collate_fn
from pointcept.utils import comm

from .train import (
    AMP_DTYPE,
    TRAINERS,
    Trainer,
)


@TRAINERS.register_module(
    "PumpkinDDSemiTrainerV2"
)
class PumpkinDDSemiTrainerV2(
    Trainer
):
    def build_model(self):
        model = super().build_model()

        raw_model = (
            model.module
            if hasattr(model, "module")
            else model
        )

        semi_cfg = (
            self.cfg.semi_supervised
        )

        initial_weight = str(
            semi_cfg.initial_weight
        )

        self.logger.info(
            "=> Loading S2 supervised initialization: "
            f"{initial_weight}"
        )

        load_result = (
            raw_model.load_supervised_checkpoint(
                initial_weight,
                strict=True,
            )
        )

        self.logger.info(
            "DDSemi S2 initialization loaded: "
            f"epoch={load_result['checkpoint_epoch']}, "
            "best_metric_value="
            f"{load_result['best_metric_value']}"
        )

        self.logger.info(
            "S2 strict load result: "
            f"{load_result['load_message']}"
        )

        return model

    def build_train_loader(self):
        if comm.get_world_size() != 1:
            raise RuntimeError(
                "PumpkinDDSemiTrainerV2当前只支持单GPU"
            )

        if int(
            self.cfg.gradient_accumulation_steps
        ) != 1:
            raise ValueError(
                "DDSemi V2当前要求"
                "gradient_accumulation_steps=1"
            )

        labeled_loader = (
            super().build_train_loader()
        )

        if not hasattr(
            self.cfg.data,
            "unlabeled",
        ):
            raise AttributeError(
                "配置缺少data.unlabeled"
            )

        unlabeled_dataset = (
            build_dataset(
                self.cfg.data.unlabeled
            )
        )

        semi_cfg = (
            self.cfg.semi_supervised
        )

        unlabeled_batch_size = int(
            getattr(
                semi_cfg,
                "unlabeled_batch_size_per_gpu",
                1,
            )
        )

        if unlabeled_batch_size != 1:
            raise ValueError(
                "当前实现要求"
                "unlabeled_batch_size_per_gpu=1"
            )

        number_workers = int(
            self.cfg.num_worker_per_gpu
        )

        generator = torch.Generator()

        generator.manual_seed(
            int(
                self.cfg.seed
                if self.cfg.seed is not None
                else 0
            )
            + 260727
        )

        self.unlabeled_loader = (
            DataLoader(
                unlabeled_dataset,
                batch_size=(
                    unlabeled_batch_size
                ),
                shuffle=True,
                num_workers=number_workers,
                collate_fn=partial(
                    point_collate_fn,
                    mix_prob=0.0,
                ),
                pin_memory=True,
                drop_last=False,
                persistent_workers=(
                    number_workers > 0
                ),
                generator=generator,
            )
        )


        self.unlabeled_iterator = None
        self.unlabeled_cycle = 0
        self.unlabeled_batches_seen = 0

        self.logger.info(
            "DDSemi labeled loader: "
            f"{len(labeled_loader)} iterations/epoch"
        )

        self.logger.info(
            "DDSemi unlabeled loader: "
            f"{len(self.unlabeled_loader)} plants/cycle"
        )

        self.logger.info(
            "DDSemi unlabeled complete-cycle interval: "
            f"{len(self.unlabeled_loader) / len(labeled_loader):.3f} "
            "labeled epochs"
        )

        return labeled_loader

    def _next_unlabeled_batch(
        self
    ):
        if self.unlabeled_iterator is None:
            self.unlabeled_iterator = iter(
                self.unlabeled_loader
            )

            self.unlabeled_cycle += 1

            self.logger.info(
                "Start DDSemi unlabeled cycle "
                f"{self.unlabeled_cycle}"
            )

        try:
            batch = next(
                self.unlabeled_iterator
            )
        except StopIteration:
            self.unlabeled_iterator = iter(
                self.unlabeled_loader
            )

            self.unlabeled_cycle += 1

            self.logger.info(
                "Start DDSemi unlabeled cycle "
                f"{self.unlabeled_cycle}"
            )

            batch = next(
                self.unlabeled_iterator
            )

        self.unlabeled_batches_seen += 1

        return batch

    @staticmethod
    def _move_to_cuda(
        input_dict
    ):
        for key in list(
            input_dict.keys()
        ):
            value = input_dict[key]

            if isinstance(
                value,
                torch.Tensor,
            ):
                input_dict[key] = value.cuda(
                    non_blocking=True
                )

        return input_dict

    def _raw_model(
        self
    ):
        return (
            self.model.module
            if hasattr(
                self.model,
                "module",
            )
            else self.model
        )

    def _global_train_step(
        self
    ):
        return (
            int(self.epoch)
            * len(self.train_loader)
            + int(
                self.comm_info["iter"]
            )
        )

    def _current_unsupervised_weight(
        self,
        global_step,
    ):
        semi_cfg = (
            self.cfg.semi_supervised
        )

        maximum_weight = float(
            getattr(
                semi_cfg,
                "unsupervised_weight",
                0.1,
            )
        )

        warmup_steps = int(
            getattr(
                semi_cfg,
                "unsupervised_warmup_steps",
                0,
            )
        )

        if warmup_steps <= 0:
            return maximum_weight

        progress = min(
            max(
                (
                    float(global_step)
                    + 1.0
                )
                / float(warmup_steps),
                0.0,
            ),
            1.0,
        )

        return (
            maximum_weight
            * progress
        )

    @staticmethod
    def _require_finite(
        name,
        value,
    ):
        if not torch.isfinite(
            value
        ).all():
            raise RuntimeError(
                f"{name}不是有限值"
            )

    def _backward(
        self,
        loss,
    ):
        if self.cfg.enable_amp:
            self.scaler.scale(
                loss
            ).backward()
        else:
            loss.backward()

    def run_step(self):
        if version.parse(
            torch.__version__
        ) >= version.parse("2.4"):
            auto_cast = partial(
                torch.amp.autocast,
                device_type="cuda",
            )
        else:
            auto_cast = (
                torch.cuda.amp.autocast
            )

        raw_model = self._raw_model()
        semi_cfg = (
            self.cfg.semi_supervised
        )

        labeled_input = (
            self.comm_info[
                "input_dict"
            ]
        )

        unlabeled_input = (
            self._next_unlabeled_batch()
        )

        labeled_input = (
            self._move_to_cuda(
                labeled_input
            )
        )

        unlabeled_input = (
            self._move_to_cuda(
                unlabeled_input
            )
        )

        global_step = (
            self._global_train_step()
        )

        unsupervised_weight = (
            self._current_unsupervised_weight(
                global_step
            )
        )

        # S7_BOUNDARY_LOGGING_V1
        # 仅边界感知模型具有boundary_loss_weight属性。
        # S6模型不会受到该逻辑影响。
        boundary_loss_weight_value = 0.0

        if hasattr(
            raw_model,
            "boundary_loss_weight",
        ):
            boundary_loss_weight_max = float(
                getattr(
                    semi_cfg,
                    "boundary_loss_weight_max",
                    getattr(
                        raw_model,
                        "boundary_loss_weight",
                        0.03,
                    ),
                )
            )

            boundary_warmup_steps = int(
                getattr(
                    semi_cfg,
                    "boundary_warmup_steps",
                    20,
                )
            )

            if boundary_warmup_steps <= 0:
                boundary_progress = 1.0
            else:
                boundary_progress = min(
                    max(
                        (
                            float(global_step)
                            + 1.0
                        )
                        / float(
                            boundary_warmup_steps
                        ),
                        0.0,
                    ),
                    1.0,
                )

            boundary_loss_weight_value = (
                boundary_loss_weight_max
                * boundary_progress
            )

            raw_model.boundary_loss_weight = float(
                boundary_loss_weight_value
            )

        labeled_anchor_weight = float(
            getattr(
                semi_cfg,
                "labeled_anchor_weight",
                0.1,
            )
        )

        intra_loss_weight = float(
            getattr(
                semi_cfg,
                "intra_loss_weight",
                1.0,
            )
        )

        cross_loss_weight = float(
            getattr(
                semi_cfg,
                "cross_loss_weight",
                1.0,
            )
        )

        memory_samples_per_class = int(
            getattr(
                semi_cfg,
                "memory_samples_per_class",
                256,
            )
        )

        anchor_refresh_interval = max(
            int(
                getattr(
                    semi_cfg,
                    "anchor_refresh_interval",
                    1,
                )
            ),
            1,
        )

        refresh_anchor = (
            not raw_model.anchors_ready()
            or (
                global_step
                % anchor_refresh_interval
                == 0
            )
        )

        self.optimizer.zero_grad(
            set_to_none=True
        )

        torch.cuda.reset_peak_memory_stats()


        # 1. Labeled supervised branch with AMP


        self.model.train()

        with auto_cast(
            enabled=(
                self.cfg.enable_amp
            ),
            dtype=AMP_DTYPE[
                self.cfg.amp_dtype
            ],
        ):
            labeled_output = (
                raw_model.compute_labeled_training_loss(
                    labeled_input,
                    labeled_anchor_weight=(
                        labeled_anchor_weight
                    ),
                    update_memory=True,
                    refresh_anchor=(
                        refresh_anchor
                    ),
                    max_samples_per_class=(
                        memory_samples_per_class
                    ),
                )
            )

            labeled_loss = (
                labeled_output[
                    "loss"
                ]
            )

        self._require_finite(
            "labeled_loss",
            labeled_loss,
        )

        supervised_loss_value = (
            labeled_output[
                "supervised_loss"
            ].detach()
        )

        labeled_anchor_loss_value = (
            labeled_output[
                "labeled_anchor_loss"
            ].detach()
        )

        zero_metric = (
            labeled_anchor_loss_value
            * 0.0
        )

        boundary_loss_value = (
            labeled_output.get(
                "boundary_loss",
                zero_metric,
            )
        )

        if isinstance(
            boundary_loss_value,
            torch.Tensor,
        ):
            boundary_loss_value = (
                boundary_loss_value.detach()
            )
        else:
            boundary_loss_value = (
                zero_metric
                + float(
                    boundary_loss_value
                )
            )

        boundary_statistics = dict(
            labeled_output.get(
                "boundary_statistics",
                {},
            )
        )

        labeled_boundary_count = int(
            labeled_output.get(
                "boundary_count",
                0,
            )
        )

        labeled_boundary_ratio = float(
            labeled_output.get(
                "boundary_point_ratio",
                0.0,
            )
        )

        labeled_class_counts = dict(
            labeled_output[
                "labeled_class_counts"
            ]
        )

        self._backward(
            labeled_loss
        )

        labeled_loss_value = (
            labeled_loss.detach()
        )

        del labeled_output
        del labeled_loss

        if raw_model.num_classes == 3 and not raw_model.anchors_ready():
            # Approved cold start: GT-only memory within the original warmup window.
            warmup_steps = int(semi_cfg.unsupervised_warmup_steps)
            if warmup_steps <= 0 or global_step + 1 >= warmup_steps:
                raise RuntimeError("STOP_ANCHOR_STARTUP: three GT anchors not ready within warmup")
            unsupervised_weight = 0.0
            zero = labeled_loss_value * 0.0
            branch1_loss_value = branch2_loss_value = zero
            branch1_intra_value = branch1_cross_value = zero
            branch2_intra_value = branch2_cross_value = zero
            # Preserve V6's three-phase gradient restoration without any unlabeled loss.
            for _ in range(2):
                self._backward(raw_model.student.seg_head.weight.sum() * 0.0)
            from pointcept.utils.pumpkin_pseudo_diagnostics import pseudo_counts
            empty = {"probability": zero.new_empty((0, 3)),
                     "valid_mask": torch.empty(0, dtype=torch.bool, device=zero.device),
                     "pseudo_label": torch.empty(0, dtype=torch.long, device=zero.device)}
            raw_model.last_pseudo_counts = pseudo_counts(empty, empty, empty)
            raw_model.last_pseudo_counts["anchor_wait_batches"] = 1
            raw_model.last_pseudo_counts["anchor_wait_points"] = len(unlabeled_input["coord"])
            target_result = {}
            target_statistics = {"pseudo_class_counts": {0: 0, 1: 0, 2: 0},
                                 "consensus_valid_count": 0, "consensus_valid_ratio": 0.0,
                                 "agreement_ratio": 0.0, "total_points": 0}
            pseudo_boundary_statistics = {}
            for name in ("last_causal_unlabeled_branch1", "last_causal_unlabeled_branch2",
                         "last_causal_weighted_unlabeled_branch1", "last_causal_weighted_unlabeled_branch2"):
                if hasattr(raw_model, name):
                    setattr(raw_model, name, zero)
            self.logger.info("GT-only anchor startup: step=%d, memory=%s; unlabeled forward deferred",
                             global_step + 1, raw_model.memory_statistics())
        else:

            # 2. Unlabeled target generation, eval + FP32 + no_grad


            self.model.eval()

            with torch.no_grad():
                with auto_cast(
                    enabled=False,
                ):
                    target_result = (
                        raw_model.prepare_unlabeled_training_targets(
                            unlabeled_input
                        )
                    )

            target_statistics = dict(
                target_result[
                    "statistics"
                ]
            )

            pseudo_boundary_statistics = dict(
                target_result.get(
                    "pseudo_boundary_statistics",
                    {},
                )
            )

            self.model.train()


            # 3. Unlabeled View-1 FP32 sequential backward


            view1 = target_result.pop(
                "view1"
            )

            weight_view1 = (
                target_result.pop(
                    "weight_view1"
                )
            )

            with auto_cast(
                enabled=False,
            ):
                branch1_output = (
                    raw_model.compute_unlabeled_branch_training_loss(
                        view=view1,
                        consensus_labels=(
                            target_result[
                                "consensus_labels"
                            ]
                        ),
                        opposite_branch_labels=(
                            target_result[
                                "branch2_labels"
                            ]
                        ),
                        point_weight=(
                            weight_view1
                        ),
                        intra_loss_weight=(
                            intra_loss_weight
                        ),
                        cross_loss_weight=(
                            cross_loss_weight
                        ),
                    )
                )

                branch1_loss = (
                    branch1_output[
                        "loss"
                    ]
                )

                branch1_backward_loss = (
                    0.5
                    * float(
                        unsupervised_weight
                    )
                    * branch1_loss
                )

            self._require_finite(
                "branch1_loss",
                branch1_loss,
            )

            self._require_finite(
                "branch1_backward_loss",
                branch1_backward_loss,
            )

            branch1_intra_value = (
                branch1_output[
                    "intra_loss"
                ].detach()
            )

            branch1_cross_value = (
                branch1_output[
                    "cross_loss"
                ].detach()
            )

            branch1_loss_value = (
                branch1_loss.detach()
            )

            self._backward(
                branch1_backward_loss
            )

            del branch1_output
            del branch1_loss
            del branch1_backward_loss
            del view1
            del weight_view1


            # 4. Unlabeled View-2 FP32 sequential backward


            view2 = target_result.pop(
                "view2"
            )


            weight_view2 = (
                target_result.pop(
                    "weight_view2"
                )
            )

            with auto_cast(
                enabled=False,
            ):
                branch2_output = (
                    raw_model.compute_unlabeled_branch_training_loss(
                        view=view2,
                        consensus_labels=(
                            target_result[
                                "consensus_labels"
                            ]
                        ),
                        opposite_branch_labels=(
                            target_result[
                                "branch1_labels"
                            ]
                        ),
                        point_weight=(
                            weight_view2
                        ),
                        intra_loss_weight=(
                            intra_loss_weight
                        ),
                        cross_loss_weight=(
                            cross_loss_weight
                        ),
                    )
                )

                branch2_loss = (
                    branch2_output[
                        "loss"
                    ]
                )

                branch2_backward_loss = (
                    0.5
                    * float(
                        unsupervised_weight
                    )
                    * branch2_loss
                )

            self._require_finite(
                "branch2_loss",
                branch2_loss,
            )

            self._require_finite(
                "branch2_backward_loss",
                branch2_backward_loss,
            )

            branch2_intra_value = (
                branch2_output[
                    "intra_loss"
                ].detach()
            )

            branch2_cross_value = (
                branch2_output[
                    "cross_loss"
                ].detach()
            )

            branch2_loss_value = (
                branch2_loss.detach()
            )

            self._backward(
                branch2_backward_loss
            )

            del branch2_output
            del branch2_loss
            del branch2_backward_loss
            del view2
            del weight_view2


        # 5. Optimizer, scheduler and gradient checks


        optimizer_stepped = False

        if self.cfg.enable_amp:
            self.scaler.unscale_(
                self.optimizer
            )

        if self.cfg.clip_grad is not None:
            gradient_norm = (
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    float(
                        self.cfg.clip_grad
                    ),
                )
            )
        else:
            gradient_norm = torch.tensor(
                0.0,
                device=(
                    labeled_loss_value.device
                ),
            )

        self._require_finite(
            "gradient_norm",
            gradient_norm,
        )

        if self.cfg.enable_amp:
            previous_scale = (
                self.scaler.get_scale()
            )

            self.scaler.step(
                self.optimizer
            )

            self.scaler.update()

            current_scale = (
                self.scaler.get_scale()
            )

            if (
                previous_scale
                <= current_scale
            ):
                self.scheduler.step()
                optimizer_stepped = True
        else:
            self.optimizer.step()
            self.scheduler.step()
            optimizer_stepped = True

        self._gradient_accumulation_counter = 0


        # 6. InformationWriter output


        unsupervised_loss_value = (
            0.5
            * (
                branch1_loss_value
                + branch2_loss_value
            )
        )

        total_loss_value = (
            labeled_loss_value
            + float(
                unsupervised_weight
            )
            * unsupervised_loss_value
        )

        memory_statistics = (
            raw_model.memory_statistics()
        )

        pseudo_class_counts = dict(
            target_statistics[
                "pseudo_class_counts"
            ]
        )

        device = (
            total_loss_value.device
        )

        def scalar_tensor(
            value
        ):
            if isinstance(
                value,
                torch.Tensor,
            ):
                return (
                    value.detach()
                    .to(
                        device=device,
                        dtype=torch.float32,
                    )
                )

            return torch.tensor(
                float(value),
                device=device,
                dtype=torch.float32,
            )

        output_dict = {
            "loss": scalar_tensor(
                total_loss_value
            ),
            "supervised_loss": scalar_tensor(
                supervised_loss_value
            ),
            "labeled_anchor_loss": scalar_tensor(
                labeled_anchor_loss_value
            ),
            "boundary_loss": scalar_tensor(
                boundary_loss_value
            ),
            "boundary_loss_weight": scalar_tensor(
                boundary_loss_weight_value
            ),
            "boundary_weighted_loss": scalar_tensor(
                boundary_loss_value
                * float(
                    boundary_loss_weight_value
                )
            ),
            "labeled_boundary_count": scalar_tensor(
                labeled_boundary_count
            ),
            "labeled_boundary_ratio": scalar_tensor(
                labeled_boundary_ratio
            ),
            "labeled_boundary_stem_count": scalar_tensor(
                boundary_statistics.get(
                    "boundary_stem_count",
                    0,
                )
            ),
            "labeled_boundary_nonstem_count": scalar_tensor(
                boundary_statistics.get(
                    "boundary_nonstem_count",
                    0,
                )
            ),
            "boundary_stem_focal_loss": scalar_tensor(
                boundary_statistics.get(
                    "boundary_stem_focal_loss",
                    0.0,
                )
            ),
            "boundary_nonstem_focal_loss": scalar_tensor(
                boundary_statistics.get(
                    "boundary_nonstem_focal_loss",
                    0.0,
                )
            ),
            "unsupervised_loss": scalar_tensor(
                unsupervised_loss_value
            ),
            "unsup_weight": scalar_tensor(
                unsupervised_weight
            ),
            "branch1_intra_loss": scalar_tensor(
                branch1_intra_value
            ),
            "branch1_cross_loss": scalar_tensor(
                branch1_cross_value
            ),
            "branch2_intra_loss": scalar_tensor(
                branch2_intra_value
            ),
            "branch2_cross_loss": scalar_tensor(
                branch2_cross_value
            ),
            "pseudo_nonstem_count": scalar_tensor(
                pseudo_class_counts.get(
                    0,
                    0,
                )
            ),
            "pseudo_stem_count": scalar_tensor(
                pseudo_class_counts.get(
                    1,
                    0,
                )
            ),
            "pseudo_valid_count": scalar_tensor(
                target_statistics[
                    "consensus_valid_count"
                ]
            ),
            "pseudo_valid_ratio": scalar_tensor(
                target_statistics[
                    "consensus_valid_ratio"
                ]
            ),
            "agreement_ratio": scalar_tensor(
                target_statistics[
                    "agreement_ratio"
                ]
            ),
            "pseudo_boundary_count": scalar_tensor(
                pseudo_boundary_statistics.get(
                    "boundary_count",
                    0,
                )
            ),
            "pseudo_boundary_ratio": scalar_tensor(
                pseudo_boundary_statistics.get(
                    "boundary_ratio",
                    0.0,
                )
            ),
            "pseudo_boundary_stem_count": scalar_tensor(
                pseudo_boundary_statistics.get(
                    "boundary_stem_count",
                    0,
                )
            ),
            "pseudo_boundary_nonstem_count": scalar_tensor(
                pseudo_boundary_statistics.get(
                    "boundary_nonstem_count",
                    0,
                )
            ),
            "pseudo_uncertain_seed_count": scalar_tensor(
                pseudo_boundary_statistics.get(
                    "uncertain_seed_count",
                    0,
                )
            ),
            "pseudo_adjacent_uncertain_count": scalar_tensor(
                pseudo_boundary_statistics.get(
                    "adjacent_uncertain_count",
                    0,
                )
            ),
            "pseudo_boundary_weight1_mean": scalar_tensor(
                pseudo_boundary_statistics.get(
                    "weight1_boundary_mean",
                    0.0,
                )
            ),
            "pseudo_nonboundary_weight1_mean": scalar_tensor(
                pseudo_boundary_statistics.get(
                    "weight1_non_boundary_mean",
                    0.0,
                )
            ),
            "pseudo_boundary_weight2_mean": scalar_tensor(
                pseudo_boundary_statistics.get(
                    "weight2_boundary_mean",
                    0.0,
                )
            ),
            "pseudo_nonboundary_weight2_mean": scalar_tensor(
                pseudo_boundary_statistics.get(
                    "weight2_non_boundary_mean",
                    0.0,
                )
            ),
            "labeled_nonstem_count": scalar_tensor(
                labeled_class_counts.get(
                    0,
                    0,
                )
            ),
            "labeled_stem_count": scalar_tensor(
                labeled_class_counts.get(
                    1,
                    0,
                )
            ),
            "memory_nonstem_count": scalar_tensor(
                memory_statistics[
                    "count"
                ][0]
            ),
            "memory_stem_count": scalar_tensor(
                memory_statistics[
                    "count"
                ][1]
            ),
            "anchor_nonstem_valid": scalar_tensor(
                memory_statistics[
                    "anchor_valid"
                ][0]
            ),
            "anchor_stem_valid": scalar_tensor(
                memory_statistics[
                    "anchor_valid"
                ][1]
            ),
            "anchor_nonstem_density": scalar_tensor(
                memory_statistics[
                    "anchor_density"
                ][0]
            ),
            "anchor_stem_density": scalar_tensor(
                memory_statistics[
                    "anchor_density"
                ][1]
            ),
            "gradient_norm": scalar_tensor(
                gradient_norm
            ),
            "optimizer_stepped": scalar_tensor(
                optimizer_stepped
            ),
            "unlabeled_cycle": scalar_tensor(
                self.unlabeled_cycle
            ),
            "unlabeled_batches_seen": scalar_tensor(
                self.unlabeled_batches_seen
            ),
            "unlabeled_points": scalar_tensor(
                target_statistics[
                    "total_points"
                ]
            ),
            "cuda_peak_mib": scalar_tensor(
                torch.cuda.max_memory_allocated()
                / 1024
                / 1024
            ),
        }

        del target_result
        del target_statistics
        del unlabeled_input

        if self.cfg.empty_cache:
            torch.cuda.empty_cache()

        self.comm_info[
            "model_output_dict"
        ] = output_dict
