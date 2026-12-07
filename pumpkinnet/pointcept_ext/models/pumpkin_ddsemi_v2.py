"""
Pumpkin DDSemi infrastructure v2.

Stage 3 scope:
1. Reuse the supervised S2 segmentor.
2. Expose 96-D point features and 64-D normalized projections.
3. Maintain a class-wise ring-buffer memory bank.
4. Estimate a provisional density-guided class anchor from top-density features.

This file intentionally does not yet implement the final intra-branch,
cross-branch, or dual-space hardness losses.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from pointcept.models.utils.structure import Point

from .builder import MODELS, build_model


@MODELS.register_module("PumpkinDDSemiSegmentorV2")
class PumpkinDDSemiSegmentorV2(nn.Module):
    def __init__(
        self,
        student_model,
        feature_dim=96,
        projection_dim=64,
        num_classes=2,
        memory_bank_size=4096,
        memory_samples_per_class=512,
        density_k=16,
        anchor_topk=64,
        density_max_candidates=1024,
        ignore_index=-1,
    ):
        super().__init__()

        self.student = build_model(student_model)

        self.feature_dim = int(feature_dim)
        self.projection_dim = int(projection_dim)
        self.num_classes = int(num_classes)
        self.memory_bank_size = int(memory_bank_size)
        self.memory_samples_per_class = int(
            memory_samples_per_class
        )
        self.density_k = int(density_k)
        self.anchor_topk = int(anchor_topk)
        self.density_max_candidates = int(
            density_max_candidates
        )
        self.ignore_index = int(ignore_index)

        if self.feature_dim <= 0:
            raise ValueError(
                "feature_dim必须大于0"
            )

        if self.projection_dim <= 0:
            raise ValueError(
                "projection_dim必须大于0"
            )

        if self.num_classes <= 1:
            raise ValueError(
                "num_classes必须大于1"
            )

        if self.memory_bank_size <= 0:
            raise ValueError(
                "memory_bank_size必须大于0"
            )

        if self.memory_samples_per_class <= 0:
            raise ValueError(
                "memory_samples_per_class必须大于0"
            )

        if self.density_k <= 0:
            raise ValueError(
                "density_k必须大于0"
            )

        if self.anchor_topk <= 0:
            raise ValueError(
                "anchor_topk必须大于0"
            )

        if self.density_max_candidates <= 1:
            raise ValueError(
                "density_max_candidates必须大于1"
            )

        if not hasattr(
            self.student,
            "backbone",
        ):
            raise AttributeError(
                "student_model缺少backbone"
            )

        if not hasattr(
            self.student,
            "seg_head",
        ):
            raise AttributeError(
                "student_model缺少seg_head"
            )

        if not hasattr(
            self.student,
            "criteria",
        ):
            raise AttributeError(
                "student_model缺少criteria"
            )

        if isinstance(
            self.student.seg_head,
            nn.Linear,
        ):
            if (
                self.student.seg_head.in_features
                != self.feature_dim
            ):
                raise ValueError(
                    "student.seg_head输入维度"
                    "与feature_dim不一致："
                    f"{self.student.seg_head.in_features}"
                    f" != {self.feature_dim}"
                )

            if (
                self.student.seg_head.out_features
                != self.num_classes
            ):
                raise ValueError(
                    "student.seg_head输出类别数"
                    "与num_classes不一致："
                    f"{self.student.seg_head.out_features}"
                    f" != {self.num_classes}"
                )

        self.projector = nn.Sequential(
            nn.Linear(
                self.feature_dim,
                self.feature_dim,
                bias=False,
            ),
            nn.LayerNorm(
                self.feature_dim
            ),
            nn.ReLU(
                inplace=True
            ),
            nn.Linear(
                self.feature_dim,
                self.projection_dim,
                bias=True,
            ),
        )

        self.register_buffer(
            "memory_bank",
            torch.zeros(
                self.num_classes,
                self.memory_bank_size,
                self.projection_dim,
                dtype=torch.float32,
            ),
        )

        self.register_buffer(
            "memory_bank_ptr",
            torch.zeros(
                self.num_classes,
                dtype=torch.long,
            ),
        )

        self.register_buffer(
            "memory_bank_count",
            torch.zeros(
                self.num_classes,
                dtype=torch.long,
            ),
        )

        self.register_buffer(
            "memory_bank_seen",
            torch.zeros(
                self.num_classes,
                dtype=torch.long,
            ),
        )

        self.register_buffer(
            "class_anchors",
            torch.zeros(
                self.num_classes,
                self.projection_dim,
                dtype=torch.float32,
            ),
        )

        self.register_buffer(
            "class_anchor_valid",
            torch.zeros(
                self.num_classes,
                dtype=torch.bool,
            ),
        )

        self.register_buffer(
            "class_anchor_density",
            torch.zeros(
                self.num_classes,
                dtype=torch.float32,
            ),
        )

    @staticmethod
    def _extract_checkpoint_state(
        checkpoint
    ):
        if not isinstance(
            checkpoint,
            dict,
        ):
            raise TypeError(
                "checkpoint必须为字典"
            )

        for key in (
            "state_dict",
            "model",
            "model_state_dict",
        ):
            candidate = checkpoint.get(
                key
            )

            if isinstance(
                candidate,
                dict,
            ):
                state_dict = candidate
                break
        else:
            state_dict = checkpoint

        cleaned_state = {}

        for key, value in state_dict.items():
            if not torch.is_tensor(
                value
            ):
                continue

            cleaned_key = str(
                key
            )

            while cleaned_key.startswith(
                "module."
            ):
                cleaned_key = (
                    cleaned_key[
                        len("module.") :
                    ]
                )

            cleaned_state[
                cleaned_key
            ] = value

        if not cleaned_state:
            raise RuntimeError(
                "checkpoint中没有找到模型参数"
            )

        return cleaned_state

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
                "监督权重不存在："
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

        _load_result = self.student.load_state_dict(
            state_dict,
            strict=False,
        )

        # 从普通 PT-v3m2 监督 checkpoint 初始化 RAN 时，
        # 只允许新增加的 local_enhancer 参数缺失。
        _allowed_missing_prefixes = (
            "backbone.embedding.local_enhancer.",
        )

        _missing_keys = list(
            _load_result.missing_keys
        )
        _unexpected_keys = list(
            _load_result.unexpected_keys
        )

        _bad_missing_keys = [
            key
            for key in _missing_keys
            if not key.startswith(
                _allowed_missing_prefixes
            )
        ]

        if bool(strict) and (
            _bad_missing_keys
            or _unexpected_keys
        ):
            raise RuntimeError(
                "监督初始化 checkpoint 兼容审计失败："
                f"bad_missing={_bad_missing_keys}, "
                f"unexpected={_unexpected_keys}"
            )

        print(
            "[RAN checkpoint compatibility] "
            f"allowed_missing_count={len(_missing_keys)}, "
            f"bad_missing_count={len(_bad_missing_keys)}, "
            f"unexpected_count={len(_unexpected_keys)}"
        )

        # 保留原函数后续对 load_message 的使用。
        load_message = _load_result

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
                load_message
            ),
        }

    @staticmethod
    def _restore_point_feature(
        point
    ):
        if isinstance(
            point,
            torch.Tensor,
        ):
            return point

        if not isinstance(
            point,
            Point,
        ):
            raise TypeError(
                "不支持的backbone输出类型："
                f"{type(point)}"
            )

        while (
            "pooling_parent"
            in point.keys()
        ):
            if (
                "pooling_inverse"
                not in point.keys()
            ):
                raise RuntimeError(
                    "Point包含pooling_parent"
                    "但缺少pooling_inverse"
                )

            parent = point.pop(
                "pooling_parent"
            )

            inverse = point.pop(
                "pooling_inverse"
            )

            parent.feat = torch.cat(
                [
                    parent.feat,
                    point.feat[
                        inverse
                    ],
                ],
                dim=-1,
            )

            point = parent

        return point.feat

    def extract_feature(
        self,
        input_dict,
    ):
        point = Point(
            input_dict
        )

        backbone_output = (
            self.student.backbone(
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
                "点特征必须为二维张量，"
                f"实际为{feature.shape}"
            )

        if (
            feature.shape[1]
            != self.feature_dim
        ):
            raise RuntimeError(
                "点特征维度错误："
                f"{feature.shape[1]}"
                f" != {self.feature_dim}"
            )

        if not torch.isfinite(
            feature
        ).all():
            raise RuntimeError(
                "点特征包含NaN或Inf"
            )

        return feature

    def encode(
        self,
        input_dict,
    ):
        feature = self.extract_feature(
            input_dict
        )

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
            eps=1e-12,
        )

        if not torch.isfinite(
            seg_logits
        ).all():
            raise RuntimeError(
                "seg_logits包含NaN或Inf"
            )

        if not torch.isfinite(
            embedding
        ).all():
            raise RuntimeError(
                "embedding包含NaN或Inf"
            )

        return (
            feature,
            embedding,
            seg_logits,
        )


    @torch.no_grad()
    def reset_memory_bank(
        self
    ):
        self.memory_bank.zero_()
        self.memory_bank_ptr.zero_()
        self.memory_bank_count.zero_()
        self.memory_bank_seen.zero_()
        self.class_anchors.zero_()
        self.class_anchor_valid.zero_()
        self.class_anchor_density.zero_()

    @torch.no_grad()
    def update_memory_bank(
        self,
        embedding,
        labels,
        max_samples_per_class=None,
    ):
        if embedding.ndim != 2:
            raise ValueError(
                "embedding必须为二维，"
                f"实际为{embedding.shape}"
            )

        if (
            embedding.shape[1]
            != self.projection_dim
        ):
            raise ValueError(
                "embedding维度错误："
                f"{embedding.shape[1]}"
                f" != {self.projection_dim}"
            )

        labels = (
            labels.reshape(-1)
            .long()
        )

        if len(labels) != len(
            embedding
        ):
            raise ValueError(
                "embedding与labels长度"
                "不一致："
                f"{len(embedding)}"
                f" != {len(labels)}"
            )

        if (
            max_samples_per_class
            is None
        ):
            max_samples_per_class = (
                self.memory_samples_per_class
            )
        else:
            max_samples_per_class = int(
                max_samples_per_class
            )

        if (
            max_samples_per_class
            <= 0
        ):
            raise ValueError(
                "max_samples_per_class"
                "必须大于0"
            )

        embedding = F.normalize(
            embedding.detach().float(),
            p=2,
            dim=1,
            eps=1e-12,
        )

        valid_mask = (
            (
                labels
                != self.ignore_index
            )
            & (labels >= 0)
            & (
                labels
                < self.num_classes
            )
            & torch.isfinite(
                embedding
            ).all(dim=1)
        )

        embedding = embedding[
            valid_mask
        ]

        labels = labels[
            valid_mask
        ]

        inserted = {}

        for class_index in range(
            self.num_classes
        ):
            class_feature = embedding[
                labels == class_index
            ]

            if len(
                class_feature
            ) == 0:
                inserted[
                    class_index
                ] = 0
                continue

            if (
                len(class_feature)
                > max_samples_per_class
            ):
                selected = (
                    torch.randperm(
                        len(
                            class_feature
                        ),
                        device=(
                            class_feature.device
                        ),
                    )[
                        :max_samples_per_class
                    ]
                )

                class_feature = (
                    class_feature[
                        selected
                    ]
                )

            if (
                len(class_feature)
                > self.memory_bank_size
            ):
                class_feature = (
                    class_feature[
                        -self.memory_bank_size :
                    ]
                )

            number = int(
                len(class_feature)
            )

            pointer = int(
                self.memory_bank_ptr[
                    class_index
                ].item()
            )

            first_length = min(
                number,
                self.memory_bank_size
                - pointer,
            )

            self.memory_bank[
                class_index,
                pointer :
                pointer
                + first_length,
            ].copy_(
                class_feature[
                    :first_length
                ]
            )

            remaining = (
                number
                - first_length
            )

            if remaining > 0:
                self.memory_bank[
                    class_index,
                    :remaining,
                ].copy_(
                    class_feature[
                        first_length:
                    ]
                )

            new_pointer = (
                pointer
                + number
            ) % self.memory_bank_size

            old_count = int(
                self.memory_bank_count[
                    class_index
                ].item()
            )

            new_count = min(
                old_count
                + number,
                self.memory_bank_size,
            )

            self.memory_bank_ptr[
                class_index
            ] = new_pointer

            self.memory_bank_count[
                class_index
            ] = new_count

            self.memory_bank_seen[
                class_index
            ] += number

            inserted[
                class_index
            ] = number

        return inserted

    def get_class_memory(
        self,
        class_index,
    ):
        class_index = int(
            class_index
        )

        if not (
            0
            <= class_index
            < self.num_classes
        ):
            raise IndexError(
                "class_index越界："
                f"{class_index}"
            )

        count = int(
            self.memory_bank_count[
                class_index
            ].item()
        )

        return self.memory_bank[
            class_index,
            :count,
        ]

    @torch.no_grad()
    def estimate_class_anchor(
        self,
        class_index,
    ):
        class_index = int(
            class_index
        )

        memory = (
            self.get_class_memory(
                class_index
            )
        )

        memory_count = int(
            len(memory)
        )

        if memory_count == 0:
            return None, {
                "memory_count": 0,
                "candidate_count": 0,
                "density_k": 0,
                "anchor_topk": 0,
                "selected_density_mean": 0.0,
            }

        memory = F.normalize(
            memory.float(),
            p=2,
            dim=1,
            eps=1e-12,
        )

        if memory_count == 1:
            return memory[0], {
                "memory_count": 1,
                "candidate_count": 1,
                "density_k": 0,
                "anchor_topk": 1,
                "selected_density_mean": 0.0,
            }

        if (
            memory_count
            > self.density_max_candidates
        ):
            candidate_index = (
                torch.linspace(
                    0,
                    memory_count - 1,
                    steps=(
                        self.density_max_candidates
                    ),
                    device=memory.device,
                )
                .round()
                .long()
            )

            candidate = memory[
                candidate_index
            ]
        else:
            candidate = memory

        candidate_count = int(
            len(candidate)
        )

        neighbor_count = min(
            self.density_k,
            candidate_count - 1,
        )

        pairwise_distance = (
            torch.cdist(
                candidate,
                candidate,
                p=2,
            )
        )

        pairwise_distance.fill_diagonal_(
            float("inf")
        )

        nearest_distance = (
            torch.topk(
                pairwise_distance,
                k=neighbor_count,
                dim=1,
                largest=False,
                sorted=False,
            ).values
        )

        mean_neighbor_distance = (
            nearest_distance.mean(
                dim=1
            )
        )

        density = 1.0 / (
            mean_neighbor_distance
            + 1e-6
        )

        selected_count = min(
            self.anchor_topk,
            candidate_count,
        )

        top_density = torch.topk(
            density,
            k=selected_count,
            largest=True,
            sorted=False,
        )

        selected_feature = candidate[
            top_density.indices
        ]

        anchor = F.normalize(
            selected_feature.mean(
                dim=0
            ),
            p=2,
            dim=0,
            eps=1e-12,
        )

        selected_density_mean = float(
            top_density.values.mean()
            .item()
        )

        return anchor, {
            "memory_count": (
                memory_count
            ),
            "candidate_count": (
                candidate_count
            ),
            "density_k": (
                neighbor_count
            ),
            "anchor_topk": (
                selected_count
            ),
            "selected_density_mean": (
                selected_density_mean
            ),
        }

    @torch.no_grad()
    def refresh_anchors(
        self
    ):
        statistics = {}

        for class_index in range(
            self.num_classes
        ):
            anchor, class_statistics = (
                self.estimate_class_anchor(
                    class_index
                )
            )

            if anchor is None:
                self.class_anchors[
                    class_index
                ].zero_()

                self.class_anchor_valid[
                    class_index
                ] = False

                self.class_anchor_density[
                    class_index
                ] = 0.0
            else:
                self.class_anchors[
                    class_index
                ].copy_(anchor)

                self.class_anchor_valid[
                    class_index
                ] = True

                self.class_anchor_density[
                    class_index
                ] = (
                    class_statistics[
                        "selected_density_mean"
                    ]
                )

            statistics[
                class_index
            ] = class_statistics

        return statistics

    def memory_statistics(
        self
    ):
        return {
            "count": [
                int(value)
                for value
                in self.memory_bank_count
                .detach()
                .cpu()
                .tolist()
            ],
            "pointer": [
                int(value)
                for value
                in self.memory_bank_ptr
                .detach()
                .cpu()
                .tolist()
            ],
            "seen": [
                int(value)
                for value
                in self.memory_bank_seen
                .detach()
                .cpu()
                .tolist()
            ],
            "anchor_valid": [
                bool(value)
                for value
                in self.class_anchor_valid
                .detach()
                .cpu()
                .tolist()
            ],
            "anchor_density": [
                float(value)
                for value
                in self.class_anchor_density
                .detach()
                .cpu()
                .tolist()
            ],
        }

    def forward(
        self,
        input_dict,
        update_memory=False,
        return_embedding=False,
    ):
        (
            feature,
            embedding,
            seg_logits,
        ) = self.encode(
            input_dict
        )

        output = {
            "seg_logits": (
                seg_logits
            ),
        }

        if "segment" in input_dict:
            supervised_loss = (
                self.student.criteria(
                    seg_logits,
                    input_dict[
                        "segment"
                    ],
                )
            )

            output[
                "loss"
            ] = supervised_loss

            output[
                "supervised_loss"
            ] = supervised_loss

            if update_memory:
                inserted = (
                    self.update_memory_bank(
                        embedding,
                        input_dict[
                            "segment"
                        ],
                    )
                )

                self.refresh_anchors()

                output[
                    "memory_inserted"
                ] = inserted

        if return_embedding:
            output[
                "feature"
            ] = feature

            output[
                "embedding"
            ] = embedding

        return output
