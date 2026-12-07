"""
Geometry-aware dual-view extension for Pumpkin DDSemi v2.

The previous dual-view implementation perturbed coord but kept grid_coord
unchanged. SpUNet-v1m1 consumes grid_coord, feat and offset, so coord-only
jitter does not alter the sparse convolution geometry.

This module applies lattice-preserving D4 transforms:
- rotations of 0, 90, 180 and 270 degrees in the XY plane;
- optional reflection combined with those rotations.

Properties:
1. Point order is unchanged.
2. Point count is unchanged.
3. Integer sparse coordinates remain integer.
4. The transform is bijective, so no new voxel collision is introduced.
5. Two views use different geometric transforms.
"""

from __future__ import annotations

import torch

from .builder import MODELS
from pointcept.utils.pumpkin_xyz_features import XYZ_PROTOCOL, xyz_features
from .pumpkin_ddsemi_dual_view_v2 import (
    PumpkinDDSemiDualViewSegmentorV2,
)


@MODELS.register_module(
    "PumpkinDDSemiDualViewGeomSegmentorV2"
)
class PumpkinDDSemiDualViewGeomSegmentorV2(
    PumpkinDDSemiDualViewSegmentorV2
):
    def __init__(
        self,
        *args,
        enable_grid_geometry=True,
        allow_xy_reflection=True,
        input_feature_mode="color3",
        **kwargs,
    ):
        super().__init__(
            *args,
            **kwargs,
        )

        self.enable_grid_geometry = bool(
            enable_grid_geometry
        )

        self.allow_xy_reflection = bool(
            allow_xy_reflection
        )
        if input_feature_mode not in ("color3", XYZ_PROTOCOL):
            raise ValueError("Unsupported input feature mode")
        self.input_feature_mode = input_feature_mode

    @staticmethod
    def _offset_ranges(
        offset,
        total_points,
    ):
        if not isinstance(
            offset,
            torch.Tensor,
        ):
            raise TypeError(
                "offset必须为torch.Tensor"
            )

        end_list = [
            int(value)
            for value
            in offset.detach()
            .cpu()
            .reshape(-1)
            .tolist()
        ]

        if not end_list:
            raise RuntimeError(
                "offset不能为空"
            )

        if end_list[-1] != int(
            total_points
        ):
            raise RuntimeError(
                "offset末值与点数不一致："
                f"{end_list[-1]} != {total_points}"
            )

        ranges = []
        start = 0

        for end in end_list:
            if end <= start:
                raise RuntimeError(
                    "offset不是严格递增序列："
                    f"start={start}, end={end}"
                )

            ranges.append(
                (
                    start,
                    end,
                )
            )

            start = end

        return ranges

    def _number_of_transform_codes(
        self,
    ):
        return (
            8
            if self.allow_xy_reflection
            else 4
        )

    def _sample_transform_codes(
        self,
        number_samples,
        device,
    ):
        number_codes = (
            self._number_of_transform_codes()
        )

        first_codes = torch.randint(
            low=0,
            high=number_codes,
            size=(number_samples,),
            device=device,
            dtype=torch.long,
        )

        # 第二视图相对第一视图至少偏移一个群元素，
        # 保证每个样本的两种几何变换不同。
        offsets = torch.randint(
            low=1,
            high=number_codes,
            size=(number_samples,),
            device=device,
            dtype=torch.long,
        )

        second_codes = (
            first_codes
            + offsets
        ) % number_codes

        return (
            first_codes,
            second_codes,
        )

    @staticmethod
    def _rotation_matrix(
        rotation_index,
        device,
    ):
        # CUDA不支持Long类型矩阵乘法，因此变换矩阵使用float32。
        # D4矩阵只包含-1、0、1，float32可以精确表示。
        matrices = torch.tensor(
            [
                [
                    [1, 0],
                    [0, 1],
                ],
                [
                    [0, -1],
                    [1, 0],
                ],
                [
                    [-1, 0],
                    [0, -1],
                ],
                [
                    [0, 1],
                    [-1, 0],
                ],
            ],
            dtype=torch.float32,
            device=device,
        )

        return matrices[
            int(rotation_index)
        ]

    def _transform_matrix_from_code(
        self,
        code,
        device,
    ):
        code = int(
            code
        )

        number_codes = (
            self._number_of_transform_codes()
        )

        if not (
            0
            <= code
            < number_codes
        ):
            raise ValueError(
                "几何变换编号越界："
                f"{code}"
            )

        rotation_index = (
            code % 4
        )

        matrix = (
            self._rotation_matrix(
                rotation_index,
                device,
            )
        )

        reflection_enabled = (
            self.allow_xy_reflection
            and code >= 4
        )

        if reflection_enabled:
            reflection = torch.tensor(
                [
                    [-1, 0],
                    [0, 1],
                ],
                dtype=torch.float32,
                device=device,
            )

            matrix = (
                reflection
                @ matrix
            )

        return matrix

    def _apply_transform_codes(
        self,
        view,
        transform_codes,
    ):
        if not self.enable_grid_geometry:
            return view

        coord = view[
            "coord"
        ].float().clone()

        original_grid_dtype = (
            view["grid_coord"].dtype
        )

        grid_coord = view[
            "grid_coord"
        ].long().clone()

        if coord.ndim != 2 or coord.shape[1] != 3:
            raise RuntimeError(
                "coord形状错误："
                f"{coord.shape}"
            )

        if (
            grid_coord.ndim != 2
            or grid_coord.shape[1] != 3
        ):
            raise RuntimeError(
                "grid_coord形状错误："
                f"{grid_coord.shape}"
            )

        if len(coord) != len(
            grid_coord
        ):
            raise RuntimeError(
                "coord与grid_coord长度不一致"
            )

        ranges = self._offset_ranges(
            view["offset"],
            len(coord),
        )

        if len(transform_codes) != len(
            ranges
        ):
            raise RuntimeError(
                "变换编号数量与batch数量不一致"
            )

        for sample_index, (
            start,
            end,
        ) in enumerate(ranges):
            matrix_long = (
                self._transform_matrix_from_code(
                    transform_codes[
                        sample_index
                    ].item(),
                    coord.device,
                )
            )

            matrix_float = (
                matrix_long.to(
                    dtype=coord.dtype
                )
            )

            # 浮点坐标围绕当前植株XY中心进行刚性变换。
            sample_coord_xy = coord[
                start:end,
                :2,
            ]

            center_xy = (
                sample_coord_xy.mean(
                    dim=0,
                    keepdim=True,
                )
            )

            if self.input_feature_mode == XYZ_PROTOCOL:
                # The same rigid transform moves the full-plant reference frame,
                # even when this input contains only a crop/sample of that plant.
                frame_xy = view["xyz_center"][sample_index, :2].clone()
                view["xyz_center"][sample_index, :2] = (
                    (frame_xy-center_xy[0]) @ matrix_float.transpose(0,1) + center_xy[0]
                )

            transformed_coord_xy = (
                (
                    sample_coord_xy
                    - center_xy
                )
                @ matrix_float.transpose(
                    0,
                    1,
                )
                + center_xy
            )

            coord[
                start:end,
                :2,
            ] = transformed_coord_xy

            # 稀疏格点使用完全相同的整数变换。
            sample_grid = grid_coord[
                start:end
            ].clone()

            # CUDA不实现Long矩阵乘法。先转换为float32完成
            # D4刚性变换，再四舍五入恢复精确整数格点。
            transformed_grid_xy = (
                sample_grid[
                    :,
                    :2,
                ].to(
                    dtype=matrix_long.dtype
                )
                @ matrix_long.transpose(
                    0,
                    1,
                )
            ).round().long()

            sample_grid[
                :,
                :2,
            ] = transformed_grid_xy

            # 重新平移到非负整数空间，不改变相对距离。
            sample_grid = (
                sample_grid
                - sample_grid.min(
                    dim=0,
                    keepdim=True,
                ).values
            )

            if torch.any(
                sample_grid < 0
            ):
                raise RuntimeError(
                    "几何变换后仍存在负grid_coord"
                )

            grid_coord[
                start:end
            ] = sample_grid

        view[
            "coord"
        ] = coord

        view[
            "grid_coord"
        ] = grid_coord.to(
            dtype=original_grid_dtype
        )

        return view

    def _make_view_with_codes(
        self,
        input_dict,
        transform_codes,
    ):
        if self.input_feature_mode == XYZ_PROTOCOL:
            view = self._clone_input_dict(input_dict)
            if self.view_coord_jitter_std > 0:
                view["coord"] = (view["coord"].float()
                                 + torch.randn_like(view["coord"].float())
                                 * self.view_coord_jitter_std)
            view = self._apply_transform_codes(view, transform_codes)
            # XYZ must follow the transformed coordinates, not stale RGB or
            # the original view. Feature noise/masking never deletes points.
            feature = xyz_features(view["coord"], view["offset"], view["xyz_center"], view["xyz_radius"])
            if self.view_feature_noise_std > 0:
                feature = feature + torch.randn_like(feature) * self.view_feature_noise_std
            if self.view_feature_drop_prob > 0:
                drop = torch.rand(len(feature), device=feature.device) < self.view_feature_drop_prob
                feature[drop] = 0.
            view["feat"] = feature
            return view

        # 先复用原双视图中的颜色噪声、
        # 特征遮挡和coord轻微扰动。
        view = super()._make_corresponding_view(
            input_dict
        )

        # 再将刚性变换同时作用到coord和grid_coord。
        view = self._apply_transform_codes(
            view,
            transform_codes,
        )

        return view

    def build_dual_views(
        self,
        input_dict,
    ):
        if "offset" not in input_dict:
            raise KeyError(
                "无标签输入缺少offset"
            )

        ranges = self._offset_ranges(
            input_dict["offset"],
            len(input_dict["feat"]),
        )

        (
            first_codes,
            second_codes,
        ) = self._sample_transform_codes(
            number_samples=len(ranges),
            device=input_dict[
                "grid_coord"
            ].device,
        )

        view1 = self._make_view_with_codes(
            input_dict,
            first_codes,
        )

        view2 = self._make_view_with_codes(
            input_dict,
            second_codes,
        )

        if (
            view1["feat"].shape
            != view2["feat"].shape
        ):
            raise RuntimeError(
                "双视图feat形状不一致"
            )

        if (
            view1["coord"].shape
            != view2["coord"].shape
        ):
            raise RuntimeError(
                "双视图coord形状不一致"
            )

        if (
            view1["grid_coord"].shape
            != view2["grid_coord"].shape
        ):
            raise RuntimeError(
                "双视图grid_coord形状不一致"
            )

        if not torch.equal(
            view1["offset"],
            view2["offset"],
        ):
            raise RuntimeError(
                "双视图offset不一致"
            )

        return (
            view1,
            view2,
        )
