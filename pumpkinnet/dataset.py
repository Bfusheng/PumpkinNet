"""Pointcept adapter for user-supplied labeled, unlabeled and validation PLYs."""

from pathlib import Path

import numpy as np
from pointcept.datasets.builder import DATASETS
from pointcept.datasets.defaults import DefaultDataset
from pointcept.datasets.transform import Collect, TRANSFORMS
from pointcept.utils.pumpkin_xyz_features import xyz_features, xyz_frame

from .ply import VOXEL_MM, read_cloud, voxelize


@TRANSFORMS.register_module()
class PumpkinNetCollect(Collect):
    def __call__(self, data_dict):
        data = super().__call__(data_dict)
        data["feat"] = xyz_features(
            data["coord"], data["offset"], data["xyz_center"], data["xyz_radius"]
        )
        return data


@DATASETS.register_module()
class PumpkinNetPlyDataset(DefaultDataset):
    def get_data_list(self):
        folder = Path(self.data_root) / self.split
        files = sorted(p for p in folder.glob("*.ply") if p.is_file())
        if not files:
            raise FileNotFoundError(f"No PLY files in {folder}")
        return files

    def get_data_name(self, index):
        return self.data_list[index % len(self.data_list)].stem

    def get_data(self, index):
        path = self.data_list[index % len(self.data_list)]
        unlabeled = self.split == "train/unlabeled"
        coord, labels = read_cloud(path, labeled=not unlabeled)
        data, inverse = voxelize(coord, labels)
        center, radius = xyz_frame(data["coord"])
        data["xyz_center"] = center.numpy()
        data["xyz_radius"] = radius.numpy()
        if unlabeled and len(data["coord"]) > 160_000:
            selected = np.sort(np.random.choice(len(data["coord"]), size=160_000, replace=False))
            data["coord"] = data["coord"][selected]
            data["grid_coord"] = data["grid_coord"][selected]
            data["grid_coord"] -= data["grid_coord"].min(axis=0, keepdims=True)
        if self.split == "val":
            data["inverse"] = inverse
            data["origin_segment"] = labels
            data["name"] = path.stem
        return data


def split_config(data_root, split):
    keys = ["coord", "grid_coord", "xyz_center", "xyz_radius"]
    if split != "train/unlabeled":
        keys.append("segment")
    transforms = []
    if split == "train/labeled":
        transforms.extend([
            dict(type="SphereCrop", point_max=60_000, mode="random"),
            dict(type="GridSample", grid_size=VOXEL_MM, hash_type="fnv",
                 mode="train", return_grid_coord=True),
        ])
    if split == "val":
        keys.extend(["inverse", "origin_segment", "name"])
    transforms.extend([dict(type="ToTensor"), dict(type="PumpkinNetCollect", keys=keys)])
    return dict(type="PumpkinNetPlyDataset", data_root=str(data_root), split=split,
                transform=transforms, test_mode=False, ignore_index=-1, loop=1)
