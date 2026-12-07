"""Read XYZ point clouds with optional three-class labels."""

import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData


CLASS_NAMES = ("SoilPot", "Stem", "Leaf")
VOXEL_MM = 0.2


def read_cloud(path, *, labeled):
    with Path(path).open("rb") as stream:
        ply = PlyData.read(stream)
        if "vertex" not in ply:
            raise ValueError(f"{path}: expected a PLY vertex element")
        vertex = ply["vertex"].data
        names = set(vertex.dtype.names)
        xyz = {"x", "y", "z"}
        if not xyz.issubset(names) or not len(vertex):
            raise ValueError(f"{path}: expected nonempty x, y and z fields")
        coord = np.column_stack([vertex[key] for key in ("x", "y", "z")]).astype(np.float64)
        if not np.isfinite(coord).all():
            raise ValueError(f"{path}: coordinates must be finite")
        if not labeled:
            if names != xyz:
                raise ValueError(f"{path}: unlabeled vertices must contain only x, y and z")
            return coord, None
        if "label" not in names or not np.isin(vertex["label"], [0, 1, 2]).all():
            raise ValueError(f"{path}: label values must be 0, 1 or 2")
        return coord, vertex["label"].astype(np.int64)


def voxelize(coord, labels=None):
    """Pool XYZ centroids and majority labels in physical 0.2 mm voxels."""
    grid = np.floor((coord + 1e-6) / VOXEL_MM).astype(np.int64)
    cells, inverse, counts = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    num_cells = len(cells)
    mean = np.column_stack([
        np.bincount(inverse, weights=coord[:, axis], minlength=num_cells) / counts
        for axis in range(3)
    ])
    relative = cells - cells.min(axis=0)
    if relative.max() > np.iinfo(np.int32).max:
        raise ValueError("Voxel grid exceeds the supported coordinate range")
    data = {"coord": mean.astype(np.float32), "grid_coord": relative.astype(np.int32)}
    if labels is not None:
        priority = np.array([1, 2, 0])
        votes = np.column_stack([
            np.bincount(inverse[labels == label], minlength=num_cells) for label in priority
        ])
        data["segment"] = priority[votes.argmax(axis=1)]
    return data, inverse


def main():
    parser = argparse.ArgumentParser(description="Inspect labeled PumpkinNet PLY files")
    parser.add_argument("files", nargs="+", type=Path)
    for path in parser.parse_args().files:
        coord, labels = read_cloud(path, labeled=True)
        counts = np.bincount(labels, minlength=len(CLASS_NAMES))
        classes = ", ".join(f"{name} {n}" for name, n in zip(CLASS_NAMES, counts))
        print(f"{path.name}: {len(coord):,} points ({classes})")


if __name__ == "__main__":
    main()
