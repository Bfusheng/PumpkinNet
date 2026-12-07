"""Label-free XYZ features; coordinates/grids and point order stay untouched."""
import torch

XYZ_PROTOCOL = 'xyz_fullplant_mean_unit_radius'


def xyz_frame(coord):
    coord = torch.as_tensor(coord, dtype=torch.float32)
    if coord.ndim != 2 or coord.shape[1] != 3 or not len(coord) or not torch.isfinite(coord).all():
        raise ValueError('XYZ frame requires finite nonempty Nx3 coordinates')
    center = coord.mean(0, keepdim=True)
    radius = (coord-center).norm(dim=1).max().clamp_min(1e-6).reshape(1,1)
    return center, radius


def xyz_features(coord, offset=None, center=None, radius=None):
    # Same centering/unit-radius rule as the existing NormalizeCoord transform,
    # but apply it only to features, never to physical coordinates or grids.
    if coord.ndim != 2 or coord.shape[1] != 3 or not len(coord):
        raise ValueError('XYZ requires nonempty Nx3 coordinates')
    if not torch.isfinite(coord).all():
        raise ValueError('Non-finite XYZ coordinates')
    ends = [len(coord)] if offset is None else offset.detach().cpu().reshape(-1).tolist()
    if not ends or ends[-1] != len(coord):
        raise ValueError('XYZ offset does not cover the batch')
    if (center is None)!=(radius is None):
        raise ValueError('XYZ frame must contain both center and radius')
    if center is not None:
        if center.shape!=(len(ends),3) or radius.shape!=(len(ends),1) or not torch.isfinite(center).all() or not torch.isfinite(radius).all() or not torch.all(radius>0):
            raise ValueError('Invalid full-plant XYZ frame')
    feat = torch.empty_like(coord, dtype=torch.float32)
    start = 0
    for index,end in enumerate(ends):
        end = int(end)
        if end <= start:
            raise ValueError('XYZ offsets must increase')
        sample = coord[start:end].float()
        sample_center,sample_radius = xyz_frame(sample) if center is None else (center[index:index+1],radius[index:index+1])
        feat[start:end] = (sample - sample_center) / sample_radius
        start = end
    return feat
