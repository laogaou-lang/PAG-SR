#!/usr/bin/env python
# -*- coding:utf-8 -*-

import imageio
import numpy as np
import torch
from torchvision import transforms


def demfile_io(dem_file: str):
    """Read DEM data from tif/tiff/dem/npy."""
    file_suffix = dem_file.split(".")[-1].lower()
    if file_suffix in ["tif", "tiff"]:
        dem_data = imageio.imread(dem_file)
    elif file_suffix == "dem":
        dem_data = np.loadtxt(dem_file, dtype=np.float32, delimiter=",")
    elif file_suffix == "npy":
        dem_data = np.load(dem_file)
    else:
        raise ValueError(f"Unsupported file format: {file_suffix}")
    return dem_data.astype(np.float32)


def _finite_values(data: np.ndarray) -> np.ndarray:
    vals = data[np.isfinite(data)]
    if vals.size == 0:
        raise ValueError("DEM contains no finite values.")
    return vals


def build_norm_args(data, mode="minmax", epsilon=1.0e-10, percentile=99.0):
    """
    Build normalization arguments from data.

    Args:
        data: numpy array used for statistics.
        mode: one of ['minmax', 'zscore', 'symmetric', 'none'].
        epsilon: numerical stability.
        percentile: used by symmetric mode.
    """
    arr = np.asarray(data, dtype=np.float32)
    mode = str(mode).lower()

    if mode == "none":
        return {"mode": "none"}

    vals = _finite_values(arr)
    if mode == "minmax":
        bias = float(np.min(vals))
        scale = float(np.max(vals) - bias + epsilon)
        return {"mode": "minmax", "scale": scale, "bias": bias}
    if mode == "zscore":
        mean = float(np.mean(vals))
        std = float(np.std(vals) + epsilon)
        return {"mode": "zscore", "mean": mean, "std": std}
    if mode == "symmetric":
        amp = float(np.percentile(np.abs(vals), percentile) + epsilon)
        return {"mode": "symmetric", "amp": amp}
    raise ValueError(f"Unsupported normalization mode: {mode}")


def normalize_by_args(data, norm_args, clip=None):
    """Normalize data using provided normalization args dict."""
    arr = np.asarray(data, dtype=np.float32)
    mode = norm_args["mode"]

    if mode == "none":
        out = arr
    elif mode == "minmax":
        out = (arr - norm_args["bias"]) / norm_args["scale"]
    elif mode == "zscore":
        out = (arr - norm_args["mean"]) / norm_args["std"]
    elif mode == "symmetric":
        out = arr / norm_args["amp"]
    else:
        raise ValueError(f"Unsupported normalization mode: {mode}")

    if clip is not None:
        lo, hi = clip
        out = np.clip(out, lo, hi)
    return out.astype(np.float32)


def denormalize_by_args(data, norm_args):
    """Inverse transform for normalize_by_args."""
    arr = np.asarray(data, dtype=np.float32)
    mode = norm_args["mode"]

    if mode == "none":
        return arr
    if mode == "minmax":
        return (arr * norm_args["scale"] + norm_args["bias"]).astype(np.float32)
    if mode == "zscore":
        return (arr * norm_args["std"] + norm_args["mean"]).astype(np.float32)
    if mode == "symmetric":
        return (arr * norm_args["amp"]).astype(np.float32)
    raise ValueError(f"Unsupported normalization mode: {mode}")


def norm_args_to_tensor(norm_args):
    """
    Convert norm args dict to tensor for dataloader collation.

    Layout:
        minmax    -> [0, scale, bias, 0]
        zscore    -> [1, std, mean, 0]
        symmetric -> [2, amp, 0, 0]
        none      -> [3, 1, 0, 0]
    """
    mode = norm_args["mode"]
    if mode == "minmax":
        return torch.tensor([0.0, norm_args["scale"], norm_args["bias"], 0.0], dtype=torch.float32)
    if mode == "zscore":
        return torch.tensor([1.0, norm_args["std"], norm_args["mean"], 0.0], dtype=torch.float32)
    if mode == "symmetric":
        return torch.tensor([2.0, norm_args["amp"], 0.0, 0.0], dtype=torch.float32)
    if mode == "none":
        return torch.tensor([3.0, 1.0, 0.0, 0.0], dtype=torch.float32)
    raise ValueError(f"Unsupported normalization mode: {mode}")


def tensor_to_norm_args(norm_args_tensor):
    """Inverse transform for norm_args_to_tensor."""
    t = norm_args_tensor.detach().cpu().float()
    mode_id = int(round(float(t[0].item())))
    p1 = float(t[1].item())
    p2 = float(t[2].item())

    if mode_id == 0:
        return {"mode": "minmax", "scale": p1, "bias": p2}
    if mode_id == 1:
        return {"mode": "zscore", "std": p1, "mean": p2}
    if mode_id == 2:
        return {"mode": "symmetric", "amp": p1}
    if mode_id == 3:
        return {"mode": "none"}
    raise ValueError(f"Unsupported norm mode id: {mode_id}")


# Backward-compatible helpers used by existing scripts.
def dem2one(dem_data, epsilon=1.0e-10):
    args = build_norm_args(dem_data, mode="minmax", epsilon=epsilon)
    normalized = normalize_by_args(dem_data, args)
    return normalized, [args["scale"], args["bias"]]


def denormalize_dem(normalized, scale, bias):
    return normalized * scale + bias


def resize_fn(img, size, method="bicubic"):
    if method == "bicubic":
        interpolation = transforms.InterpolationMode.BICUBIC
    elif method == "bilinear":
        interpolation = transforms.InterpolationMode.BILINEAR
    elif method == "nearest":
        interpolation = transforms.InterpolationMode.NEAREST
    else:
        raise ValueError(f"Unsupported interpolation method: {method}")
    return transforms.Resize(size, interpolation, antialias=True)(img)


def sample_aug_params(p=0.5):
    """Sample one augmentation config and reuse it for all paired tensors."""
    return {
        "flip_w": bool(np.random.random() < p),
        "flip_h": bool(np.random.random() < p),
        "rot_k": int(np.random.randint(0, 4)),
    }


def apply_aug(tensor, aug_params):
    """Apply augmentation params to tensor [C,H,W] or [N,C,H,W]."""
    x = tensor
    if aug_params.get("flip_w", False):
        x = torch.flip(x, dims=[-1])
    if aug_params.get("flip_h", False):
        x = torch.flip(x, dims=[-2])
    k = int(aug_params.get("rot_k", 0))
    if k:
        x = torch.rot90(x, k, dims=[-2, -1])
    return x


def random_flip(dem_lr, dem_hr, p=0.5):
    aug_params = sample_aug_params(p=p)
    aug_params["rot_k"] = 0
    return apply_aug(dem_lr, aug_params), apply_aug(dem_hr, aug_params)


def random_rotate(dem_lr, dem_hr):
    aug_params = {"flip_w": False, "flip_h": False, "rot_k": int(np.random.randint(0, 4))}
    return apply_aug(dem_lr, aug_params), apply_aug(dem_hr, aug_params)
