#!/usr/bin/env python
# -*- coding:utf-8 -*-

import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from .utils import (
    apply_aug,
    build_norm_args,
    demfile_io,
    norm_args_to_tensor,
    normalize_by_args,
    sample_aug_params,
)


class DEMDataset(Dataset):
    """Basic DEM dataset for single-folder loading."""

    SUPPORTED_SUFFIXES = (".tif", ".tiff", ".dem", ".npy")

    def __init__(
        self,
        root_path,
        split_file=None,
        split_key=None,
        first_k=None,
        repeat=1,
        cache="none",
        normalize=True,
        epsilon=1e-10,
    ):
        self.root_path = root_path
        self.repeat = repeat
        self.cache = cache
        self.normalize = normalize
        self.epsilon = epsilon

        if split_file is None:
            filenames = sorted(os.listdir(root_path))
            filenames = [f for f in filenames if f.lower().endswith(self.SUPPORTED_SUFFIXES)]
        else:
            with open(split_file, "r", encoding="utf-8") as f:
                split_info = json.load(f)
            if split_key not in split_info:
                raise KeyError(f"split_key '{split_key}' not found in split file: {split_file}")
            filenames = split_info[split_key]

        if first_k is not None:
            filenames = filenames[:first_k]

        self.filenames = list(filenames)
        self.files = []
        for filename in self.filenames:
            file_path = os.path.join(root_path, filename)
            if not os.path.isfile(file_path):
                raise FileNotFoundError(f"Missing DEM file: {file_path}")

            if cache == "none":
                self.files.append(file_path)
            elif cache == "in_memory":
                self.files.append(self._load_dem(file_path))
            else:
                raise ValueError(f"Unsupported cache mode: {cache}")

    def _load_dem(self, file_path):
        dem_data = demfile_io(file_path)

        if self.normalize:
            args = build_norm_args(dem_data, mode="minmax", epsilon=self.epsilon)
            dem_data = normalize_by_args(dem_data, args)
            norm_args = [args["scale"], args["bias"]]
        else:
            norm_args = [1.0, 0.0]

        dem_tensor = transforms.ToTensor()(dem_data.astype(np.float32))
        return {
            "dem": dem_tensor,
            "norm_args": torch.tensor(norm_args, dtype=torch.float32),
            "filename": os.path.basename(file_path),
        }

    def __len__(self):
        return len(self.files) * self.repeat

    def __getitem__(self, idx):
        idx = idx % len(self.files)
        if self.cache == "none":
            return self._load_dem(self.files[idx])
        return self.files[idx]


class PairedDEMDataset(Dataset):
    """
    Paired LR-HR dataset with optional residual guidance.

    Key points:
    - LR/HR can share one normalization space (recommended for SR supervision).
    - Residual can use its own normalization mode.
    - LR/HR/Residual augmentations are always synchronized.
    """

    def __init__(
        self,
        root_path_lr,
        root_path_hr,
        root_path_residual=None,
        split_file=None,
        split_key=None,
        augment=False,
        sr_scale=4,
        norm_mode_lrhr="hr_minmax",
        norm_mode_residual="zscore",
        residual_percentile=99.0,
        residual_clip=None,
        global_lrhr_norm_args=None,
        global_residual_norm_args=None,
        include_raw=True,
        check_pairs=True,
        **kwargs,
    ):
        self.augment = augment
        self.use_residual = root_path_residual is not None
        self.sr_scale = int(sr_scale)

        self.norm_mode_lrhr = str(norm_mode_lrhr).lower()
        self.norm_mode_residual = str(norm_mode_residual).lower()
        self.residual_percentile = float(residual_percentile)
        self.residual_clip = residual_clip
        self.global_lrhr_norm_args = global_lrhr_norm_args
        self.global_residual_norm_args = global_residual_norm_args
        self.include_raw = include_raw

        self.dataset_lr = DEMDataset(
            root_path=root_path_lr,
            split_file=split_file,
            split_key=split_key,
            normalize=False,
            **kwargs,
        )
        self.dataset_hr = DEMDataset(
            root_path=root_path_hr,
            split_file=split_file,
            split_key=split_key,
            normalize=False,
            **kwargs,
        )
        if self.use_residual:
            self.dataset_residual = DEMDataset(
                root_path=root_path_residual,
                split_file=split_file,
                split_key=split_key,
                normalize=False,
                **kwargs,
            )

        if check_pairs:
            self._validate_pairs()

    def _validate_pairs(self):
        n_lr = len(self.dataset_lr.filenames)
        n_hr = len(self.dataset_hr.filenames)
        if n_lr != n_hr:
            raise ValueError(f"LR/HR size mismatch: lr={n_lr}, hr={n_hr}")

        for i, (name_lr, name_hr) in enumerate(zip(self.dataset_lr.filenames, self.dataset_hr.filenames)):
            if name_lr != name_hr:
                raise ValueError(f"LR/HR filename mismatch at idx={i}: {name_lr} vs {name_hr}")

        if self.use_residual:
            n_res = len(self.dataset_residual.filenames)
            if n_lr != n_res:
                raise ValueError(f"LR/Residual size mismatch: lr={n_lr}, residual={n_res}")
            for i, (name_lr, name_res) in enumerate(zip(self.dataset_lr.filenames, self.dataset_residual.filenames)):
                if name_lr != name_res:
                    raise ValueError(f"LR/Residual filename mismatch at idx={i}: {name_lr} vs {name_res}")

    def _get_lrhr_norm_args(self, hr_np):
        mode = self.norm_mode_lrhr
        if mode == "hr_minmax":
            return build_norm_args(hr_np, mode="minmax")
        if mode == "none":
            return {"mode": "none"}
        if mode == "global_minmax":
            if self.global_lrhr_norm_args is None:
                raise ValueError("norm_mode_lrhr='global_minmax' requires global_lrhr_norm_args.")
            if self.global_lrhr_norm_args.get("mode") != "minmax":
                raise ValueError("global_lrhr_norm_args must contain mode='minmax'.")
            return self.global_lrhr_norm_args
        raise ValueError(f"Unsupported norm_mode_lrhr: {self.norm_mode_lrhr}")

    def _get_residual_norm_args(self, residual_np, lrhr_norm_args):
        mode = self.norm_mode_residual

        if mode == "shared_hr":
            return lrhr_norm_args
        if mode == "none":
            return {"mode": "none"}

        if mode in ["minmax", "zscore", "symmetric"]:
            return build_norm_args(
                residual_np,
                mode=mode,
                percentile=self.residual_percentile,
            )

        if mode in ["global_minmax", "global_zscore", "global_symmetric"]:
            if self.global_residual_norm_args is None:
                raise ValueError(
                    f"norm_mode_residual='{mode}' requires global_residual_norm_args."
                )
            expected_mode = mode.removeprefix("global_")
            if self.global_residual_norm_args.get("mode") != expected_mode:
                raise ValueError(
                    f"global_residual_norm_args mode must be '{expected_mode}' for {mode}."
                )
            return self.global_residual_norm_args

        raise ValueError(f"Unsupported norm_mode_residual: {self.norm_mode_residual}")

    def __len__(self):
        return len(self.dataset_lr)

    def __getitem__(self, idx):
        lr_data = self.dataset_lr[idx]
        hr_data = self.dataset_hr[idx]

        dem_lr_raw = lr_data["dem"]
        dem_hr_raw = hr_data["dem"]

        hr_np = dem_hr_raw.squeeze(0).numpy()
        lr_np = dem_lr_raw.squeeze(0).numpy()

        lrhr_norm_args = self._get_lrhr_norm_args(hr_np)
        hr_norm = normalize_by_args(hr_np, lrhr_norm_args)
        lr_norm = normalize_by_args(lr_np, lrhr_norm_args)

        dem_lr = torch.from_numpy(lr_norm).unsqueeze(0).float()
        dem_hr = torch.from_numpy(hr_norm).unsqueeze(0).float()

        lr_h, lr_w = dem_lr.shape[-2:]
        hr_h, hr_w = dem_hr.shape[-2:]
        if hr_h != lr_h * self.sr_scale or hr_w != lr_w * self.sr_scale:
            raise ValueError(
                f"Unexpected SR scale for {lr_data['filename']}: "
                f"LR={lr_h}x{lr_w}, HR={hr_h}x{hr_w}, expected scale={self.sr_scale}"
            )

        if self.use_residual:
            residual_data = self.dataset_residual[idx]
            residual_raw = residual_data["dem"]
            residual_np = residual_raw.squeeze(0).numpy()

            res_norm_args = self._get_residual_norm_args(residual_np, lrhr_norm_args)
            residual_norm = normalize_by_args(
                residual_np,
                res_norm_args,
                clip=self.residual_clip,
            )
            residual_tensor = torch.from_numpy(residual_norm).unsqueeze(0).float()

            res_h, res_w = residual_tensor.shape[-2:]
            is_lr_aligned = (res_h == lr_h and res_w == lr_w)
            is_hr_aligned = (res_h == hr_h and res_w == hr_w)
            if not (is_lr_aligned or is_hr_aligned):
                raise ValueError(
                    f"Residual size mismatch for {lr_data['filename']}: "
                    f"LR={lr_h}x{lr_w}, HR={hr_h}x{hr_w}, residual={res_h}x{res_w}. "
                    "Residual must match LR or HR size."
                )

        if self.augment:
            aug_params = sample_aug_params(p=0.5)
            dem_lr = apply_aug(dem_lr, aug_params)
            dem_hr = apply_aug(dem_hr, aug_params)
            if self.use_residual:
                residual_tensor = apply_aug(residual_tensor, aug_params)

        result = {
            "dem_lr": dem_lr,
            "dem_hr": dem_hr,
            # Backward compatible for existing scripts expecting [scale, bias]
            # while exposing full generic args in norm_args_ex.
            "norm_args": norm_args_to_tensor(lrhr_norm_args)[1:3],
            "norm_args_ex": norm_args_to_tensor(lrhr_norm_args),
            "filename": lr_data["filename"],
        }

        if self.include_raw:
            result["dem_lr_raw"] = dem_lr_raw.float()
            result["dem_hr_raw"] = dem_hr_raw.float()

        if self.use_residual:
            result["residual"] = residual_tensor
            result["residual_norm_args_ex"] = norm_args_to_tensor(res_norm_args)
            if self.include_raw:
                result["residual_raw"] = residual_raw.float()

        return result
