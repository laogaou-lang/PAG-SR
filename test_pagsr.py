#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Test the prior-guided PAGSR (PRPF) model trained by train_pagsr.py."""

import argparse
import importlib.util
import logging
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import PairedDEMDataset


def load_pagsr_prpf(filename="PAGSR_PRPF_model.py"):
    model_path = os.path.join(os.path.dirname(__file__), filename)
    spec = importlib.util.spec_from_file_location("pagsr_prpf_module", model_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load PAGSR/PRPF module from: {model_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hasattr(module, "make_pagsr_prpf"):
        return module.make_pagsr_prpf
    return module.make_edsr_baseline


def resolve_split_dirs(data_root, split):
    split_root = os.path.join(data_root, split)
    candidates = {
        "lr": [os.path.join(split_root, "lr_patches"), os.path.join(split_root, "lr")],
        "hr": [os.path.join(split_root, "hr_patches"), os.path.join(split_root, "hr")],
        "residual": [
            os.path.join(split_root, "residual_patches"),
            os.path.join(split_root, "residual"),
            os.path.join(split_root, "correction_patches"),
            os.path.join(split_root, "correction"),
        ],
    }
    resolved = {
        name: next((path for path in paths if os.path.isdir(path)), None)
        for name, paths in candidates.items()
    }
    for name, path in resolved.items():
        if path is None:
            raise FileNotFoundError(
                f"Missing {name.upper()} folder for split='{split}'. Expected one of: "
                + ", ".join(candidates[name])
            )
    return resolved["lr"], resolved["hr"], resolved["residual"]


def build_dataset(data_root, split, scale, norm_mode_lrhr="hr_minmax",
                  norm_mode_residual="symmetric", residual_percentile=99.0,
                  global_lrhr_norm_args=None, global_residual_norm_args=None):
    lr_root, hr_root, residual_root = resolve_split_dirs(data_root, split)
    return PairedDEMDataset(
        root_path_lr=lr_root,
        root_path_hr=hr_root,
        root_path_residual=residual_root,
        augment=False,
        sr_scale=scale,
        norm_mode_lrhr=norm_mode_lrhr,
        norm_mode_residual=norm_mode_residual,
        residual_percentile=residual_percentile,
        global_lrhr_norm_args=global_lrhr_norm_args,
        global_residual_norm_args=global_residual_norm_args,
        include_raw=True,
        check_pairs=True,
    )


def predict_output(model, dem_lr, residual_prior):
    output = model(dem_lr, residual_prior)
    if not isinstance(output, dict) or "pred" not in output:
        raise TypeError("PAGSR must return a dictionary containing 'pred'.")
    return output["pred"]


def slope_aspect_maps(dem, pixel_size_x=1.0, pixel_size_y=1.0, z_factor=1.0):
    """Compute slope and aspect in degrees with the original Horn 3x3 method."""
    if dem.ndim != 2 or dem.shape[0] < 3 or dem.shape[1] < 3:
        raise ValueError(f"DEM must be a 2D array of at least 3x3, got {dem.shape}.")
    dx = max(float(pixel_size_x), 1.0e-12)
    dy = max(float(pixel_size_y), 1.0e-12)
    zf = float(z_factor)
    a, b, c = dem[:-2, :-2], dem[:-2, 1:-1], dem[:-2, 2:]
    d, f = dem[1:-1, :-2], dem[1:-1, 2:]
    g, h, i = dem[2:, :-2], dem[2:, 1:-1], dem[2:, 2:]
    dzdx = ((c + 2.0 * f + i) - (a + 2.0 * d + g)) * (zf / (8.0 * dx))
    dzdy = ((g + 2.0 * h + i) - (a + 2.0 * b + c)) * (zf / (8.0 * dy))
    slope = np.degrees(np.arctan(np.sqrt(dzdx ** 2 + dzdy ** 2) + 1.0e-12))
    aspect = (np.degrees(np.arctan2(dzdy, -dzdx)) + 360.0) % 360.0
    return slope.astype(np.float32), aspect.astype(np.float32)


def terrain_error_sums(pred_raw, target_raw, pixel_size_x, pixel_size_y, z_factor):
    pred_slope, pred_aspect = slope_aspect_maps(
        pred_raw, pixel_size_x, pixel_size_y, z_factor
    )
    target_slope, target_aspect = slope_aspect_maps(
        target_raw, pixel_size_x, pixel_size_y, z_factor
    )
    slope_error = pred_slope - target_slope
    # Circular angle difference: 359 degrees and 1 degree differ by 2 degrees.
    aspect_error = (pred_aspect - target_aspect + 180.0) % 360.0 - 180.0
    return {
        "slope_sq": float(np.sum(slope_error ** 2)),
        "slope_abs": float(np.sum(np.abs(slope_error))),
        "aspect_sq": float(np.sum(aspect_error ** 2)),
        "aspect_abs": float(np.sum(np.abs(aspect_error))),
        "pixels": int(slope_error.size),
    }


def compute_rmse(pred, target):
    return float(torch.sqrt(torch.mean((pred - target) ** 2)))


def compute_mae(pred, target):
    return float(torch.mean(torch.abs(pred - target)))


def load_checkpoint_config(checkpoint):
    if "model_state_dict" not in checkpoint or "config" not in checkpoint:
        raise ValueError("Checkpoint must be created by the current train_pagsr.py.")
    saved = checkpoint["config"]
    state_dict = checkpoint["model_state_dict"]

    n_resblocks = int(saved["n_resblocks"])
    fusion_blocks = saved.get("fusion_blocks")
    if fusion_blocks is None:
        # Backward compatibility with checkpoints whose config did not store
        # fusion_blocks (e.g. experiment7 trained by train_rong.py).
        step = max(1, n_resblocks // 4)
        fusion_blocks = [step * (i + 1) for i in range(4)]
    fusion_blocks = [int(b) for b in fusion_blocks if 1 <= int(b) <= n_resblocks]

    # The compact model disables shallow-skip by default. Old checkpoints may
    # contain trained shallow_skip_proj weights, so enable it from the keys.
    use_shallow_long_skip = bool(saved.get("use_shallow_long_skip", False))
    if any(key.startswith("shallow_skip_proj.") for key in state_dict):
        use_shallow_long_skip = True

    return {
        "scale": int(saved["scale"]),
        "n_resblocks": n_resblocks,
        "n_feats": int(saved["n_feats"]),
        "base_interp_mode": saved.get("base_interp_mode", "bicubic"),
        "fusion_blocks": fusion_blocks,
        "fusion_se_reduction": int(saved.get("fusion_se_reduction", 8)),
        "fusion_alpha_init": float(saved.get("fusion_alpha_init", 0.1)),
        "use_shallow_long_skip": use_shallow_long_skip,
        "use_prior_input_concat": bool(saved.get("use_prior_input_concat", False)),
        "prior_input_dim": int(saved.get("prior_input_dim", 1)),
        "prior_input_interp_mode": saved.get("prior_input_interp_mode", "bicubic"),
        "preupsample_input": bool(saved.get("preupsample_input", False)),
        "preupsample_mode": saved.get("preupsample_mode", "bicubic"),
        "norm_mode_lrhr": saved.get("norm_mode_lrhr", "hr_minmax"),
        "norm_mode_residual": saved.get("norm_mode_residual", "symmetric"),
        "residual_percentile": float(saved.get("residual_percentile", 99.0)),
        "global_lrhr_norm_args": saved.get("global_lrhr_norm_args"),
        "global_residual_norm_args": saved.get("global_residual_norm_args"),
    }


def test(cfg):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logger = logging.getLogger(__name__)
    # Silence noisy TIFF GDAL_NODATA metadata warnings from tifffile.
    logging.getLogger("tifffile").setLevel(logging.ERROR)
    device = torch.device(cfg.device)
    checkpoint = torch.load(cfg.model_path, map_location=device, weights_only=False)
    model_cfg = load_checkpoint_config(checkpoint)
    state_dict = checkpoint["model_state_dict"]

    if model_cfg["norm_mode_lrhr"] == "global_minmax" and model_cfg["global_lrhr_norm_args"] is None:
        raise ValueError("Checkpoint uses global_minmax but contains no LR/HR statistics.")
    if model_cfg["norm_mode_residual"].startswith("global_") and model_cfg["global_residual_norm_args"] is None:
        raise ValueError("Checkpoint uses global residual normalization but contains no residual statistics.")

    make_model = load_pagsr_prpf()
    model = make_model(
        n_resblocks=model_cfg["n_resblocks"], n_feats=model_cfg["n_feats"],
        res_scale=1, scale=model_cfg["scale"], no_upsampling=False, input_dim=1,
        use_prior=True, predict_residual_only=True,
        base_interp_mode=model_cfg["base_interp_mode"],
        use_prior_input_concat=model_cfg["use_prior_input_concat"],
        prior_input_dim=model_cfg["prior_input_dim"],
        prior_input_interp_mode=model_cfg["prior_input_interp_mode"],
        preupsample_input=model_cfg["preupsample_input"],
        preupsample_mode=model_cfg["preupsample_mode"],
        use_shallow_long_skip=model_cfg["use_shallow_long_skip"],
        fusion_blocks=model_cfg["fusion_blocks"],
        fusion_se_reduction=model_cfg["fusion_se_reduction"],
        fusion_alpha_init=model_cfg["fusion_alpha_init"],
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    dataset = build_dataset(
        cfg.data_root, cfg.split, model_cfg["scale"],
        model_cfg["norm_mode_lrhr"], model_cfg["norm_mode_residual"],
        model_cfg["residual_percentile"], model_cfg["global_lrhr_norm_args"],
        model_cfg["global_residual_norm_args"],
    )
    loader = DataLoader(
        dataset, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=cfg.device.startswith("cuda"),
    )

    logger.info("Device: %s", device)
    logger.info("Samples: %d", len(dataset))
    logger.info("Normalization: LR/HR=%s, residual=%s",
                model_cfg["norm_mode_lrhr"], model_cfg["norm_mode_residual"])

    elevation_sq = 0.0
    elevation_abs = 0.0
    elevation_pixels = 0
    slope_sq = 0.0
    slope_abs = 0.0
    aspect_sq = 0.0
    aspect_abs = 0.0
    terrain_pixels = 0
    patch_rmse_list = []
    patch_mae_list = []
    patch_slope_rmse_list = []
    patch_slope_mae_list = []
    patch_aspect_rmse_list = []
    patch_aspect_mae_list = []
    with torch.no_grad():
        pbar = tqdm(loader, desc="Testing", dynamic_ncols=True)
        for batch in pbar:
            dem_lr = batch["dem_lr"].to(device)
            dem_hr_raw = batch["dem_hr_raw"].to(device)
            residual_prior = batch["residual"].to(device)
            norm_args = batch["norm_args"].to(device)

            pred = predict_output(model, dem_lr, residual_prior)
            dem_scale = norm_args[:, 0].view(-1, 1, 1, 1)
            dem_min = norm_args[:, 1].view(-1, 1, 1, 1)
            pred_raw = pred * dem_scale + dem_min

            elevation_error = pred_raw - dem_hr_raw
            elevation_sq += float(torch.sum(elevation_error ** 2).item())
            elevation_abs += float(torch.sum(torch.abs(elevation_error)).item())
            elevation_pixels += int(elevation_error.numel())

            for i in range(pred.shape[0]):
                pred_patch_raw = pred_raw[i : i + 1]
                hr_patch_raw = dem_hr_raw[i : i + 1]
                patch_rmse_list.append(compute_rmse(pred_patch_raw, hr_patch_raw))
                patch_mae_list.append(compute_mae(pred_patch_raw, hr_patch_raw))

                pred_np = pred_patch_raw.squeeze().cpu().numpy()
                target_np = hr_patch_raw.squeeze().cpu().numpy()
                terrain = terrain_error_sums(
                    pred_np, target_np,
                    cfg.pixel_size_x, cfg.pixel_size_y, cfg.z_factor,
                )
                slope_sq += terrain["slope_sq"]
                slope_abs += terrain["slope_abs"]
                aspect_sq += terrain["aspect_sq"]
                aspect_abs += terrain["aspect_abs"]
                terrain_pixels += terrain["pixels"]

                patch_pixels = max(int(terrain["pixels"]), 1)
                patch_slope_rmse_list.append(float(np.sqrt(terrain["slope_sq"] / patch_pixels)))
                patch_slope_mae_list.append(float(terrain["slope_abs"] / patch_pixels))
                patch_aspect_rmse_list.append(float(np.sqrt(terrain["aspect_sq"] / patch_pixels)))
                patch_aspect_mae_list.append(float(terrain["aspect_abs"] / patch_pixels))
            pbar.set_postfix(
                global_elev_rmse=f"{np.sqrt(elevation_sq / max(elevation_pixels, 1)):.3f}m",
                patch_elev_rmse=f"{(np.mean(patch_rmse_list) if patch_rmse_list else 0.0):.3f}m",
                global_slope_rmse=f"{np.sqrt(slope_sq / max(terrain_pixels, 1)):.3f}deg",
                global_aspect_rmse=f"{np.sqrt(aspect_sq / max(terrain_pixels, 1)):.3f}deg",
            )

    global_elevation_rmse = float(np.sqrt(elevation_sq / max(elevation_pixels, 1)))
    global_elevation_mae = float(elevation_abs / max(elevation_pixels, 1))
    global_slope_rmse = float(np.sqrt(slope_sq / max(terrain_pixels, 1)))
    global_slope_mae = float(slope_abs / max(terrain_pixels, 1))
    global_aspect_rmse = float(np.sqrt(aspect_sq / max(terrain_pixels, 1)))
    global_aspect_mae = float(aspect_abs / max(terrain_pixels, 1))

    patch_elevation_rmse = float(np.mean(patch_rmse_list)) if patch_rmse_list else 0.0
    patch_elevation_mae = float(np.mean(patch_mae_list)) if patch_mae_list else 0.0
    patch_slope_rmse = float(np.mean(patch_slope_rmse_list)) if patch_slope_rmse_list else 0.0
    patch_slope_mae = float(np.mean(patch_slope_mae_list)) if patch_slope_mae_list else 0.0
    patch_aspect_rmse = float(np.mean(patch_aspect_rmse_list)) if patch_aspect_rmse_list else 0.0
    patch_aspect_mae = float(np.mean(patch_aspect_mae_list)) if patch_aspect_mae_list else 0.0

    metrics = {
        "total_patches": int(len(dataset)),
        "total_elevation_pixels": int(elevation_pixels),
        "total_terrain_pixels": int(terrain_pixels),
        "pixel_size_x": float(cfg.pixel_size_x),
        "pixel_size_y": float(cfg.pixel_size_y),
        "z_factor": float(cfg.z_factor),
        # Global pixel statistics: all valid pixels pooled together.
        "elevation_rmse_global": global_elevation_rmse,
        "elevation_mae_global": global_elevation_mae,
        "slope_rmse_global": global_slope_rmse,
        "slope_mae_global": global_slope_mae,
        "aspect_rmse_global": global_aspect_rmse,
        "aspect_mae_global": global_aspect_mae,
        # Patch-mean statistics: per-patch metric, then average over patches.
        "elevation_rmse_patch_mean": patch_elevation_rmse,
        "elevation_mae_patch_mean": patch_elevation_mae,
        "slope_rmse_patch_mean": patch_slope_rmse,
        "slope_mae_patch_mean": patch_slope_mae,
        "aspect_rmse_patch_mean": patch_aspect_rmse,
        "aspect_mae_patch_mean": patch_aspect_mae,
    }

    logger.info("=" * 72)
    logger.info("Test Results")
    logger.info("=" * 72)
    logger.info("Checkpoint: %s", cfg.model_path)
    logger.info("Split: %s", cfg.split)
    logger.info("Total patches: %d", metrics["total_patches"])
    logger.info("Total elevation pixels: %d", metrics["total_elevation_pixels"])
    logger.info("Total terrain pixels (3x3 valid area): %d", metrics["total_terrain_pixels"])
    logger.info("Pixel size used: dx=%.6f, dy=%.6f", metrics["pixel_size_x"], metrics["pixel_size_y"])
    logger.info("Z factor used: %.6f", metrics["z_factor"])
    logger.info("")
    logger.info("[Global pixel statistics]")
    logger.info("  All valid pixels are pooled; each pixel contributes equally.")
    logger.info("  Elevation RMSE: %.4f m", metrics["elevation_rmse_global"])
    logger.info("  Elevation MAE : %.4f m", metrics["elevation_mae_global"])
    logger.info("  Slope RMSE    : %.4f deg", metrics["slope_rmse_global"])
    logger.info("  Slope MAE     : %.4f deg", metrics["slope_mae_global"])
    logger.info("  Aspect RMSE   : %.4f deg", metrics["aspect_rmse_global"])
    logger.info("  Aspect MAE    : %.4f deg", metrics["aspect_mae_global"])
    logger.info("")
    logger.info("[Patch-mean statistics]")
    logger.info("  Per-patch metric first, then averaged over patches (training-compatible).")
    logger.info("  Elevation RMSE: %.4f m", metrics["elevation_rmse_patch_mean"])
    logger.info("  Elevation MAE : %.4f m", metrics["elevation_mae_patch_mean"])
    logger.info("  Slope RMSE    : %.4f deg", metrics["slope_rmse_patch_mean"])
    logger.info("  Slope MAE     : %.4f deg", metrics["slope_mae_patch_mean"])
    logger.info("  Aspect RMSE   : %.4f deg", metrics["aspect_rmse_patch_mean"])
    logger.info("  Aspect MAE    : %.4f deg", metrics["aspect_mae_patch_mean"])
    logger.info("=" * 72)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test prior-guided PAGSR (PRPF)")
    parser.add_argument("--data_root", type=str, default="dataset")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--pixel_size_x", type=float, default=1.0)
    parser.add_argument("--pixel_size_y", type=float, default=1.0)
    parser.add_argument("--z_factor", type=float, default=1.0)
    test(parser.parse_args())
