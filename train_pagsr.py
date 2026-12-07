#!/usr/bin/env python
# -*- coding:utf-8 -*-

"""Train the prior-guided PAGSR (PRPF) DEM super-resolution model."""

import argparse
import importlib.util
import json
import logging
import os
import random
import warnings

import numpy as np
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from datasets import PairedDEMDataset
from datasets.utils import build_norm_args, demfile_io


def seed_everything(seed: int) -> None:
    """Make a run reproducible (weights init, augmentation, cuDNN kernels)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_pagsr_prpf(filename="PAGSR_PRPF_model.py"):
    model_path = os.path.join(os.path.dirname(__file__), filename)
    spec = importlib.util.spec_from_file_location("pagsr_prpf_module", model_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load PAGSR/PRPF model from: {model_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hasattr(module, "make_pagsr_prpf"):
        return module.make_pagsr_prpf
    return module.make_edsr_baseline


def resolve_data_root(data_root):
    """
    Resolve the dataset root against common local layouts.

    This keeps the training script working whether it is launched from the
    repository root, from `chaofen-code/`, or with an explicit external path.
    """
    if not data_root:
        data_root = "dataset"

    candidates = [data_root]
    if not os.path.isabs(data_root):
        script_dir = os.path.dirname(__file__)
        candidates.extend(
            [
                os.path.abspath(os.path.join(script_dir, data_root)),
                os.path.abspath(os.path.join(script_dir, "..", data_root)),
            ]
        )

    seen = set()
    for candidate in candidates:
        candidate = os.path.normpath(candidate)
        if candidate in seen:
            continue
        seen.add(candidate)
        if os.path.isdir(candidate):
            return candidate

    raise FileNotFoundError(
        f"Could not resolve data_root='{data_root}'. Tried: " + ", ".join(sorted(seen))
    )


def resolve_split_dirs(data_root, split):
    split_root = os.path.join(data_root, split)
    lr_candidates = [os.path.join(split_root, "lr_patches"), os.path.join(split_root, "lr")]
    hr_candidates = [os.path.join(split_root, "hr_patches"), os.path.join(split_root, "hr")]
    residual_candidates = [
        os.path.join(split_root, "residual_patches"),
        os.path.join(split_root, "residual"),
        os.path.join(split_root, "correction_patches"),
        os.path.join(split_root, "correction"),
    ]
    lr_root = next((path for path in lr_candidates if os.path.isdir(path)), None)
    hr_root = next((path for path in hr_candidates if os.path.isdir(path)), None)
    residual_root = next((path for path in residual_candidates if os.path.isdir(path)), None)
    return lr_root, hr_root, residual_root


def _iter_dem_files(root_path):
    if root_path is None:
        return []
    supported = {".tif", ".tiff", ".dem", ".npy"}
    return [
        os.path.join(root_path, name)
        for name in sorted(os.listdir(root_path))
        if os.path.splitext(name)[1].lower() in supported
    ]


def compute_global_norm_stats(data_root, split, norm_mode_lrhr, norm_mode_residual, residual_percentile, logger):
    _, hr_root, residual_root = resolve_split_dirs(data_root, split)
    if hr_root is None:
        raise FileNotFoundError(f"Missing HR folder for global stats in split='{split}'")

    global_lrhr_norm_args = None
    global_residual_norm_args = None

    if norm_mode_lrhr == "global_minmax":
        gmin, gmax = np.inf, -np.inf
        for path in _iter_dem_files(hr_root):
            arr = demfile_io(path).astype(np.float32)
            vals = arr[np.isfinite(arr)]
            if vals.size == 0:
                continue
            gmin = min(gmin, float(np.min(vals)))
            gmax = max(gmax, float(np.max(vals)))
        if not np.isfinite(gmin) or not np.isfinite(gmax):
            raise ValueError("Failed to compute global LR/HR minmax stats from training HR data.")
        global_lrhr_norm_args = build_norm_args(np.array([gmin, gmax], dtype=np.float32), mode="minmax")
        logger.info(
            "Computed global LR/HR minmax stats from train HR: min=%.6f max=%.6f scale=%.6f",
            global_lrhr_norm_args["bias"],
            global_lrhr_norm_args["bias"] + global_lrhr_norm_args["scale"],
            global_lrhr_norm_args["scale"],
        )

    if norm_mode_residual in ["global_minmax", "global_zscore", "global_symmetric"]:
        if residual_root is None:
            raise FileNotFoundError(f"Missing residual folder for global stats in split='{split}'")
        if norm_mode_residual == "global_minmax":
            gmin, gmax = np.inf, -np.inf
            for path in _iter_dem_files(residual_root):
                arr = demfile_io(path).astype(np.float32)
                vals = arr[np.isfinite(arr)]
                if vals.size == 0:
                    continue
                gmin = min(gmin, float(np.min(vals)))
                gmax = max(gmax, float(np.max(vals)))
            if not np.isfinite(gmin) or not np.isfinite(gmax):
                raise ValueError("Failed to compute global residual minmax stats.")
            global_residual_norm_args = build_norm_args(np.array([gmin, gmax], dtype=np.float32), mode="minmax")
        elif norm_mode_residual == "global_zscore":
            count = 0
            sum_v = 0.0
            sum_sq = 0.0
            for path in _iter_dem_files(residual_root):
                arr = demfile_io(path).astype(np.float32)
                vals = arr[np.isfinite(arr)]
                if vals.size == 0:
                    continue
                count += int(vals.size)
                sum_v += float(np.sum(vals, dtype=np.float64))
                sum_sq += float(np.sum(vals.astype(np.float64) ** 2))
            if count == 0:
                raise ValueError("Failed to compute global residual zscore stats.")
            mean = sum_v / count
            var = max(sum_sq / count - mean * mean, 0.0)
            global_residual_norm_args = {"mode": "zscore", "mean": float(mean), "std": float(np.sqrt(var) + 1.0e-10)}
        else:  # global_symmetric
            abs_vals = []
            for path in _iter_dem_files(residual_root):
                arr = demfile_io(path).astype(np.float32)
                vals = arr[np.isfinite(arr)]
                if vals.size == 0:
                    continue
                abs_vals.append(np.abs(vals))
            if not abs_vals:
                raise ValueError("Failed to compute global residual symmetric stats.")
            amp = float(np.percentile(np.concatenate(abs_vals, axis=0), residual_percentile) + 1.0e-10)
            global_residual_norm_args = {"mode": "symmetric", "amp": amp}
        logger.info("Computed global residual stats for mode=%s", norm_mode_residual)

    return global_lrhr_norm_args, global_residual_norm_args


def save_norm_stats_json(save_dir, cfg, global_lrhr_norm_args, global_residual_norm_args):
    payload = {
        "norm_mode_lrhr": cfg.norm_mode_lrhr,
        "norm_mode_residual": cfg.norm_mode_residual,
        "residual_percentile": cfg.residual_percentile,
        "global_lrhr_norm_args": global_lrhr_norm_args,
        "global_residual_norm_args": global_residual_norm_args,
    }
    path = os.path.join(save_dir, "norm_stats.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


class MaxLevelFilter(logging.Filter):
    def __init__(self, max_level):
        super().__init__()
        self.max_level = max_level

    def filter(self, record):
        return record.levelno <= self.max_level


def compute_psnr(pred, target, data_range=1.0):
    mse = torch.mean((pred - target) ** 2)
    if mse == 0:
        return float("inf")
    psnr = 10 * torch.log10((data_range ** 2) / mse)
    return psnr.item()


def compute_rmse(pred, target):
    mse = torch.mean((pred - target) ** 2)
    return torch.sqrt(mse).item()


def compute_mae(pred, target):
    return torch.mean(torch.abs(pred - target)).item()



def build_dataset(
    data_root,
    split,
    scale,
    augment,
    norm_mode_lrhr="hr_minmax",
    norm_mode_residual="symmetric",
    residual_percentile=99.0,
    global_lrhr_norm_args=None,
    global_residual_norm_args=None,
):
    split_root = os.path.join(data_root, split)
    lr_candidates = [os.path.join(split_root, "lr_patches"), os.path.join(split_root, "lr")]
    hr_candidates = [os.path.join(split_root, "hr_patches"), os.path.join(split_root, "hr")]
    lr_root = next((path for path in lr_candidates if os.path.isdir(path)), None)
    hr_root = next((path for path in hr_candidates if os.path.isdir(path)), None)
    residual_candidates = [
        os.path.join(split_root, "residual_patches"),
        os.path.join(split_root, "residual"),
        os.path.join(split_root, "correction_patches"),
        os.path.join(split_root, "correction"),
    ]
    residual_root = next((path for path in residual_candidates if os.path.isdir(path)), None)

    if lr_root is None:
        raise FileNotFoundError(
            f"Missing LR folder for split='{split}'. Expected one of: "
            + ", ".join(lr_candidates)
        )
    if hr_root is None:
        raise FileNotFoundError(
            f"Missing HR folder for split='{split}'. Expected one of: "
            + ", ".join(hr_candidates)
        )
    if residual_root is None:
        raise FileNotFoundError(
            f"Missing residual folder for split='{split}'. Expected one of: "
            + ", ".join(residual_candidates)
        )

    return PairedDEMDataset(
        root_path_lr=lr_root,
        root_path_hr=hr_root,
        root_path_residual=residual_root,
        augment=augment,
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
    if residual_prior is not None and getattr(model, "supports_prior_residual", False):
        output = model(dem_lr, residual_prior)
    else:
        output = model(dem_lr)
    return output


def train_one_epoch(
    model,
    train_loader,
    optimizer,
    device,
    epoch,
    residual_l1_loss_weight,
    log_interval=50,
    residual_loss_domain="raw",
):
    model.train()
    loss_list = []
    rmse_list = []
    l1_list = []

    pbar = tqdm(train_loader, desc=f"Train Epoch {epoch}", leave=False, dynamic_ncols=True)
    for step, batch in enumerate(pbar, start=1):
        dem_lr = batch["dem_lr"].to(device)
        dem_hr = batch["dem_hr"].to(device)
        residual_prior = batch.get("residual")
        if residual_prior is not None:
            residual_prior = residual_prior.to(device)

        norm_args = batch["norm_args"].to(device)
        dem_scale = norm_args[:, 0].view(-1, 1, 1, 1)
        dem_min = norm_args[:, 1].view(-1, 1, 1, 1)
        dem_hr_raw = dem_hr * dem_scale + dem_min

        output = predict_output(model, dem_lr, residual_prior)
        pred = output["pred"]
        pred_residual = output["pred_residual"]
        base = output["base"]
        gt_residual = dem_hr - base

        if residual_loss_domain == "norm":
            l1_loss = F.l1_loss(pred_residual, gt_residual)
        else:
            pred_raw = pred * dem_scale + dem_min
            base_raw = base * dem_scale + dem_min
            pred_residual_raw = pred_raw - base_raw
            gt_residual_raw = dem_hr_raw - base_raw
            l1_loss = F.l1_loss(pred_residual_raw, gt_residual_raw)
        loss = residual_l1_loss_weight * l1_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        pred_raw = pred * dem_scale + dem_min
        for i in range(pred.shape[0]):
            rmse_list.append(compute_rmse(pred_raw[i : i + 1], dem_hr_raw[i : i + 1]))

        loss_list.append(float(loss.item()))
        l1_list.append(float(l1_loss.item()))
        running_rmse = float(np.mean(rmse_list)) if rmse_list else 0.0
        pbar.set_postfix(loss=f"{loss.item():.4f}", rmse=f"{running_rmse:.3f}m")

        if log_interval > 0 and (step % log_interval == 0 or step == len(train_loader)):
            tqdm.write(
                f"Train Epoch {epoch} Step {step}/{len(train_loader)} | "
                f"loss={loss.item():.4f} rmse={running_rmse:.3f}m "
                f"l1={l1_loss.item():.4f}"
            )

    return {
        "loss": float(np.mean(loss_list)) if loss_list else 0.0,
        "rmse": float(np.mean(rmse_list)) if rmse_list else 0.0,
        "l1": float(np.mean(l1_list)) if l1_list else 0.0,
    }

def validate(model, val_loader, device):
    model.eval()
    psnr_list = []
    rmse_list = []
    mae_list = []

    pbar = tqdm(val_loader, desc="Validate", leave=False)
    with torch.no_grad():
        for batch in pbar:
            dem_lr = batch["dem_lr"].to(device)
            dem_hr = batch["dem_hr"].to(device)
            dem_hr_raw = batch["dem_hr_raw"].to(device)
            residual_prior = batch.get("residual")
            if residual_prior is not None:
                residual_prior = residual_prior.to(device)
            norm_args = batch["norm_args"].to(device)  # [scale, bias]

            output = predict_output(model, dem_lr, residual_prior)
            pred = output["pred"]

            dem_scale = norm_args[:, 0].view(-1, 1, 1, 1)
            dem_min = norm_args[:, 1].view(-1, 1, 1, 1)
            pred_raw = pred * dem_scale + dem_min

            for i in range(pred.shape[0]):
                pred_patch = pred[i : i + 1]
                hr_patch = dem_hr[i : i + 1]
                psnr_list.append(compute_psnr(pred_patch, hr_patch, data_range=1.0))

                pred_patch_raw = pred_raw[i : i + 1]
                hr_patch_raw = dem_hr_raw[i : i + 1]
                rmse_list.append(compute_rmse(pred_patch_raw, hr_patch_raw))
                mae_list.append(compute_mae(pred_patch_raw, hr_patch_raw))

    return {
        "psnr": float(np.mean(psnr_list)),
        "rmse": float(np.mean(rmse_list)),
        "mae": float(np.mean(mae_list)),
    }


def save_checkpoint(model, optimizer, scheduler, epoch, cfg, metrics, filename, best_rmse, global_lrhr_norm_args=None, global_residual_norm_args=None):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_rmse": best_rmse,
        "config": {
            "model_name": "PAGSR",
            "fusion_module": "PRPF",
            "scale": cfg.scale,
            "n_resblocks": cfg.n_resblocks,
            "n_feats": cfg.n_feats,
            "input_dim": 1,
            "seed": getattr(cfg, "seed", -1),
            "predict_residual_only": True,
            "base_interp_mode": cfg.base_interp_mode,
            "use_prior": True,
            "fusion_blocks": cfg.fusion_blocks,
            "fusion_se_reduction": cfg.fusion_se_reduction,
            "fusion_alpha_init": 0.1,
            "use_shallow_long_skip": cfg.use_shallow_long_skip,
            "use_prior_input_concat": cfg.use_prior_input_concat,
            "prior_input_dim": cfg.prior_input_dim,
            "prior_input_interp_mode": cfg.prior_input_interp_mode,
            "preupsample_input": cfg.preupsample_input,
            "preupsample_mode": cfg.preupsample_mode,
            "residual_l1_loss_weight": cfg.residual_l1_loss_weight,
            "norm_mode_lrhr": cfg.norm_mode_lrhr,
            "norm_mode_residual": cfg.norm_mode_residual,
            "residual_percentile": cfg.residual_percentile,
            "residual_loss_domain": cfg.residual_loss_domain,
            "lr_scheduler": cfg.lr_scheduler,
            "cosine_tmax": cfg.cosine_tmax,
            "cosine_eta_min": cfg.cosine_eta_min,
        },
    }
    if metrics is not None:
        checkpoint["metrics"] = metrics
    checkpoint["config"]["global_lrhr_norm_args"] = global_lrhr_norm_args
    checkpoint["config"]["global_residual_norm_args"] = global_residual_norm_args

    save_path = os.path.join(cfg.save_path, filename)
    torch.save(checkpoint, save_path)


def train(cfg):
    cfg.data_root = resolve_data_root(cfg.data_root)
    os.makedirs(cfg.save_path, exist_ok=True)
    warnings.filterwarnings("ignore")
    seed = int(getattr(cfg, "seed", -1))
    if seed >= 0:
        seed_everything(seed)

    log_format = "%(asctime)s - %(levelname)s - %(message)s"
    file_handler = logging.FileHandler(os.path.join(cfg.save_path, "train.log"), encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter(log_format))
    file_handler.addFilter(MaxLevelFilter(logging.INFO))

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(logging.Formatter(log_format))
    stream_handler.addFilter(MaxLevelFilter(logging.INFO))

    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        handlers=[file_handler, stream_handler],
    )
    logger = logging.getLogger(__name__)
    logger.info("Random seed: %s", seed if seed >= 0 else "not fixed")
    if cfg.residual_l1_loss_weight <= 0:
        logger.warning(
            "residual_l1_loss_weight=%.6f -> the residual L1 loss will be zero. "
            "Set --residual_l1_loss_weight > 0 to train the model.",
            cfg.residual_l1_loss_weight,
        )

    device = torch.device(cfg.device)
    logger.info(f"Using device: {device}")

    global_lrhr_norm_args = None
    global_residual_norm_args = None
    if cfg.norm_mode_lrhr == "global_minmax" or cfg.norm_mode_residual in ["global_minmax", "global_zscore", "global_symmetric"]:
        global_lrhr_norm_args, global_residual_norm_args = compute_global_norm_stats(
            cfg.data_root,
            split="train",
            norm_mode_lrhr=cfg.norm_mode_lrhr,
            norm_mode_residual=cfg.norm_mode_residual,
            residual_percentile=cfg.residual_percentile,
            logger=logger,
        )
        stats_path = save_norm_stats_json(cfg.save_path, cfg, global_lrhr_norm_args, global_residual_norm_args)
        logger.info(f"Saved normalization stats to {stats_path}")

    train_dataset = build_dataset(
        cfg.data_root,
        split="train",
        scale=cfg.scale,
        augment=True,
        norm_mode_lrhr=cfg.norm_mode_lrhr,
        norm_mode_residual=cfg.norm_mode_residual,
        residual_percentile=cfg.residual_percentile,
        global_lrhr_norm_args=global_lrhr_norm_args,
        global_residual_norm_args=global_residual_norm_args,
    )
    val_dataset = build_dataset(
        cfg.data_root,
        split="val",
        scale=cfg.scale,
        augment=False,
        norm_mode_lrhr=cfg.norm_mode_lrhr,
        norm_mode_residual=cfg.norm_mode_residual,
        residual_percentile=cfg.residual_percentile,
        global_lrhr_norm_args=global_lrhr_norm_args,
        global_residual_norm_args=global_residual_norm_args,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.device.startswith("cuda")),
        worker_init_fn=_seed_worker if seed >= 0 else None,
        generator=torch.Generator().manual_seed(seed) if seed >= 0 else None,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(cfg.device.startswith("cuda")),
        worker_init_fn=_seed_worker if seed >= 0 else None,
        generator=torch.Generator().manual_seed(seed) if seed >= 0 else None,
    )

    logger.info(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    make_model = load_pagsr_prpf()
    model = make_model(
        n_resblocks=cfg.n_resblocks,
        n_feats=cfg.n_feats,
        res_scale=1,
        scale=cfg.scale,
        no_upsampling=False,
        input_dim=1,
        use_prior=True,
        predict_residual_only=True,
        base_interp_mode=cfg.base_interp_mode,
        use_prior_input_concat=cfg.use_prior_input_concat,
        prior_input_dim=cfg.prior_input_dim,
        prior_input_interp_mode=cfg.prior_input_interp_mode,
        preupsample_input=cfg.preupsample_input,
        preupsample_mode=cfg.preupsample_mode,
        # Optional legacy shallow long skip; off by default, enable with
        # --use_shallow_long_skip.
        use_shallow_long_skip=cfg.use_shallow_long_skip,
        fusion_blocks=cfg.fusion_blocks,
        fusion_se_reduction=cfg.fusion_se_reduction,
        fusion_alpha_init=0.1,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    if cfg.lr_scheduler == "multistep":
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=cfg.lr_decay_step,
            gamma=cfg.lr_decay_gamma,
        )
    elif cfg.lr_scheduler == "cosine":
        t_max = cfg.cosine_tmax if cfg.cosine_tmax > 0 else cfg.epoch_max
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=t_max,
            eta_min=cfg.cosine_eta_min,
        )
    else:
        raise ValueError(f"Unsupported lr_scheduler: {cfg.lr_scheduler}")

    writer = SummaryWriter(os.path.join(cfg.save_path, "tensorboard"))
    start_epoch = 1
    best_rmse = float("inf")

    if cfg.resume:
        checkpoint = torch.load(cfg.resume, map_location=device, weights_only=False)
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)

        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        if "best_rmse" in checkpoint:
            best_rmse = float(checkpoint["best_rmse"])
        elif "metrics" in checkpoint and checkpoint["metrics"] is not None and "rmse" in checkpoint["metrics"]:
            best_rmse = float(checkpoint["metrics"]["rmse"])

        logger.info(f"Resumed from {cfg.resume}")
        logger.info(f"Resume epoch: {start_epoch}, best RMSE so far: {best_rmse:.4f} m")

    for epoch in range(start_epoch, cfg.epoch_max + 1):
        logger.info(f"\nEpoch {epoch}/{cfg.epoch_max}")
        logger.info(f"Learning rate: {optimizer.param_groups[0]['lr']:.6f}")

        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            epoch,
            residual_l1_loss_weight=cfg.residual_l1_loss_weight,
            log_interval=cfg.log_interval,
            residual_loss_domain=cfg.residual_loss_domain,
        )
        logger.info(
            "Train - Loss: %.4f, RMSE: %.4f m",
            train_metrics["loss"],
            train_metrics["rmse"],
        )
        logger.info("Train L1: %.4f", train_metrics["l1"])

        if epoch % cfg.epoch_val == 0:
            val_metrics = validate(model, val_loader, device)
            logger.info(
                "Val - PSNR: %.2f dB, RMSE: %.4f m, MAE: %.4f m",
                val_metrics["psnr"],
                val_metrics["rmse"],
                val_metrics["mae"],
            )

            writer.add_scalar("val/psnr", val_metrics["psnr"], epoch)
            writer.add_scalar("val/rmse", val_metrics["rmse"], epoch)
            writer.add_scalar("val/mae", val_metrics["mae"], epoch)

            if val_metrics["rmse"] < best_rmse:
                best_rmse = val_metrics["rmse"]
                save_checkpoint(
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    cfg,
                    val_metrics,
                    "best.pth",
                    best_rmse,
                    global_lrhr_norm_args,
                    global_residual_norm_args,
                )
                logger.info(f"New best RMSE: {best_rmse:.4f} m")

        writer.add_scalar("train/loss", train_metrics["loss"], epoch)
        writer.add_scalar("train/rmse", train_metrics["rmse"], epoch)
        writer.add_scalar("train/l1", train_metrics["l1"], epoch)
        writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], epoch)

        scheduler.step()

        if epoch % cfg.epoch_save == 0:
            save_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                cfg,
                None,
                f"epoch_{epoch}.pth",
                best_rmse,
                global_lrhr_norm_args,
                global_residual_norm_args,
            )

    final_epoch = max(start_epoch - 1, cfg.epoch_max)
    save_checkpoint(
        model,
        optimizer,
        scheduler,
        final_epoch,
        cfg,
        None,
        "last.pth",
        best_rmse,
        global_lrhr_norm_args,
        global_residual_norm_args,
    )

    writer.close()
    logger.info(f"\nTraining complete! Best RMSE: {best_rmse:.4f} m")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train prior-guided CAN-EDSR1 for DEM super-resolution")
    parser.add_argument(
        "--data_root",
        type=str,
        default="dataset",
        help="Dataset root containing train/ and val/",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default="./experiments/edsr_baseline",
        help="Checkpoint/log output directory",
    )

    parser.add_argument("--scale", type=int, default=4, help="SR scale")
    parser.add_argument("--n_resblocks", type=int, default=16, help="Number of residual blocks")
    parser.add_argument("--n_feats", type=int, default=64, help="Feature channels")
    parser.add_argument(
        "--base_interp_mode",
        type=str,
        default="bicubic",
        choices=["bicubic", "bilinear", "nearest"],
        help="Base interpolation mode for residual-add prediction.",
    )
    parser.add_argument(
        "--fusion_blocks",
        type=int,
        nargs="+",
        default=None,
        help="Custom fusion block positions (e.g., --fusion_blocks 32 for last block only, or --fusion_blocks 8 16 24 32 for 4 stages).",
    )
    parser.add_argument(
        "--fusion_se_reduction",
        type=int,
        default=8,
        help="Channel-attention reduction ratio in staged fusion.",
    )
    parser.add_argument(
        "--use_prior_input_concat",
        action="store_true",
        default=False,
        help="Concatenate aligned prior residual to the low-res input at the model head (can_edsr1).",
    )
    parser.add_argument(
        "--prior_input_dim",
        type=int,
        default=1,
        help="Number of channels in the aligned prior residual input for head concatenation.",
    )
    parser.add_argument(
        "--prior_input_interp_mode",
        type=str,
        default="bicubic",
        choices=["bicubic", "bilinear", "nearest"],
        help="Interpolation mode used to align prior residual to the low-res input size.",
    )
    parser.add_argument(
        "--preupsample_input",
        action="store_true",
        default=False,
        help="Pre-upsample the LR input to the target scale before reconstruction in can_edsr1.",
    )
    parser.add_argument(
        "--preupsample_mode",
        type=str,
        default="bicubic",
        choices=["bicubic", "bilinear", "nearest"],
        help="Interpolation mode used when pre-upsampling the LR input.",
    )
    parser.add_argument(
        "--use_shallow_long_skip",
        action="store_true",
        default=False,
        help="Enable the optional learnable shallow long skip (legacy can_edsr1 branch).",
    )

    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--epoch_max", type=int, default=300, help="Max epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="multistep",
        choices=["multistep", "cosine"],
        help="LR scheduler type",
    )
    parser.add_argument(
        "--lr_decay_step",
        type=int,
        nargs="+",
        default=[60, 85],
        help="LR decay milestones",
    )
    parser.add_argument("--lr_decay_gamma", type=float, default=0.5, help="LR decay gamma")
    parser.add_argument(
        "--cosine_tmax",
        type=int,
        default=0,
        help="CosineAnnealingLR T_max; <=0 means epoch_max.",
    )
    parser.add_argument(
        "--cosine_eta_min",
        type=float,
        default=1e-7,
        help="CosineAnnealingLR minimum learning rate.",
    )
    parser.add_argument(
        "--residual_l1_loss_weight",
        type=float,
        default=1.0,
        help="Weight for CAN-EDSR1 residual L1 loss (default: 1.0).",
    )
    parser.add_argument("--epoch_val", type=int, default=2, help="Validation interval")
    parser.add_argument("--epoch_save", type=int, default=10, help="Checkpoint interval")
    parser.add_argument(
        "--log_interval",
        type=int,
        default=50,
        help="Print train loss components every N steps in a new line.",
    )
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--device", type=str, default="cuda", help="Device, e.g. cuda or cpu")
    parser.add_argument("--resume", type=str, default="", help="Path to checkpoint to resume from")
    parser.add_argument(
        "--norm_mode_lrhr",
        type=str,
        default="hr_minmax",
        choices=["hr_minmax", "none", "global_minmax"],
        help="Normalization mode for LR/HR pair.",
    )
    parser.add_argument(
        "--norm_mode_residual",
        type=str,
        default="symmetric",
        choices=["minmax", "zscore", "symmetric", "none", "shared_hr", "global_minmax", "global_zscore", "global_symmetric"],
        help="Normalization mode for residual prior.",
    )
    parser.add_argument(
        "--residual_percentile",
        type=float,
        default=99.0,
        help="Percentile used when residual normalization mode is symmetric.",
    )
    parser.add_argument(
        "--residual_loss_domain",
        type=str,
        default="raw",
        choices=["raw", "norm"],
        help="Domain used to compute residual L1 loss.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducible runs (-1 disables seeding).",
    )
    args = parser.parse_args()
    train(args)
