# Enhanced deep residual networks for single image super-resolution.
# modified from: https://github.com/thstkdgus35/EDSR-PyTorch
#
# PAGSR model with the PRPF staged prior fusion module.
"""PAGSR: prior-guided DEM super-resolution network.

PRPF: staged prior fusion module applied at the configured EDSR body blocks.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from argparse import Namespace


def default_conv(in_channels, out_channels, kernel_size, bias=True):
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=(kernel_size//2), bias=bias)

class ResBlock(nn.Module):
    def __init__(
        self, conv, n_feats, kernel_size,
        bias=True, bn=False, act=nn.ReLU(True), res_scale=1):

        super(ResBlock, self).__init__()
        m = []
        for i in range(2):
            m.append(conv(n_feats, n_feats, kernel_size, bias=bias))
            if bn:
                m.append(nn.BatchNorm2d(n_feats))
            if i == 0:
                m.append(act)

        self.body = nn.Sequential(*m)
        self.res_scale = res_scale

    def forward(self, x):
        res = self.body(x).mul(self.res_scale)
        res += x

        return res

class Upsampler(nn.Sequential):
    def __init__(self, conv, scale, n_feats, bn=False, act=False, bias=True):

        m = []
        if (scale & (scale - 1)) == 0:    # Is scale = 2^n?
            for _ in range(int(math.log(scale, 2))):
                m.append(conv(n_feats, 4 * n_feats, 3, bias))
                m.append(nn.PixelShuffle(2))
                if bn:
                    m.append(nn.BatchNorm2d(n_feats))
                if act == 'relu':
                    m.append(nn.ReLU(True))
                elif act == 'prelu':
                    m.append(nn.PReLU(n_feats))

        elif scale == 3:
            m.append(conv(n_feats, 9 * n_feats, 3, bias))
            m.append(nn.PixelShuffle(3))
            if bn:
                m.append(nn.BatchNorm2d(n_feats))
            if act == 'relu':
                m.append(nn.ReLU(True))
            elif act == 'prelu':
                m.append(nn.PReLU(n_feats))
        else:
            raise NotImplementedError

        super(Upsampler, self).__init__(*m)


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.ReLU(True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(F.adaptive_avg_pool2d(x, 1))
        max_out = self.mlp(F.adaptive_max_pool2d(x, 1))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(x_cat))


class CBAM(nn.Module):
    def __init__(self, channels, reduction=8, spatial_kernel=7):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction=reduction)
        self.sa = SpatialAttention(kernel_size=spatial_kernel)

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


class PRPF(nn.Module):
    """
    PRPF: staged prior fusion module.
    concat(main, prior) -> 1x1 align -> 3x3 refine -> CBAM -> alpha residual add.
    """
    def __init__(self, n_feats, cbam_reduction=8, alpha_init=0.1):
        super().__init__()
        self.align = nn.Sequential(
            nn.Conv2d(2 * n_feats, n_feats, kernel_size=1, bias=True),
            nn.ReLU(True),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1, bias=True),
            nn.ReLU(True),
        )
        self.cbam = CBAM(n_feats, reduction=cbam_reduction)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, main_feat, prior_feat):
        if prior_feat is None:
            return main_feat
        fused = self.align(torch.cat([main_feat, prior_feat], dim=1))
        fused = self.refine(fused)
        fused = self.cbam(fused)
        alpha = torch.sigmoid(self.alpha)
        return main_feat + alpha * fused


class PAGSR_PRPFNet(nn.Module):
    def __init__(self, args, conv=default_conv):
        super(PAGSR_PRPFNet, self).__init__()
        self.args = args
        n_resblocks = args.n_resblocks
        n_feats = args.n_feats
        kernel_size = 3
        scale = args.scale[0]
        act = nn.ReLU(True)
        self.use_prior = bool(getattr(args, "use_prior", True))
        self.use_prior_input_concat = bool(getattr(args, "use_prior_input_concat", False))
        self.prior_input_dim = int(getattr(args, "prior_input_dim", 1))
        self.prior_input_interp_mode = str(getattr(args, "prior_input_interp_mode", "bicubic")).lower()
        self.preupsample_input = bool(getattr(args, "preupsample_input", False))
        self.preupsample_mode = str(getattr(args, "preupsample_mode", "bicubic")).lower()
        self.predict_residual_only = bool(getattr(args, "predict_residual_only", True))
        self.base_interp_mode = str(getattr(args, "base_interp_mode", "bicubic")).lower()
        # Optional legacy shallow long skip (used by old experiment checkpoints).
        self.use_shallow_long_skip = bool(getattr(args, "use_shallow_long_skip", False))
        fusion_blocks = getattr(args, "fusion_blocks", None)
        if fusion_blocks is None:
            # Default 4-stage fusion:
            # n=32 -> [8,16,24,32], n=16 -> [4,8,12,16]
            step = max(1, n_resblocks // 4)
            fusion_blocks = [step * (i + 1) for i in range(4)]
        fusion_blocks = sorted({int(b) for b in fusion_blocks if 1 <= int(b) <= n_resblocks})
        if len(fusion_blocks) == 0:
            fusion_blocks = [n_resblocks]
        self.fusion_blocks = fusion_blocks
        self.fusion_se_reduction = int(getattr(args, "fusion_se_reduction", 8))
        self.fusion_alpha_init = float(getattr(args, "fusion_alpha_init", 0.1))

        # define head module
        head_in_channels = args.n_colors + (self.prior_input_dim if self.use_prior_input_concat else 0)
        m_head = [conv(head_in_channels, n_feats, kernel_size)]

        # define body module
        m_body = [
            ResBlock(
                conv, n_feats, kernel_size, act=act, res_scale=args.res_scale
            ) for _ in range(n_resblocks)
        ]
        self.head = nn.Sequential(*m_head)
        self.body_blocks = nn.ModuleList(m_body)
        self.body_tail = conv(n_feats, n_feats, kernel_size)
        # Optional legacy shallow long skip. It is disabled by default for the
        # new clean training config, but is required to faithfully evaluate
        # checkpoints trained by the original can-edsr1.py.
        if self.use_shallow_long_skip:
            self.shallow_skip_proj = nn.Conv2d(n_feats, n_feats, kernel_size=1, bias=True)
            nn.init.zeros_(self.shallow_skip_proj.weight)
            nn.init.zeros_(self.shallow_skip_proj.bias)
        else:
            self.shallow_skip_proj = None
        if self.use_prior:
            self.prior_encoder = nn.Sequential(
                conv(args.n_colors, n_feats, 3),
                nn.ReLU(True),
                ResBlock(
                    conv, n_feats, kernel_size, act=act, res_scale=args.res_scale
                ),
                conv(n_feats, n_feats, 3),
                nn.ReLU(True),
            )
            self.prior_fuse_stages = nn.ModuleList([
                PRPF(
                    n_feats=n_feats,
                    cbam_reduction=self.fusion_se_reduction,
                    alpha_init=self.fusion_alpha_init,
                ) for _ in self.fusion_blocks
            ])
        else:
            self.prior_encoder = None
            self.prior_fuse_stages = None

        if args.no_upsampling:
            self.out_dim = n_feats
        else:
            self.out_dim = args.n_colors
            self.upsampler = None if self.preupsample_input else Upsampler(conv, scale, n_feats, act=False)
            self.reconstruction = conv(n_feats, args.n_colors, kernel_size)
        self.supports_prior_residual = True

    def forward(self, x, prior_residual=None):
        input_lr = x
        if self.preupsample_input and not self.args.no_upsampling:
            align_corners = False if self.preupsample_mode in ("linear", "bilinear", "bicubic", "trilinear") else None
            input_lr = F.interpolate(
                input_lr,
                scale_factor=self.args.scale[0],
                mode=self.preupsample_mode,
                align_corners=align_corners,
            )
            x = input_lr

        def _match_spatial_size(feat, ref, mode="bicubic"):
            if feat is None or ref is None:
                return feat
            if feat.shape[-2:] == ref.shape[-2:]:
                return feat
            align_corners = False if mode in ("linear", "bilinear", "bicubic", "trilinear") else None
            return F.interpolate(feat, size=ref.shape[-2:], mode=mode, align_corners=align_corners)

        if self.use_prior_input_concat:
            if prior_residual is None:
                raise KeyError(
                    "use_prior_input_concat=True but prior_residual is None. "
                    "Please provide a residual prior for head concatenation."
                )
            prior_lr = _match_spatial_size(prior_residual, input_lr, mode=self.prior_input_interp_mode)
            x = torch.cat([x, prior_lr], dim=1)

        x = self.head(x)
        shallow_feat = x if self.shallow_skip_proj is not None else None
        prior_feat = None
        if self.use_prior and prior_residual is not None:
            prior_lr = _match_spatial_size(prior_residual, x, mode="bicubic")
            prior_feat = self.prior_encoder(prior_lr)

        res = x
        for block_idx, block in enumerate(self.body_blocks):
            res = block(res)
            if prior_feat is not None:
                bidx = block_idx + 1
                for stage_id, fuse_block in enumerate(self.fusion_blocks):
                    if bidx == fuse_block:
                        res = self.prior_fuse_stages[stage_id](res, prior_feat)
                        break
        res = self.body_tail(res)
        res += x
        if self.shallow_skip_proj is not None:
            res = res + self.shallow_skip_proj(shallow_feat)

        if self.args.no_upsampling:
            x = res
            if self.predict_residual_only:
                return {
                    "pred": x,
                    "pred_residual": x,
                    "base": torch.zeros_like(x),
                }
        else:
            residual_pred = res if self.upsampler is None else self.upsampler(res)
            residual_pred = self.reconstruction(residual_pred)
            if self.predict_residual_only:
                base = input_lr if self.preupsample_input else F.interpolate(
                    input_lr,
                    size=residual_pred.shape[-2:],
                    mode=self.base_interp_mode,
                    align_corners=False if self.base_interp_mode in ("linear", "bilinear", "bicubic", "trilinear") else None,
                )
                return {
                    "pred": base + residual_pred,
                    "pred_residual": residual_pred,
                    "base": base,
                }
            x = residual_pred
        return x

    def load_state_dict(self, state_dict, strict=True):
        own_state = self.state_dict()
        for name, param in state_dict.items():
            if name in own_state:
                if isinstance(param, nn.Parameter):
                    param = param.data
                try:
                    own_state[name].copy_(param)
                except Exception:
                    if name.find('tail') == -1:
                        raise RuntimeError('While copying the parameter named {}, '
                                           'whose dimensions in the model are {} and '
                                           'whose dimensions in the checkpoint are {}.'
                                           .format(name, own_state[name].size(), param.size()))
            elif strict:
                legacy_mean_shift = name.startswith(('sub_mean.', 'add_mean.'))
                if name.find('tail') == -1 and not legacy_mean_shift:
                    raise KeyError('unexpected key "{}" in state_dict'
                                   .format(name))
        if strict:
            missing = [name for name in own_state.keys() if name not in state_dict]
            if missing:
                raise KeyError('missing keys in state_dict: "{}"'.format(missing))

def make_pagsr_prpf(n_resblocks=16, n_feats=64, res_scale=1,
                       scale=2, no_upsampling=False, input_dim=3,
                       use_prior=True,
                       predict_residual_only=True, base_interp_mode="bicubic",
                       use_prior_input_concat=False,
                       prior_input_dim=1,
                       prior_input_interp_mode="bicubic",
                       preupsample_input=False,
                       preupsample_mode="bicubic",
                       use_shallow_long_skip=False,
                       fusion_blocks=None,
                       fusion_se_reduction=8,
                       fusion_alpha_init=0.1,
                       **kwargs):
    args = Namespace()
    args.n_resblocks = n_resblocks
    args.n_feats = n_feats
    args.res_scale = res_scale

    args.scale = [scale]
    args.no_upsampling = no_upsampling

    args.n_colors = input_dim
    args.use_prior = use_prior
    args.use_prior_input_concat = use_prior_input_concat
    args.prior_input_dim = prior_input_dim
    args.prior_input_interp_mode = prior_input_interp_mode
    args.predict_residual_only = predict_residual_only
    args.base_interp_mode = base_interp_mode
    args.preupsample_input = preupsample_input
    args.preupsample_mode = preupsample_mode
    args.use_shallow_long_skip = use_shallow_long_skip
    args.fusion_blocks = fusion_blocks
    args.fusion_se_reduction = fusion_se_reduction
    args.fusion_alpha_init = fusion_alpha_init
    return PAGSR_PRPFNet(args)


# Backward-compatible aliases: old scripts may still import these names.
EDSR = PAGSR_PRPFNet
StagedPriorFusion = PRPF
make_edsr_baseline = make_pagsr_prpf
