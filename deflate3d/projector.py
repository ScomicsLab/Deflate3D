"""In-place working-copy projectors for Deflate3D adaptation (ResUNet3D, PlainConvUNet3D, official nnU-Net v2)."""

from __future__ import annotations

import contextlib
import copy
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn

from deflate3d.kernels import (
    collapse_conv_transpose3d_weight,
    deflate_kernel_3d,
    zero_offcenter_kernel_3d,
)
from deflate3d.models import OfficialNNUNetPlainConvUNet, PlainConvUNet3D, ResUNet3D
from deflate3d.schedules import (
    StageSchedule,
    compute_anisotropic_schedule,
    estimate_correlation_length_tensor,
    normalize_mode,
)

UNet3D = Union[ResUNet3D, PlainConvUNet3D]


def autocast_safe(device: torch.device, dtype: torch.dtype = torch.bfloat16):
    """Mixed-precision autocast with ``cache_enabled=False`` to avoid stale PyTorch 2.6 bf16 parameter caches."""
    if device.type == "cuda" and dtype != torch.float32:
        return torch.amp.autocast("cuda", dtype=dtype, cache_enabled=False)
    return contextlib.nullcontext()


@torch.no_grad()
def forward_with_adabn(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Zero-mutation per-volume AdaBN forward pass for BatchNorm3d networks."""
    saved: List[Tuple[nn.BatchNorm3d, bool, bool]] = []
    for mod in model.modules():
        if isinstance(mod, nn.BatchNorm3d):
            saved.append((mod, mod.training, mod.track_running_stats))
            mod.track_running_stats = False
            mod.train()
    try:
        return model(x)
    finally:
        for mod, was_train, was_track in saved:
            mod.track_running_stats = was_track
            mod.train(was_train)


def _cache_depth3_conv(conv_mod: nn.Conv3d) -> Tuple:
    w = conv_mod.weight.detach()
    w_orig = w.clone().contiguous()
    w_m1 = w_orig[:, :, 0:1].contiguous()
    w_0 = w_orig[:, :, 1:2].contiguous()
    w_p1 = w_orig[:, :, 2:3].contiguous()
    w_offsum = (w_m1 + w_p1).contiguous()
    w_sym = (0.5 * w_offsum).contiguous()
    w_anti = (0.5 * (w_p1 - w_m1)).contiguous()
    return (conv_mod.weight, w_orig, w_0, w_sym, w_anti, w_offsum)


def _update_cached_conv_inplace(entry: Tuple, gs: float, ga: float, zero_offcenter: bool = False) -> None:
    w_param, w_orig, w_0, w_sym, w_anti, w_offsum = entry
    if zero_offcenter:
        w_param.zero_()
        w_param[:, :, 1:2].copy_(w_0)
        return
    if gs == 1.0 and ga == 1.0:
        w_param.copy_(w_orig)
        return
    torch.mul(w_sym, gs, out=w_param[:, :, 0:1])
    w_param[:, :, 0:1].add_(w_anti, alpha=-ga)
    w_param[:, :, 1:2].copy_(w_0).add_(w_offsum, alpha=1.0 - gs)
    torch.mul(w_sym, gs, out=w_param[:, :, 2:3])
    w_param[:, :, 2:3].add_(w_anti, alpha=ga)


def adapt_unet_copy(
    base_model: UNet3D,
    s0: float,
    s: float,
    mode: str = "ou",
    corr_length: Optional[float] = None,
) -> Tuple[UNet3D, StageSchedule]:
    """Return a newly adapted copy of a ``ResUNet3D`` or ``PlainConvUNet3D`` without mutating ``base_model``."""
    m_key = normalize_mode(mode)
    q = [1] + [2] * (base_model.n_stages - 1)
    sched = compute_anisotropic_schedule(s0, s, q, mode=m_key, corr_length=corr_length)
    model = copy.deepcopy(base_model).eval()
    model.active_z_downs = sched.n_active_z_downs
    if m_key == "native":
        return model, sched

    with torch.no_grad():
        for l, enc in enumerate(model.enc_stages):
            if l == 0:
                gs1, ga1 = sched.gamma_syms[0], sched.gamma_antis[0]
                gs2, ga2 = sched.gamma_syms[0], sched.gamma_antis[0]
            else:
                skip = sched.skip_z_downs[l - 1]
                gs1, ga1 = sched.gamma_syms[l - 1], sched.gamma_antis[l - 1]
                gs2, ga2 = sched.gamma_syms[l], sched.gamma_antis[l]
                if skip:
                    new_st = (1, 2, 2)
                    enc.stride = new_st
                    enc.conv1.stride = new_st
                    enc.conv1.conv.stride = new_st
                    if hasattr(enc, "shortcut") and isinstance(enc.shortcut, nn.Sequential):
                        enc.shortcut[0].stride = new_st
            if m_key == "naive_zero":
                enc.conv1.conv.weight.copy_(zero_offcenter_kernel_3d(enc.conv1.conv.weight))
                enc.conv2.conv.weight.copy_(zero_offcenter_kernel_3d(enc.conv2.conv.weight))
            elif m_key != "stride_only":
                enc.conv1.conv.weight.copy_(deflate_kernel_3d(enc.conv1.conv.weight, gs1, ga1))
                enc.conv2.conv.weight.copy_(deflate_kernel_3d(enc.conv2.conv.weight, gs2, ga2))

        for idx, (up, dec) in enumerate(zip(model.upsamplers, model.dec_stages)):
            stage_l = model.n_stages - 2 - idx
            skip = sched.skip_z_downs[stage_l]
            if skip:
                if up.upsample_mode == "trilinear":
                    up.scale_z = 1
                else:
                    old_d = up.deconv
                    new_d = nn.ConvTranspose3d(
                        old_d.in_channels,
                        old_d.out_channels,
                        kernel_size=(1, 2, 2),
                        stride=(1, 2, 2),
                        bias=(old_d.bias is not None),
                    ).to(device=old_d.weight.device, dtype=old_d.weight.dtype)
                    new_d.weight.copy_(collapse_conv_transpose3d_weight(old_d.weight))
                    if old_d.bias is not None:
                        new_d.bias.copy_(old_d.bias)
                    up.deconv = new_d
            gs_d, ga_d = sched.gamma_syms[stage_l], sched.gamma_antis[stage_l]
            if m_key == "naive_zero":
                dec.conv1.conv.weight.copy_(zero_offcenter_kernel_3d(dec.conv1.conv.weight))
                dec.conv2.conv.weight.copy_(zero_offcenter_kernel_3d(dec.conv2.conv.weight))
            elif m_key != "stride_only":
                dec.conv1.conv.weight.copy_(deflate_kernel_3d(dec.conv1.conv.weight, gs_d, ga_d))
                dec.conv2.conv.weight.copy_(deflate_kernel_3d(dec.conv2.conv.weight, gs_d, ga_d))

    return model, sched


def adapt_nnunet_copy(
    base_model: OfficialNNUNetPlainConvUNet,
    s0: float,
    s: float,
    mode: str = "ou",
    corr_length: Optional[float] = None,
) -> Tuple[OfficialNNUNetPlainConvUNet, StageSchedule]:
    """Return a newly adapted copy of an official nnU-Net v2 ``PlainConvUNet`` without mutating ``base_model``."""
    m_key = normalize_mode(mode)
    q = [st_t[0] for st_t in base_model.strides_orig]
    sched = compute_anisotropic_schedule(s0, s, q, mode=m_key, corr_length=corr_length)
    model = copy.deepcopy(base_model).eval()
    model.active_z_downs = sched.n_active_z_downs
    if m_key == "native":
        return model, sched

    with torch.no_grad():
        for l in range(model.n_stages):
            convs = model.encoder.stages[l][0].convs
            if l == 0:
                gs1, ga1 = sched.gamma_syms[0], sched.gamma_antis[0]
                gs2, ga2 = sched.gamma_syms[0], sched.gamma_antis[0]
            else:
                skip = sched.skip_z_downs[l - 1]
                gs1, ga1 = sched.gamma_syms[l - 1], sched.gamma_antis[l - 1]
                gs2, ga2 = sched.gamma_syms[l], sched.gamma_antis[l]
                if skip:
                    orig_st = model.strides_orig[l]
                    if orig_st[0] != 2:
                        raise AssertionError(f"Cannot collapse stage {l} with native q={orig_st[0]}")
                    convs[0].conv.stride = (1, orig_st[1], orig_st[2])
            for ci, cblk in enumerate(convs):
                gs, ga = (gs1, ga1) if ci == 0 else (gs2, ga2)
                if m_key == "naive_zero":
                    cblk.conv.weight.copy_(zero_offcenter_kernel_3d(cblk.conv.weight))
                elif m_key != "stride_only":
                    cblk.conv.weight.copy_(deflate_kernel_3d(cblk.conv.weight, gs, ga))

        for i in range(len(model.decoder.stages)):
            stage_l = model.n_stages - 2 - i
            skip = sched.skip_z_downs[stage_l]
            if skip:
                old_d = model.decoder.transpconvs[i]
                st_orig = old_d.stride
                new_d = nn.ConvTranspose3d(
                    old_d.in_channels,
                    old_d.out_channels,
                    kernel_size=(1, st_orig[1], st_orig[2]),
                    stride=(1, st_orig[1], st_orig[2]),
                    bias=(old_d.bias is not None),
                ).to(device=old_d.weight.device, dtype=old_d.weight.dtype)
                new_d.weight.copy_(collapse_conv_transpose3d_weight(old_d.weight))
                if old_d.bias is not None:
                    new_d.bias.copy_(old_d.bias)
                model.decoder.transpconvs[i] = new_d
            gs_d, ga_d = sched.gamma_syms[stage_l], sched.gamma_antis[stage_l]
            for cblk in model.decoder.stages[i].convs:
                if m_key == "naive_zero":
                    cblk.conv.weight.copy_(zero_offcenter_kernel_3d(cblk.conv.weight))
                elif m_key != "stride_only":
                    cblk.conv.weight.copy_(deflate_kernel_3d(cblk.conv.weight, gs_d, ga_d))

    return model, sched


class Deflate3DProjector:
    """In-place cached projector for ``ResUNet3D`` and ``PlainConvUNet3D`` (one working copy at setup, zero per-scan copies)."""

    def __init__(self, base_model: UNet3D, device: Optional[torch.device] = None):
        self.model: UNet3D = copy.deepcopy(base_model).eval()
        if device is not None:
            self.model = self.model.to(device)
        self.n_stages = self.model.n_stages
        self.q_strides = [1] + [2] * (self.n_stages - 1)
        self._enc_cache: List[Tuple[Tuple, Tuple]] = []
        self._dec_cache: List[Tuple[Tuple, Tuple]] = []
        self._up_deconvs: List[Optional[Tuple[nn.ConvTranspose3d, nn.ConvTranspose3d]]] = []

        with torch.no_grad():
            for enc in self.model.enc_stages:
                self._enc_cache.append((_cache_depth3_conv(enc.conv1.conv), _cache_depth3_conv(enc.conv2.conv)))
            for up, dec in zip(self.model.upsamplers, self.model.dec_stages):
                self._dec_cache.append((_cache_depth3_conv(dec.conv1.conv), _cache_depth3_conv(dec.conv2.conv)))
                if up.upsample_mode == "conv_transpose":
                    d_full = up.deconv
                    d_flat = nn.ConvTranspose3d(
                        d_full.in_channels,
                        d_full.out_channels,
                        kernel_size=(1, 2, 2),
                        stride=(1, 2, 2),
                        bias=(d_full.bias is not None),
                    ).to(device=d_full.weight.device, dtype=d_full.weight.dtype)
                    d_flat.weight.copy_(collapse_conv_transpose3d_weight(d_full.weight))
                    if d_full.bias is not None:
                        d_flat.bias.copy_(d_full.bias)
                    self._up_deconvs.append((d_full, d_flat))
                else:
                    self._up_deconvs.append(None)

    @torch.no_grad()
    def apply_schedule_inplace(self, sched: StageSchedule, zero_offcenter: bool = False) -> Tuple[UNet3D, StageSchedule]:
        self.model.active_z_downs = sched.n_active_z_downs
        for l, (enc, (c1, c2)) in enumerate(zip(self.model.enc_stages, self._enc_cache)):
            if l == 0:
                gs1, ga1 = sched.gamma_syms[0], sched.gamma_antis[0]
                gs2, ga2 = sched.gamma_syms[0], sched.gamma_antis[0]
            else:
                skip = bool(sched.skip_z_downs[l - 1])
                new_st = (1, 2, 2) if skip else (2, 2, 2)
                if enc.stride != new_st:
                    enc.stride = new_st
                    enc.conv1.stride = new_st
                    enc.conv1.conv.stride = new_st
                    if hasattr(enc, "shortcut") and isinstance(enc.shortcut, nn.Sequential):
                        enc.shortcut[0].stride = new_st
                gs1, ga1 = sched.gamma_syms[l - 1], sched.gamma_antis[l - 1]
                gs2, ga2 = sched.gamma_syms[l], sched.gamma_antis[l]
            _update_cached_conv_inplace(c1, gs1, ga1, zero_offcenter=zero_offcenter)
            _update_cached_conv_inplace(c2, gs2, ga2, zero_offcenter=zero_offcenter)

        for idx, (up, (c1, c2), deconvs) in enumerate(
            zip(self.model.upsamplers, self._dec_cache, self._up_deconvs)
        ):
            stage_l = self.n_stages - 2 - idx
            skip = bool(sched.skip_z_downs[stage_l])
            if up.upsample_mode == "trilinear":
                up.scale_z = 1 if skip else 2
            else:
                d_full, d_flat = deconvs
                up.deconv = d_flat if skip else d_full
            gs_d, ga_d = sched.gamma_syms[stage_l], sched.gamma_antis[stage_l]
            _update_cached_conv_inplace(c1, gs_d, ga_d, zero_offcenter=zero_offcenter)
            _update_cached_conv_inplace(c2, gs_d, ga_d, zero_offcenter=zero_offcenter)
        return self.model, sched

    @torch.no_grad()
    def project_inplace(
        self,
        s0: float,
        s: float,
        mode: str = "ou",
        corr_length: Optional[float] = None,
    ) -> Tuple[UNet3D, StageSchedule]:
        m_key = normalize_mode(mode)
        sched = compute_anisotropic_schedule(s0, s, self.q_strides, mode=m_key, corr_length=corr_length)
        return self.apply_schedule_inplace(sched, zero_offcenter=(m_key == "naive_zero"))

    @torch.no_grad()
    def infer_single(
        self,
        x_thick: torch.Tensor,
        s0: float,
        s: float,
        mode: str = "ou",
        corr_length: Optional[float] = None,
        mask_mode: str = "p20",
        use_adabn: bool = False,
        amp_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Run adapted inference on a single volume ``[1, C, D, H, W]``."""
        m_key = normalize_mode(mode)
        cl = corr_length
        if m_key in ("ou", "v1s_oua") and cl is None:
            _, cl = estimate_correlation_length_tensor(x_thick, s, mask_mode=mask_mode)
        self.project_inplace(s0, s, mode=m_key, corr_length=cl)
        with autocast_safe(x_thick.device, dtype=amp_dtype):
            if use_adabn:
                return forward_with_adabn(self.model, x_thick)
            return self.model(x_thick)


@torch.no_grad()
def infer_ou_per_sample(
    projector: Deflate3DProjector,
    x_thick: torch.Tensor,
    s0: float,
    s: float,
    mode: str = "ou",
    mask_mode: str = "nonzero",
    use_adabn: bool = False,
    amp_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Batch-safe per-volume dynamic OU inference for ``B >= 1`` (isolates each sample's correlation length)."""
    if x_thick.shape[0] == 1:
        return projector.infer_single(
            x_thick, s0=s0, s=s, mode=mode, mask_mode=mask_mode, use_adabn=use_adabn, amp_dtype=amp_dtype
        )
    outs = [
        projector.infer_single(
            x_thick[b : b + 1], s0=s0, s=s, mode=mode, mask_mode=mask_mode, use_adabn=use_adabn, amp_dtype=amp_dtype
        )
        for b in range(int(x_thick.shape[0]))
    ]
    return torch.cat(outs, dim=0)


class NNUNetDeflate3DProjector:
    """In-place cached projector for official MIC-DKFZ nnU-Net v2 ``PlainConvUNet`` checkpoints."""

    def __init__(self, base_model: OfficialNNUNetPlainConvUNet, device: Optional[torch.device] = None):
        self.model: OfficialNNUNetPlainConvUNet = copy.deepcopy(base_model).eval()
        if device is not None:
            self.model = self.model.to(device)
        self.device = next(self.model.parameters()).device
        self.n_stages = int(self.model.n_stages)
        self.strides_orig = [tuple(int(v) for v in st_t) for st_t in self.model.strides_orig]
        self.q_strides = [st_t[0] for st_t in self.strides_orig]

        self._enc_cache: List[List[Tuple]] = []
        self._dec_cache: List[List[Tuple]] = []
        self._deconvs: List[Optional[Tuple[nn.ConvTranspose3d, nn.ConvTranspose3d]]] = []

        with torch.no_grad():
            for l in range(self.n_stages):
                convs = self.model.encoder.stages[l][0].convs
                self._enc_cache.append([_cache_depth3_conv(cblk.conv) for cblk in convs])

            for i in range(len(self.model.decoder.stages)):
                d_full = self.model.decoder.transpconvs[i]
                if d_full.stride[0] == 2 and d_full.weight.shape[2] == 2:
                    st_orig = d_full.stride
                    d_flat = nn.ConvTranspose3d(
                        d_full.in_channels,
                        d_full.out_channels,
                        kernel_size=(1, st_orig[1], st_orig[2]),
                        stride=(1, st_orig[1], st_orig[2]),
                        bias=(d_full.bias is not None),
                    ).to(device=d_full.weight.device, dtype=d_full.weight.dtype)
                    d_flat.weight.copy_(collapse_conv_transpose3d_weight(d_full.weight))
                    if d_full.bias is not None:
                        d_flat.bias.copy_(d_full.bias)
                    self._deconvs.append((d_full, d_flat))
                else:
                    self._deconvs.append(None)
                convs_d = self.model.decoder.stages[i].convs
                self._dec_cache.append([_cache_depth3_conv(cblk.conv) for cblk in convs_d])

    @torch.no_grad()
    def apply_schedule_inplace(
        self,
        sched: StageSchedule,
        zero_offcenter: bool = False,
    ) -> Tuple[OfficialNNUNetPlainConvUNet, StageSchedule]:
        self.model.active_z_downs = sched.n_active_z_downs
        for l in range(self.n_stages):
            convs = self.model.encoder.stages[l][0].convs
            orig_st = self.strides_orig[l]
            if l == 0:
                gs1, ga1 = sched.gamma_syms[0], sched.gamma_antis[0]
                gs2, ga2 = sched.gamma_syms[0], sched.gamma_antis[0]
            else:
                skip = bool(sched.skip_z_downs[l - 1])
                if skip:
                    if orig_st[0] != 2:
                        raise AssertionError(f"Cannot collapse stage {l} with native q={orig_st[0]}")
                    convs[0].conv.stride = (1, orig_st[1], orig_st[2])
                else:
                    convs[0].conv.stride = orig_st
                gs1, ga1 = sched.gamma_syms[l - 1], sched.gamma_antis[l - 1]
                gs2, ga2 = sched.gamma_syms[l], sched.gamma_antis[l]
            for ci, entry in enumerate(self._enc_cache[l]):
                gs, ga = (gs1, ga1) if ci == 0 else (gs2, ga2)
                _update_cached_conv_inplace(entry, gs, ga, zero_offcenter=zero_offcenter)

        for i in range(len(self.model.decoder.stages)):
            stage_l = self.n_stages - 2 - i
            skip = bool(sched.skip_z_downs[stage_l])
            pair = self._deconvs[i]
            if pair is not None:
                d_full, d_flat = pair
                self.model.decoder.transpconvs[i] = d_flat if skip else d_full
            elif skip:
                raise AssertionError(f"Attempted to collapse native q=1 deconv at decoder stage {i}")
            gs_d, ga_d = sched.gamma_syms[stage_l], sched.gamma_antis[stage_l]
            for entry in self._dec_cache[i]:
                _update_cached_conv_inplace(entry, gs_d, ga_d, zero_offcenter=zero_offcenter)

        return self.model, sched

    @torch.no_grad()
    def project_inplace(
        self,
        s0: float,
        s: float,
        mode: str = "ou",
        corr_length: Optional[float] = None,
    ) -> Tuple[OfficialNNUNetPlainConvUNet, StageSchedule]:
        m_key = normalize_mode(mode)
        sched = compute_anisotropic_schedule(s0, s, self.q_strides, mode=m_key, corr_length=corr_length)
        return self.apply_schedule_inplace(sched, zero_offcenter=(m_key == "naive_zero"))
