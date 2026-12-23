"""End-to-end preprocessing, Gaussian sliding-window prediction, and NIfTI inference for Deflate3D."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import binary_fill_holes, gaussian_filter

from deflate3d.models import OfficialNNUNetPlainConvUNet, count_model_macs
from deflate3d.projector import NNUNetDeflate3DProjector, autocast_safe
from deflate3d.schedules import estimate_correlation_length_tensor, normalize_mode


def nnunet_crop_and_zscore(img_dhw: np.ndarray, use_mask_for_norm: bool = True) -> Dict:
    """Exact replica of nnU-Net v2 DefaultPreprocessor (``crop_to_nonzero`` + ``ZScoreNormalization``)."""
    arr = np.asarray(img_dhw, dtype=np.float32)
    orig_shape = tuple(int(s) for s in arr.shape)
    if use_mask_for_norm:
        nz_mask = binary_fill_holes(arr != 0)
        coords = np.argwhere(nz_mask)
        if coords.size == 0:
            z0, y0, x0 = 0, 0, 0
            z1, y1, x1 = orig_shape
            nz_mask = np.ones(orig_shape, dtype=bool)
        else:
            z0, y0, x0 = (int(v) for v in coords.min(axis=0))
            z1, y1, x1 = (int(v) + 1 for v in coords.max(axis=0))
        cropped = arr[z0:z1, y0:y1, x0:x1].copy()
        nz_crop = nz_mask[z0:z1, y0:y1, x0:x1]
        mu = float(cropped[nz_crop].mean())
        sd = float(cropped[nz_crop].std())
        cropped[nz_crop] = (cropped[nz_crop] - mu) / max(sd, 1e-8)
        cropped[~nz_crop] = 0.0
        bbox = ((z0, z1), (y0, y1), (x0, x1))
    else:
        bbox = ((0, orig_shape[0]), (0, orig_shape[1]), (0, orig_shape[2]))
        cropped = arr.copy()
        nz_crop = np.ones(orig_shape, dtype=bool)
        mu = float(cropped.mean())
        sd = float(cropped.std())
        cropped = (cropped - mu) / max(sd, 1e-8)

    return {
        "image_norm": np.ascontiguousarray(cropped, dtype=np.float32),
        "nz_mask_crop": np.ascontiguousarray(nz_crop, dtype=bool),
        "bbox": bbox,
        "orig_shape": orig_shape,
        "mean": mu,
        "std": sd,
    }


_GAUSS_CACHE: Dict[Tuple[Tuple[int, int, int], float, str], torch.Tensor] = {}


def nnunet_gaussian_importance_map(
    patch_size: Tuple[int, int, int],
    device: torch.device,
    sigma_scale: float = 1.0 / 8.0,
) -> torch.Tensor:
    """Exact nnU-Net v2 Gaussian importance map replacing only exact zeros with the minimum nonzero weight."""
    key = (tuple(int(s) for s in patch_size), float(sigma_scale), str(device))
    if key not in _GAUSS_CACHE:
        p = key[0]
        tmp = np.zeros(p, dtype=np.float32)
        center = tuple(s // 2 for s in p)
        sigmas = [max(1e-3, float(s) * float(sigma_scale)) for s in p]
        tmp[center] = 1.0
        g = gaussian_filter(tmp, sigmas, 0, mode="constant", cval=0.0)
        g = g / max(1e-8, float(g.max()))
        nz = g[g != 0]
        if nz.size > 0:
            g[g == 0] = float(nz.min())
        _GAUSS_CACHE[key] = torch.from_numpy(g.astype(np.float32)).to(device)[None, None]
    return _GAUSS_CACHE[key]


def compute_tile_starts(dim_size: int, tile_size: int, step_size: float = 0.5) -> List[int]:
    if dim_size <= tile_size:
        return [0]
    n_steps = int(math.ceil((dim_size - tile_size) / max(1.0, tile_size * step_size))) + 1
    if n_steps <= 1:
        return [0]
    actual_step = float(dim_size - tile_size) / float(n_steps - 1)
    return [int(round(i * actual_step)) for i in range(n_steps)]


def compute_thick_patch_depth(orig_patch_d: int, d_thick: int, active_z_downs: int, ratio: float) -> int:
    """Choose physically matched through-plane sliding-window patch depth on a coarse grid."""
    if ratio <= 1.0 + 1e-6:
        return int(orig_patch_d)
    mult_z = max(1, 2 ** int(active_z_downs))
    target_d = max(mult_z, int(round(float(orig_patch_d) / float(ratio))))
    target_d = int(math.ceil(target_d / float(mult_z))) * mult_z
    if d_thick <= target_d:
        return max(mult_z, int(math.ceil(d_thick / float(mult_z))) * mult_z)
    return min(target_d, int(orig_patch_d))


@torch.no_grad()
def sliding_window_predict(
    model: OfficialNNUNetPlainConvUNet,
    x_full: torch.Tensor,
    patch_size_dhw: Tuple[int, int, int],
    tile_step_size: float = 0.5,
    use_mirroring: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, int]:
    """GPU-native Gaussian-weighted overlapping 3D sliding-window prediction."""
    if x_full.ndim != 5 or x_full.shape[0] != 1:
        raise ValueError(f"Expected input [1, C, D, H, W], got {tuple(x_full.shape)}")
    device = x_full.device
    D, H, W = int(x_full.shape[2]), int(x_full.shape[3]), int(x_full.shape[4])
    pD, pH, pW = (int(v) for v in patch_size_dhw)

    pad_d, pad_h, pad_w = max(0, pD - D), max(0, pH - H), max(0, pW - W)
    pd0, pd1 = pad_d // 2, pad_d - pad_d // 2
    ph0, ph1 = pad_h // 2, pad_h - pad_h // 2
    pw0, pw1 = pad_w // 2, pad_w - pad_w // 2
    x_pad = F.pad(x_full, (pw0, pw1, ph0, ph1, pd0, pd1), mode="constant", value=0.0) if (pad_d or pad_h or pad_w) else x_full

    Dp, Hp, Wp = int(x_pad.shape[2]), int(x_pad.shape[3]), int(x_pad.shape[4])
    gauss = nnunet_gaussian_importance_map((pD, pH, pW), device=device)
    out_acc = torch.zeros((1, model.num_classes, Dp, Hp, Wp), device=device, dtype=torch.float32)
    w_acc = torch.zeros((1, 1, Dp, Hp, Wp), device=device, dtype=torch.float32)

    z_starts = compute_tile_starts(Dp, pD, tile_step_size)
    y_starts = compute_tile_starts(Hp, pH, tile_step_size)
    x_starts = compute_tile_starts(Wp, pW, tile_step_size)
    mirror_axes = ((), (2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4)) if use_mirroring else ((),)

    n_tiles = 0
    for zs in z_starts:
        for ys in y_starts:
            for xs in x_starts:
                n_tiles += 1
                patch = x_pad[:, :, zs : zs + pD, ys : ys + pH, xs : xs + pW]
                if not use_mirroring:
                    with autocast_safe(device, dtype=amp_dtype):
                        pred_p = model(patch).float()
                else:
                    pred_p = torch.zeros((1, model.num_classes, pD, pH, pW), device=device, dtype=torch.float32)
                    for axes in mirror_axes:
                        pin = torch.flip(patch, dims=axes) if axes else patch
                        with autocast_safe(device, dtype=amp_dtype):
                            lg = model(pin).float()
                        if axes:
                            lg = torch.flip(lg, dims=axes)
                        pred_p += lg
                    pred_p /= float(len(mirror_axes))
                out_acc[:, :, zs : zs + pD, ys : ys + pH, xs : xs + pW] += pred_p * gauss
                w_acc[:, :, zs : zs + pD, ys : ys + pH, xs : xs + pW] += gauss

    out_full = out_acc / torch.clamp(w_acc, min=1e-8)
    return out_full[:, :, pd0 : pd0 + D, ph0 : ph0 + H, pw0 : pw0 + W], n_tiles


def uncrop_to_full(
    pred_crop: np.ndarray,
    bbox: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]],
    orig_shape: Tuple[int, int, int],
) -> np.ndarray:
    """Restore a cropped prediction mask back into full original volume coordinates."""
    (z0, z1), (y0, y1), (x0, x1) = bbox
    if pred_crop.shape == orig_shape and z0 == 0 and y0 == 0 and x0 == 0:
        return pred_crop
    full = np.zeros(orig_shape, dtype=pred_crop.dtype)
    full[z0:z1, y0:y1, x0:x1] = pred_crop
    return full


def compute_sliding_window_gflops(
    model: nn.Module,
    vol_dhw: Tuple[int, int, int],
    patch_dhw: Tuple[int, int, int],
    tile_step_size: float = 0.5,
) -> Tuple[float, int]:
    """Return total GFLOPs (2 * MACs / 1e9) and tile count for sliding-window inference."""
    D, H, W = (int(v) for v in vol_dhw)
    pD, pH, pW = (int(v) for v in patch_dhw)
    n_tiles = (
        len(compute_tile_starts(max(D, pD), pD, tile_step_size))
        * len(compute_tile_starts(max(H, pH), pH, tile_step_size))
        * len(compute_tile_starts(max(W, pW), pW, tile_step_size))
    )
    dev = next(model.parameters()).device
    macs = count_model_macs(model, (1, 1, pD, pH, pW), device=dev)
    return float(2.0 * macs * n_tiles / 1e9), int(n_tiles)


@torch.no_grad()
def predict_nifti_nnunet(
    input_path: str | Path,
    output_path: str | Path,
    projector: NNUNetDeflate3DProjector,
    s0: float,
    patch_orig: Tuple[int, int, int],
    use_mask_for_norm: bool = True,
    mode: str = "ou",
    spacing_z: Optional[float] = None,
    fixed_corr_length: Optional[float] = None,
    partial_spacing: Optional[float] = None,
    tile_step_size: float = 0.5,
    use_mirroring: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    posteriors_path: Optional[str | Path] = None,
) -> Dict:
    """Run direct or partial-resampling Deflate3D inference on a NIfTI scan using a frozen nnU-Net v2 model.

    Saves predicted segmentation labels in the exact native NIfTI geometry (affine & header).
    """
    nii = nib.load(str(input_path))
    zooms = tuple(float(z) for z in nii.header.get_zooms()[:3])
    s_in = float(spacing_z) if spacing_z is not None else float(zooms[2])
    img_dhw = np.asarray(nii.dataobj, dtype=np.float32).transpose(2, 1, 0)

    prep = nnunet_crop_and_zscore(img_dhw, use_mask_for_norm=use_mask_for_norm)
    vt_norm = prep["image_norm"]
    dt_c, H_c, W_c = vt_norm.shape
    device = projector.device
    x_t = torch.from_numpy(vt_norm)[None, None].to(device)

    m_key = normalize_mode(mode)
    rho_z, cl_used = None, fixed_corr_length
    if m_key in ("ou", "v1s_oua") and cl_used is None:
        fg = torch.from_numpy(prep["nz_mask_crop"])[None, None].to(device) if use_mask_for_norm else None
        rho_z, cl_used = estimate_correlation_length_tensor(x_t, s_in, mask_mode="all", fg_mask=fg)

    # Optional partial resampling to intermediate spacing s_inter in (s0, s_in)
    if partial_spacing is not None and float(partial_spacing) < s_in - 1e-4:
        s_target = max(float(s0), float(partial_spacing))
        d_inter = max(2, int(round(dt_c * (s_in / s_target))))
        s_eff = float(dt_c * s_in) / float(d_inter)
        x_run = F.interpolate(x_t, size=(d_inter, H_c, W_c), mode="trilinear", align_corners=False)
    else:
        s_eff = s_in
        x_run = x_t

    model, sched = projector.project_inplace(s0=s0, s=s_eff, mode=m_key, corr_length=cl_used)
    ratio_eff = max(1.0, float(s_eff) / float(s0))
    pd_run = compute_thick_patch_depth(patch_orig[0], int(x_run.shape[2]), model.active_z_downs, ratio_eff)
    logits, n_tiles = sliding_window_predict(
        model,
        x_run,
        (pd_run, patch_orig[1], patch_orig[2]),
        tile_step_size=tile_step_size,
        use_mirroring=use_mirroring,
        amp_dtype=amp_dtype,
    )
    if int(logits.shape[2]) != dt_c:
        logits = F.interpolate(logits, size=(dt_c, H_c, W_c), mode="trilinear", align_corners=False)

    pred_crop = torch.argmax(logits[0], dim=0).cpu().numpy().astype(np.uint8)
    pred_full_dhw = uncrop_to_full(pred_crop, prep["bbox"], prep["orig_shape"])
    pred_xyz = pred_full_dhw.transpose(2, 1, 0)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(pred_xyz, nii.affine, nii.header), str(out_p))

    if posteriors_path is not None:
        probs_crop = torch.softmax(logits[0], dim=0).cpu().numpy().astype(np.float32)  # [C, D, H, W]
        probs_full = np.zeros((probs_crop.shape[0],) + prep["orig_shape"], dtype=np.float32)
        (z0, z1), (y0, y1), (x0, x1) = prep["bbox"]
        probs_full[:, z0:z1, y0:y1, x0:x1] = probs_crop
        probs_xyzc = probs_full.transpose(3, 2, 1, 0)
        pp = Path(posteriors_path)
        pp.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(probs_xyzc, nii.affine), str(pp))

    return {
        "input": str(input_path),
        "output": str(out_p),
        "input_shape_dhw": list(prep["orig_shape"]),
        "s0_mm": float(s0),
        "s_in_mm": float(s_in),
        "s_eff_mm": float(s_eff),
        "mode": m_key,
        "rho_z": None if rho_z is None else round(float(rho_z), 5),
        "corr_length_mm": None if cl_used is None else round(float(cl_used), 3),
        "adapted_z_strides": sched.adapted_z_strides,
        "gamma_syms": [round(g, 4) for g in sched.gamma_syms],
        "gamma_antis": [round(g, 4) for g in sched.gamma_antis],
        "n_tiles": int(n_tiles),
        "patch_dhw": [int(pd_run), int(patch_orig[1]), int(patch_orig[2])],
    }
