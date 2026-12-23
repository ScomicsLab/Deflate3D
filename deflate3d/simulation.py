"""Thick-slice MRI acquisition simulator (Gaussian-PSF contiguous slabs & zero-PSF gaps) and Dice metrics."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d


def _gaussian_blur_z(arr_dhw: np.ndarray, sigma_vox: float) -> np.ndarray:
    if sigma_vox <= 1e-6:
        return arr_dhw.astype(np.float32, copy=True)
    return gaussian_filter1d(arr_dhw.astype(np.float32), sigma=sigma_vox, axis=0, mode="nearest")


def _sample_z_linear(arr_dhw: np.ndarray, coords: np.ndarray) -> np.ndarray:
    d = arr_dhw.shape[0]
    c = np.clip(coords, 0.0, float(d - 1))
    i0 = np.floor(c).astype(np.int64)
    i1 = np.minimum(i0 + 1, d - 1)
    w1 = (c - i0).astype(np.float32)[:, None, None]
    return (1.0 - w1) * arr_dhw[i0] + w1 * arr_dhw[i1]


def simulate_thick_slice_acquisition(
    vol_dhw: np.ndarray,
    mask_dhw: np.ndarray,
    s0: float,
    s_target: float,
    regime: str = "gaussian",
    num_classes: int = 1,
) -> Dict[str, np.ndarray | int | float | str]:
    """Simulate thick-slice MRI acquisition along depth (axis=0).

    ``regime``:
      - ``"gaussian"``: contiguous Gaussian slab PSF (``sigma_z = 0.42466 * sqrt(r^2 - 1)`` voxels) + decimation
      - ``"gap"``: zero-PSF decimation (models extreme inter-slice gaps without slab averaging)
      - ``"boxcar"``: contiguous boxcar slab averaging
    """
    d0 = int(vol_dhw.shape[0])
    if abs(s_target - s0) < 1e-6:
        mask_out = (mask_dhw > 0).astype(np.uint8) if num_classes == 1 else mask_dhw.astype(np.uint8, copy=True)
        return {
            "vol_thick": vol_dhw.astype(np.float32, copy=True),
            "mask_thick": mask_out.copy(),
            "vol_hr_crop": vol_dhw.astype(np.float32, copy=True),
            "mask_hr_crop": mask_out.copy(),
            "d_thick": d0,
            "d_hr_crop": d0,
            "s_target": float(s0),
            "s0": float(s0),
            "ratio": 1.0,
            "regime": regime,
        }

    ratio = float(s_target / s0)
    d_thick = max(2, int(math.floor(d0 / ratio)))
    d_hr_crop = min(d0, int(round(d_thick * ratio)))
    vol_crop = vol_dhw[:d_hr_crop].astype(np.float32)
    mask_crop = (
        (mask_dhw[:d_hr_crop] > 0).astype(np.uint8) if num_classes == 1 else mask_dhw[:d_hr_crop].astype(np.uint8)
    )
    centers = (np.arange(d_thick, dtype=np.float64) + 0.5) * (d_hr_crop / float(d_thick)) - 0.5

    if regime == "gap":
        idx = np.clip(np.round(centers).astype(np.int64), 0, d_hr_crop - 1)
        vol_thick = np.ascontiguousarray(vol_crop[idx], dtype=np.float32)
        mask_thick = np.ascontiguousarray(mask_crop[idx], dtype=np.uint8)
    elif regime == "gaussian":
        sigma_mm = math.sqrt(max(s_target * s_target - s0 * s0, 0.0)) / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        sigma_vox = sigma_mm / s0
        vol_thick = _sample_z_linear(_gaussian_blur_z(vol_crop, sigma_vox), centers).astype(np.float32)
        if num_classes == 1:
            mask_thick = (_sample_z_linear(_gaussian_blur_z(mask_crop.astype(np.float32), sigma_vox), centers) >= 0.5).astype(np.uint8)
        else:
            oh = np.stack(
                [_sample_z_linear(_gaussian_blur_z((mask_crop == c).astype(np.float32), sigma_vox), centers) for c in range(num_classes)],
                axis=0,
            )
            mask_thick = np.argmax(oh, axis=0).astype(np.uint8)
    elif regime == "boxcar":
        vt = torch.from_numpy(vol_crop)[None, None]
        vol_thick = F.interpolate(vt, size=(d_thick, vol_crop.shape[1], vol_crop.shape[2]), mode="area")[0, 0].numpy()
        if num_classes == 1:
            mt = torch.from_numpy(mask_crop.astype(np.float32))[None, None]
            mask_thick = (F.interpolate(mt, size=(d_thick, mask_crop.shape[1], mask_crop.shape[2]), mode="area")[0, 0].numpy() >= 0.5).astype(np.uint8)
        else:
            oh = np.stack([(mask_crop == c).astype(np.float32) for c in range(num_classes)], axis=0)
            oh_avg = F.interpolate(torch.from_numpy(oh)[None], size=(d_thick, mask_crop.shape[1], mask_crop.shape[2]), mode="area")[0].numpy()
            mask_thick = np.argmax(oh_avg, axis=0).astype(np.uint8)
    else:
        raise ValueError(f"Unknown regime '{regime}'. Choose 'gaussian', 'gap', or 'boxcar'.")

    return {
        "vol_thick": np.ascontiguousarray(vol_thick, dtype=np.float32),
        "mask_thick": np.ascontiguousarray(mask_thick, dtype=np.uint8),
        "vol_hr_crop": np.ascontiguousarray(vol_crop, dtype=np.float32),
        "mask_hr_crop": np.ascontiguousarray(mask_crop, dtype=np.uint8),
        "d_thick": int(d_thick),
        "d_hr_crop": int(d_hr_crop),
        "s_target": float(s_target),
        "s0": float(s0),
        "ratio": float(ratio),
        "regime": regime,
    }


def dice_multiclass(pred: np.ndarray, target: np.ndarray, num_classes: int = 1) -> Tuple[float, List[float]]:
    """Return ``(mean_foreground_dice, per_class_dice)``."""
    classes = [1] if num_classes == 1 else list(range(1, num_classes))
    scores: List[float] = []
    for c in classes:
        p = pred == c
        t = target == c
        inter = int(np.logical_and(p, t).sum())
        denom = int(p.sum()) + int(t.sum())
        scores.append(1.0 if denom == 0 else float(2.0 * inter / denom))
    return float(np.mean(scores)), scores
