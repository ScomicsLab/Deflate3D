"""Stage-wise anisotropic stride schedules, Ornstein-Uhlenbeck gains, and lag-1 correlation estimation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch


def compute_gamma_linear(s0_l: float, s_l: float) -> float:
    """First-moment linear deflation gain: ``min(1.0, s0_l / s_l)`` (Deflate3D-V1 / multigrid linear restriction)."""
    if s_l <= 0.0 or s0_l <= 0.0:
        raise ValueError(f"Spacings must be positive, got s0_l={s0_l}, s_l={s_l}")
    if s_l <= s0_l:
        return 1.0
    if math.isinf(s_l):
        return 0.0
    return float(min(1.0, s0_l / s_l))


def compute_gamma_sym_ou(s0_l: float, s_l: float, corr_length: float) -> float:
    """Hyperbolic-sine OU symmetric damping gain: ``sinh(s0_l / L) / sinh(s_l / L)``."""
    if s_l <= 0.0 or s0_l <= 0.0 or corr_length <= 0.0:
        raise ValueError(f"Invalid args: s0_l={s0_l}, s_l={s_l}, L={corr_length}")
    if s_l <= s0_l:
        return 1.0
    if math.isinf(s_l):
        return 0.0
    if math.isinf(corr_length):
        return float(s0_l / s_l)
    u = s0_l / corr_length
    v = s_l / corr_length
    if v < 1e-5:
        return float(s0_l / s_l)
    if v > 40.0:
        return float(math.exp(u - v) * (-math.expm1(-2.0 * u)))
    return float(math.sinh(u) / math.sinh(v))


def compute_gamma_anti_static(s0_l: float, s_l: float) -> float:
    """Long-correlation-limit antisymmetric variance gain: ``sqrt(min(1.0, s0_l / s_l))`` (Deflate3D-Static)."""
    return float(math.sqrt(compute_gamma_linear(s0_l, s_l)))


def compute_gamma_anti_ou(s0_l: float, s_l: float, corr_length: float) -> float:
    """Closed-form OU antisymmetric variance-matching gain (Theorem 1ii / Eq. 6):

    ``gamma_anti^OU = sqrt((1 - exp(-2 * s0_l / L)) / (1 - exp(-2 * s_l / L)))``.
    """
    if s_l <= 0.0 or s0_l <= 0.0 or corr_length <= 0.0:
        raise ValueError(f"Invalid args: s0_l={s0_l}, s_l={s_l}, L={corr_length}")
    if s_l <= s0_l:
        return 1.0
    if math.isinf(corr_length):
        return float(math.sqrt(s0_l / s_l))
    u = s0_l / corr_length
    if math.isinf(s_l):
        return float(math.sqrt(-math.expm1(-2.0 * u)))
    v = s_l / corr_length
    if v < 1e-6:
        return float(math.sqrt(s0_l / s_l))
    num = -math.expm1(-2.0 * u)
    den = -math.expm1(-2.0 * v)
    return float(math.sqrt(max(0.0, num / den)))


_MODE_ALIASES = {
    "ou": "ou",
    "deflate3d_ou": "ou",
    "v2_varnorm_ou": "ou",
    "static": "static",
    "deflate3d_static": "static",
    "v2_varnorm": "static",
    "v1": "v1",
    "deflate3d_v1": "v1",
    "v1_dc": "v1",
    "stride_only": "stride_only",
    "stride": "stride_only",
    "native": "native",
    "2d": "2d",
    "gamma_0_2d": "2d",
    "v1s_oua": "v1s_oua",
    "v1_sym_plus_ou_anti": "v1s_oua",
    "global_v1": "global_v1",
    "naive_zero": "naive_zero",
}


def normalize_mode(mode: str) -> str:
    key = mode.strip().lower().replace("-", "_")
    if key not in _MODE_ALIASES:
        raise ValueError(
            f"Unknown Deflate3D mode '{mode}'. Supported modes: "
            "ou, static, v1, stride_only, native, 2d, v1s_oua, global_v1, naive_zero."
        )
    return _MODE_ALIASES[key]


def compute_pair_gammas(
    s0_l: float,
    s_l: float,
    mode: str = "ou",
    corr_length: Optional[float] = None,
) -> Tuple[float, float]:
    """Return ``(gamma_sym, gamma_anti)`` at one network stage for the requested adaptation mode."""
    m = normalize_mode(mode)
    if m in ("native", "stride_only"):
        return 1.0, 1.0
    if m in ("2d", "naive_zero"):
        return 0.0, 0.0
    if m in ("v1", "global_v1"):
        g = compute_gamma_linear(s0_l, s_l)
        return g, g
    if m == "static":
        return compute_gamma_linear(s0_l, s_l), compute_gamma_anti_static(s0_l, s_l)
    if m == "ou":
        if corr_length is None:
            raise ValueError("corr_length (mm) is required for mode='ou'")
        return compute_gamma_sym_ou(s0_l, s_l, float(corr_length)), compute_gamma_anti_ou(
            s0_l, s_l, float(corr_length)
        )
    if m == "v1s_oua":
        if corr_length is None:
            raise ValueError("corr_length (mm) is required for mode='v1s_oua'")
        return compute_gamma_linear(s0_l, s_l), compute_gamma_anti_ou(s0_l, s_l, float(corr_length))
    raise ValueError(f"Unhandled mode: {mode}")


@dataclass
class StageSchedule:
    """Per-stage spacings, deflation gains, and axial stride collapse flags."""

    stage_z_strides_orig: List[int]
    s0_stages: List[float]
    s_stages: List[float]
    gamma_syms: List[float]
    gamma_antis: List[float]
    skip_z_downs: List[bool]

    @property
    def adapted_z_strides(self) -> List[int]:
        out = [self.stage_z_strides_orig[0]]
        for q_next, skip in zip(self.stage_z_strides_orig[1:], self.skip_z_downs):
            out.append(1 if skip else q_next)
        return out

    @property
    def n_active_z_downs(self) -> int:
        return sum(
            1
            for q_next, skip in zip(self.stage_z_strides_orig[1:], self.skip_z_downs)
            if q_next == 2 and not skip
        )

    @property
    def deep_spacing_ratio(self) -> float:
        return float(self.s_stages[-1] / max(1e-9, self.s0_stages[-1]))


def compute_anisotropic_schedule(
    s0: float,
    s: float,
    stage_z_strides_orig: Sequence[int],
    mode: str = "ou",
    corr_length: Optional[float] = None,
) -> StageSchedule:
    """Compute stage-wise spacings, gains, and stride collapse flags for mixed axial stride schedules ``q_l in {1, 2}``.

    An encoder transition ``l -> l+1`` collapses from stride 2 to stride 1 iff:
        ``q_{l+1} == 2`` AND ``s_l >= 2 * s_{0, l}``.
    Transitions with native ``q_{l+1} == 1`` (e.g., stage S5 in official nnU-Net v2 MSD Heart
    where ``q = [1, 2, 2, 2, 2, 1]``) are never modified.
    """
    m = normalize_mode(mode)
    q = [int(z) for z in stage_z_strides_orig]
    n_stages = len(q)
    n_trans = n_stages - 1
    if n_stages < 1 or q[0] != 1 or any(qi not in (1, 2) for qi in q):
        raise ValueError(f"Expected stage z-strides in {{1, 2}} with q[0]=1, got {q}")

    s0_stages: List[float] = [float(s0)]
    for l in range(1, n_stages):
        s0_stages.append(s0_stages[-1] * float(q[l]))

    if m in ("native", "naive_zero", "global_v1"):
        s_stages = [float(s)]
        for l in range(1, n_stages):
            s_stages.append(s_stages[-1] * float(q[l]))
        if m == "native":
            gs, ga = [1.0] * n_stages, [1.0] * n_stages
        elif m == "naive_zero":
            gs, ga = [0.0] * n_stages, [0.0] * n_stages
        else:
            g = compute_gamma_linear(s0, s)
            gs, ga = [g] * n_stages, [g] * n_stages
        return StageSchedule(q, s0_stages, s_stages, gs, ga, [False] * n_trans)

    if m == "2d":
        skip_flags = [q[l] == 2 for l in range(1, n_stages)]
        return StageSchedule(
            q, s0_stages, [float(s)] * n_stages, [0.0] * n_stages, [0.0] * n_stages, skip_flags
        )

    s_stages: List[float] = []
    g_syms: List[float] = []
    g_antis: List[float] = []
    skip_z_downs: List[bool] = []
    s_cur = float(s)

    for l in range(n_stages):
        s0_l = s0_stages[l]
        s_stages.append(s_cur)
        gs, ga = compute_pair_gammas(s0_l, s_cur, mode=m, corr_length=corr_length)
        g_syms.append(gs)
        g_antis.append(ga)
        if l < n_trans:
            if q[l + 1] == 2 and s_cur >= 2.0 * s0_l - 1e-9:
                skip_z_downs.append(True)
            else:
                skip_z_downs.append(False)
                s_cur *= float(q[l + 1])

    return StageSchedule(q, s0_stages, s_stages, g_syms, g_antis, skip_z_downs)


def build_decoupled_schedule(
    s0: float,
    s: float,
    stage_z_strides_orig: Sequence[int],
    skip_z_downs: Sequence[bool],
    gamma_mode: str = "ou",
    corr_length: Optional[float] = None,
) -> StageSchedule:
    """Build a factorial schedule decoupling axial stride collapse from kernel scaling."""
    q = [int(z) for z in stage_z_strides_orig]
    n_stages = len(q)
    if len(skip_z_downs) != n_stages - 1:
        raise ValueError(f"Expected {n_stages - 1} skip flags, got {len(skip_z_downs)}")
    skips = [bool(sk) for sk in skip_z_downs]

    s0_stages: List[float] = [float(s0)]
    for l in range(1, n_stages):
        s0_stages.append(s0_stages[-1] * float(q[l]))

    s_stages: List[float] = []
    g_syms: List[float] = []
    g_antis: List[float] = []
    s_cur = float(s)
    gmode = "stride_only" if gamma_mode == "none" else gamma_mode

    for l in range(n_stages):
        s0_l = s0_stages[l]
        s_stages.append(s_cur)
        gs, ga = compute_pair_gammas(s0_l, s_cur, mode=gmode, corr_length=corr_length)
        g_syms.append(gs)
        g_antis.append(ga)
        if l < n_stages - 1:
            if q[l + 1] == 1 and skips[l]:
                raise ValueError(f"Cannot collapse native q=1 transition at index {l}")
            if not skips[l]:
                s_cur *= float(q[l + 1])

    return StageSchedule(q, s0_stages, s_stages, g_syms, g_antis, skips)


def estimate_correlation_length(
    vol_dhw: np.ndarray,
    spacing_z: float,
    fg_mask_dhw: Optional[np.ndarray] = None,
    eps_low: float = 1e-3,
    eps_high: float = 1e-4,
) -> Tuple[float, float]:
    """Estimate lag-1 through-plane Pearson correlation ``rho_z`` and OU length ``L = -s / ln(rho_c)`` on CPU."""
    if vol_dhw.shape[0] < 2:
        return 1.0 - eps_high, float("inf")
    a = vol_dhw[:-1].astype(np.float64)
    b = vol_dhw[1:].astype(np.float64)
    if fg_mask_dhw is not None:
        m = fg_mask_dhw[:-1] & fg_mask_dhw[1:]
        if int(m.sum()) >= 64:
            a, b = a[m], b[m]
        else:
            a, b = a.ravel(), b.ravel()
    else:
        a, b = a.ravel(), b.ravel()
    a = a - a.mean()
    b = b - b.mean()
    denom = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    rho = (1.0 - eps_high) if denom <= 1e-12 else float((a * b).sum() / denom)
    rho_c = max(eps_low, min(1.0 - eps_high, rho))
    return rho, float(spacing_z / (-math.log(rho_c)))


@torch.no_grad()
def estimate_correlation_length_tensor(
    x: torch.Tensor,
    spacing_z: float,
    mask_mode: str = "all",
    fg_mask: Optional[torch.Tensor] = None,
    eps_low: float = 1e-3,
    eps_high: float = 1e-4,
) -> Tuple[float, float]:
    """GPU/CPU tensor estimator for lag-1 slice correlation ``rho_z`` and OU length ``L`` (mm).

    ``mask_mode``:
      - ``"all"``: all voxels (recommended for tightly cropped ROIs such as Hippocampus)
      - ``"nonzero"``: ``|x| > 1e-4`` (recommended for masked/skull-stripped scans such as BraTS)
      - ``"p20"``: voxels above the 20th percentile (recommended for unmasked body/cardiac scans)
    """
    vol = x[0, 0] if x.ndim == 5 else x
    if vol.shape[0] < 2:
        return 1.0 - eps_high, float("inf")

    if fg_mask is not None:
        m_vol = fg_mask[0, 0] if fg_mask.ndim == 5 else fg_mask
    elif mask_mode in ("nonzero", "brats_nonzero"):
        m_vol = vol.abs() > 1e-4
    elif mask_mode == "p20":
        flat = vol.reshape(-1)
        k = max(1, min(flat.numel(), int(round(0.20 * (flat.numel() - 1))) + 1))
        thresh = torch.kthvalue(flat, k).values
        m_vol = vol > thresh
    elif mask_mode == "all":
        m_vol = None
    else:
        raise ValueError(f"Unknown mask_mode '{mask_mode}'. Use 'all', 'nonzero', or 'p20'.")

    a = vol[:-1]
    b = vol[1:]
    if m_vol is not None:
        m = m_vol[:-1] & m_vol[1:]
        if int(m.sum().item()) >= 64:
            a_f = a[m].to(torch.float64)
            b_f = b[m].to(torch.float64)
        else:
            a_f = a.reshape(-1).to(torch.float64)
            b_f = b.reshape(-1).to(torch.float64)
    else:
        a_f = a.reshape(-1).to(torch.float64)
        b_f = b.reshape(-1).to(torch.float64)

    a_c = a_f - a_f.mean()
    b_c = b_f - b_f.mean()
    num = float(torch.dot(a_c, b_c).item())
    den_a = float(torch.dot(a_c, a_c).item())
    den_b = float(torch.dot(b_c, b_c).item())
    denom = math.sqrt(max(0.0, den_a * den_b))
    rho = (1.0 - eps_high) if denom <= 1e-12 else float(num / denom)
    rho_c = max(eps_low, min(1.0 - eps_high, rho))
    return rho, float(spacing_z / (-math.log(rho_c)))
