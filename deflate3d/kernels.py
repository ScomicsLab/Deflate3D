"""Even-odd 3-tap depth kernel decomposition and closed-form DC-preserving kernel deflation."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


def decompose_kernel_3d(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose a 5D depth-3 Conv3d weight ``[C_out, C_in, 3, K_H, K_W]`` into ``(W_DC, W_sym, W_anti)``.

    Equations (1) in the Deflate3D manuscript:
        W_DC   = W_{-1} + W_0 + W_{+1}
        W_sym  = 0.5 * (W_{-1} + W_{+1})
        W_anti = 0.5 * (W_{+1} - W_{-1})
    """
    if weight.ndim != 5 or weight.shape[2] != 3:
        raise ValueError(f"Expected 5D Conv3d weight with kD=3, got shape {tuple(weight.shape)}")
    w_m1 = weight[:, :, 0:1]
    w_0 = weight[:, :, 1:2]
    w_p1 = weight[:, :, 2:3]
    w_dc = w_m1 + w_0 + w_p1
    w_sym = 0.5 * (w_m1 + w_p1)
    w_anti = 0.5 * (w_p1 - w_m1)
    return w_dc, w_sym, w_anti


def deflate_kernel_3d(
    weight: torch.Tensor,
    gamma_sym: float,
    gamma_anti: Optional[float] = None,
) -> torch.Tensor:
    """Apply closed-form DC-preserving 3D kernel deflation along the depth axis (dim=2).

    Equations (2) in the Deflate3D manuscript:
        W_tilde_{-1} = gamma_sym * W_sym - gamma_anti * W_anti
        W_tilde_0    = W_0 + (1 - gamma_sym) * (W_{-1} + W_{+1})
        W_tilde_{+1} = gamma_sym * W_sym + gamma_anti * W_anti

    Guarantees exact layer-wise zeroth-moment (depth-constant) conservation
    ``W_tilde_{-1} + W_tilde_0 + W_tilde_{+1} == W_DC`` for all ``(gamma_sym, gamma_anti)``.
    """
    if weight.ndim != 5:
        raise ValueError(f"Expected 5D Conv3d weight, got shape {tuple(weight.shape)}")
    if gamma_anti is None:
        gamma_anti = gamma_sym
    gs = float(gamma_sym)
    ga = float(gamma_anti)
    if weight.shape[2] == 1 or (gs == 1.0 and ga == 1.0):
        return weight.clone()
    if weight.shape[2] != 3:
        raise ValueError(f"Expected depth kernel size 1 or 3, got {weight.shape[2]}")

    w_m1 = weight[:, :, 0:1]
    w_0 = weight[:, :, 1:2]
    w_p1 = weight[:, :, 2:3]
    w_sym = 0.5 * (w_m1 + w_p1)
    w_anti = 0.5 * (w_p1 - w_m1)

    out_m1 = gs * w_sym - ga * w_anti
    out_0 = w_0 + (1.0 - gs) * (w_m1 + w_p1)
    out_p1 = gs * w_sym + ga * w_anti
    return torch.cat([out_m1, out_0, out_p1], dim=2)


def zero_offcenter_kernel_3d(weight: torch.Tensor) -> torch.Tensor:
    """Baseline that zeroes off-center depth taps without DC conservation."""
    if weight.ndim != 5 or weight.shape[2] != 3:
        return weight.clone()
    out = torch.zeros_like(weight)
    out[:, :, 1:2] = weight[:, :, 1:2]
    return out


def collapse_conv_transpose3d_weight(weight: torch.Tensor) -> torch.Tensor:
    """Two-phase averaging for collapsing a stride-2, depth-2 ``ConvTranspose3d`` kernel.

    Given ``weight`` of shape ``[C_in, C_out, 2, K_H, K_W]`` with phases ``(W_{up,0}, W_{up,1})``,
    returns ``0.5 * (W_{up,0} + W_{up,1})`` of shape ``[C_in, C_out, 1, K_H, K_W]``, preserving
    the exact layer-wise two-phase output average on depth-constant inputs (Proposition 1ii).
    """
    if weight.ndim != 5 or weight.shape[2] != 2:
        raise ValueError(f"Expected 5D ConvTranspose3d weight with kD=2, got {tuple(weight.shape)}")
    return 0.5 * (weight[:, :, 0:1] + weight[:, :, 1:2])


def kernel_energy_diagnostics(model: nn.Module) -> Dict[str, float]:
    """Compute Frobenius energy shares of depth-3 Conv3d weights in DC, symmetric, and antisymmetric modes."""
    e_dc, e_sym, e_anti, e_tot = 0.0, 0.0, 0.0, 0.0
    for mod in model.modules():
        if isinstance(mod, nn.Conv3d) and mod.weight.shape[2] == 3:
            w = mod.weight.detach().float()
            w_dc, w_sym, w_anti = decompose_kernel_3d(w)
            e_dc += float((w_dc.pow(2) / 3.0).sum().item())
            e_sym += float((2.0 * w_sym.pow(2)).sum().item())
            e_anti += float((2.0 * w_anti.pow(2)).sum().item())
            e_tot += float(w.pow(2).sum().item())
    if e_tot <= 1e-12:
        return {
            "frac_dc_basis": 0.0,
            "frac_sym_of_total": 0.0,
            "frac_anti_of_total": 0.0,
            "frac_anti_of_offcenter": 0.0,
        }
    off_tot = max(1e-12, e_sym + e_anti)
    return {
        "frac_dc_basis": round(e_dc / e_tot, 4),
        "frac_sym_of_total": round(e_sym / e_tot, 4),
        "frac_anti_of_total": round(e_anti / e_tot, 4),
        "frac_anti_of_offcenter": round(e_anti / off_tot, 4),
    }
