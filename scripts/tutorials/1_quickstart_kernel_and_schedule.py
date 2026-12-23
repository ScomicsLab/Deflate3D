"""Tutorial 1: Even-odd 3D kernel deflation, DC invariance, and anisotropic OU stage schedules."""

from __future__ import annotations

import torch

from deflate3d import (
    compute_anisotropic_schedule,
    decompose_kernel_3d,
    deflate_kernel_3d,
)


def main() -> None:
    torch.manual_seed(0)
    weight = torch.randn(16, 8, 3, 3, 3, dtype=torch.float64)
    w_dc, w_sym, w_anti = decompose_kernel_3d(weight)

    # Example: official nnU-Net v2 MSD Heart (s0=1.37 mm -> s=8.0 mm, q=[1,2,2,2,2,1], L=71.8 mm)
    sched = compute_anisotropic_schedule(
        s0=1.37,
        s=8.0,
        stage_z_strides_orig=[1, 2, 2, 2, 2, 1],
        mode="ou",
        corr_length=71.8,
    )
    print("Original axial strides q :", sched.stage_z_strides_orig)
    print("Adapted axial strides    :", sched.adapted_z_strides)
    print("Stage gamma_sym (OU)     :", [round(g, 4) for g in sched.gamma_syms])
    print("Stage gamma_anti (OU)    :", [round(g, 4) for g in sched.gamma_antis])

    # Apply stage-S0 deflation and verify exact depth-constant (zeroth-moment) invariance
    w_tilde = deflate_kernel_3d(weight, gamma_sym=sched.gamma_syms[0], gamma_anti=sched.gamma_antis[0])
    dc_err = float((w_tilde.sum(dim=2, keepdim=True) - w_dc).abs().max().item())
    print(f"Max DC-sum error (float64): {dc_err:.2e}")


if __name__ == "__main__":
    main()
