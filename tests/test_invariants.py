"""Pure-CPU mathematical and runtime invariant tests for Deflate3D."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn

from deflate3d import (
    Deflate3DProjector,
    NNUNetDeflate3DProjector,
    OfficialNNUNetPlainConvUNet,
    PlainConvUNet3D,
    ResUNet3D,
    adapt_nnunet_copy,
    adapt_unet_copy,
    build_decoupled_schedule,
    collapse_conv_transpose3d_weight,
    compute_anisotropic_schedule,
    compute_gamma_anti_ou,
    compute_gamma_linear,
    compute_gamma_sym_ou,
    compute_sliding_window_gflops,
    decompose_kernel_3d,
    deflate_kernel_3d,
    estimate_correlation_length,
    estimate_correlation_length_tensor,
    forward_with_adabn,
    infer_ou_per_sample,
    nnunet_crop_and_zscore,
    nnunet_gaussian_importance_map,
    predict_nifti_nnunet,
    simulate_thick_slice_acquisition,
    uncrop_to_full,
)


def test_proposition1_dc_conservation_and_whole_network_invariance() -> None:
    """Proposition 1(i): exact layer-wise DC sum and whole-network depth-constant invariance under Z-replicate padding."""
    torch.manual_seed(42)
    w = torch.randn(12, 6, 3, 3, 3, dtype=torch.float64)
    w_dc, _, _ = decompose_kernel_3d(w)
    for gs, ga in [(0.0, 0.0), (0.17, 0.43), (0.5, 0.71), (1.0, 1.0), (1.3, 0.2)]:
        wt = deflate_kernel_3d(w, gs, ga)
        err = float((wt.sum(dim=2, keepdim=True) - w_dc).abs().max().item())
        assert err < 1e-14, f"DC conservation violated: {err}"

    # Identity at (1, 1)
    assert float((deflate_kernel_3d(w, 1.0, 1.0) - w).abs().max().item()) == 0.0

    # Whole-network depth-constant invariance on ZRepConv3d + trilinear ResUNet3D
    net = ResUNet3D(1, 2, channels=(8, 16, 32), norm_type="instance", upsample_mode="trilinear").double().eval()
    adapted, _ = adapt_unet_copy(net, s0=1.0, s=5.0, mode="ou", corr_length=25.0)
    slice2d = torch.randn(1, 1, 1, 16, 16, dtype=torch.float64)
    x_const = slice2d.expand(1, 1, 12, 16, 16).clone()
    with torch.no_grad():
        y_ref = net(x_const)
        y_def = adapted(x_const)
    max_diff = float((y_ref - y_def).abs().max().item())
    assert max_diff < 1e-12, f"Whole-network depth-constant invariance violated: {max_diff}"


def test_proposition1ii_conv_transpose3d_two_phase_average() -> None:
    """Proposition 1(ii): layer-wise exact two-phase output average on asymmetric ConvTranspose3d weights."""
    torch.manual_seed(7)
    deconv = nn.ConvTranspose3d(4, 6, kernel_size=(2, 2, 2), stride=(2, 2, 2), bias=True).double().eval()
    w_flat = collapse_conv_transpose3d_weight(deconv.weight.detach())
    deconv_flat = nn.ConvTranspose3d(4, 6, kernel_size=(1, 2, 2), stride=(1, 2, 2), bias=True).double().eval()
    with torch.no_grad():
        deconv_flat.weight.copy_(w_flat)
        deconv_flat.bias.copy_(deconv.bias)
        x_const = torch.randn(1, 4, 1, 8, 8, dtype=torch.float64).expand(1, 4, 5, 8, 8).clone()
        y_full = deconv(x_const)
        y_two_phase_avg = 0.5 * (y_full[:, :, 0::2] + y_full[:, :, 1::2])
        y_flat = deconv_flat(x_const)
    err = float((y_two_phase_avg - y_flat).abs().max().item())
    assert err < 1e-14, f"ConvTranspose3d two-phase average violated: {err}"


def test_theorem1_ou_variance_matching_and_multigrid_v1_equivalence() -> None:
    """Theorem 1(ii) antisymmetric variance matching and Haber (2018) linear restriction equivalence."""
    s0, s, L = 1.37, 8.0, 71.8
    # Multigrid linear restriction (r = s/s0) recovers Deflate3D-V1
    r = s / s0
    g_v1 = compute_gamma_linear(s0, s)
    assert abs(g_v1 - 1.0 / r) < 1e-15

    # OU gains monotonically decrease with s for fixed (s0, L)
    gs_prev, ga_prev = 1.0, 1.0
    for s_val in (2.0, 3.0, 5.0, 8.0, 10.0):
        gs = compute_gamma_sym_ou(s0, s_val, L)
        ga = compute_gamma_anti_ou(s0, s_val, L)
        assert 0.0 < gs < gs_prev and 0.0 < ga < ga_prev
        assert ga > gs
        gs_prev, ga_prev = gs, ga

    # Check exact variance matching: ga^2 * (1 - exp(-2*s/L)) == (1 - exp(-2*s0/L))
    ga_ou = compute_gamma_anti_ou(s0, s, L)
    lhs = (ga_ou ** 2) * (1.0 - math.exp(-2.0 * s / L))
    rhs = 1.0 - math.exp(-2.0 * s0 / L)
    assert abs(lhs - rhs) < 1e-15


def test_anisotropic_stride_schedule_heart_and_extreme_rho() -> None:
    """Official Heart q=[1,2,2,2,2,1] maps to [1,1,1,2,2,1] at 8.0 mm; edge-case rho_z stays finite."""
    sched = compute_anisotropic_schedule(1.37, 8.0, [1, 2, 2, 2, 2, 1], mode="ou", corr_length=71.8)
    assert sched.adapted_z_strides == [1, 1, 1, 2, 2, 1]
    assert sched.skip_z_downs == [True, True, False, False, False]

    # Extreme correlation inputs: flat, alternating, single-slice D=1
    for arr in [
        np.ones((8, 16, 16), dtype=np.float32),
        np.stack([((-1.0) ** i) * np.ones((16, 16), dtype=np.float32) for i in range(8)]),
        np.ones((1, 16, 16), dtype=np.float32),
    ]:
        rho, cl = estimate_correlation_length(arr, spacing_z=8.0)
        assert math.isfinite(rho) and cl > 0.0
        gs = compute_gamma_sym_ou(1.37, 8.0, cl)
        ga = compute_gamma_anti_ou(1.37, 8.0, cl)
        assert math.isfinite(gs) and math.isfinite(ga)


def test_inplace_projector_parity_and_reproducibility() -> None:
    """In-place projector matches deepcopy adaptation and preserves A -> B -> A reproducibility with 0 base mutation."""
    torch.manual_seed(123)
    base = PlainConvUNet3D(1, 2, channels=(8, 16, 32, 64), norm_type="group", upsample_mode="conv_transpose").eval()
    snap = {k: v.detach().clone() for k, v in base.state_dict().items()}
    proj = Deflate3DProjector(base, device=torch.device("cpu"))
    x = torch.randn(1, 1, 11, 24, 24)  # Odd depth D=11

    for mode, cl in [("stride_only", None), ("v1", None), ("static", None), ("ou", 18.0), ("2d", None)]:
        m_ref, _ = adapt_unet_copy(base, 1.0, 5.0, mode=mode, corr_length=cl)
        m_fast, _ = proj.project_inplace(1.0, 5.0, mode=mode, corr_length=cl)
        with torch.no_grad():
            diff = float((m_ref(x) - m_fast(x)).abs().max().item())
        assert diff < 1e-5, f"Projector parity mismatch ({mode}): {diff}"

    # A -> B -> A exact reproducibility
    m_a1, _ = proj.project_inplace(1.0, 5.0, mode="ou", corr_length=12.0)
    with torch.no_grad():
        y_a1 = m_a1(x).clone()
    proj.project_inplace(1.0, 8.0, mode="ou", corr_length=80.0)
    m_a2, _ = proj.project_inplace(1.0, 5.0, mode="ou", corr_length=12.0)
    with torch.no_grad():
        y_a2 = m_a2(x).clone()
    assert float((y_a1 - y_a2).abs().max().item()) == 0.0

    # Base model completely untouched
    for k, v in base.state_dict().items():
        assert float((v - snap[k]).abs().max().item()) == 0.0


def test_nnunet_projector_parity_and_decoupled_schedule() -> None:
    """Official nnU-Net 6-stage anisotropic projector parity & decoupled schedule consistency."""
    torch.manual_seed(9)
    net = OfficialNNUNetPlainConvUNet(
        in_channels=1,
        num_classes=2,
        features_per_stage=[8, 16, 16, 32, 32, 32],
        strides=[[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2], [1, 2, 2]],
        n_conv_per_stage=[2, 2, 2, 2, 2, 2],
        n_conv_per_stage_decoder=[2, 2, 2, 2, 2],
    ).eval()
    proj = NNUNetDeflate3DProjector(net, device=torch.device("cpu"))
    x = torch.randn(1, 1, 13, 32, 32)  # Odd depth D=13
    for mode, cl in [("stride_only", None), ("v1", None), ("static", None), ("ou", 70.0)]:
        m_ref, sc_ref = adapt_nnunet_copy(net, 1.37, 8.0, mode=mode, corr_length=cl)
        m_fast, sc_fast = proj.project_inplace(1.37, 8.0, mode=mode, corr_length=cl)
        assert sc_ref.skip_z_downs == sc_fast.skip_z_downs
        with torch.no_grad():
            diff = float((m_ref(x) - m_fast(x)).abs().max().item())
        assert diff < 1e-5, f"nnU-Net projector mismatch ({mode}): {diff}"

    # Decoupled schedule check
    dec_sc = build_decoupled_schedule(1.37, 8.0, [1, 2, 2, 2, 2, 1], [True, True, False, False, False], "ou", 70.0)
    ref_sc = compute_anisotropic_schedule(1.37, 8.0, [1, 2, 2, 2, 2, 1], mode="ou", corr_length=70.0)
    assert dec_sc.gamma_syms == ref_sc.gamma_syms and dec_sc.gamma_antis == ref_sc.gamma_antis


def test_per_sample_batched_ou_and_adabn() -> None:
    """Batch size B=2 dynamic OU isolates each volume's L_hat; AdaBN preserves running stats."""
    torch.manual_seed(19)
    base = ResUNet3D(1, 1, channels=(8, 16, 32), norm_type="instance").eval()
    proj = Deflate3DProjector(base, device=torch.device("cpu"))
    gen = torch.Generator().manual_seed(101)
    x1 = torch.randn(1, 1, 12, 16, 16, generator=gen)
    x2 = torch.randn(1, 1, 1, 16, 16, generator=gen).expand(1, 1, 12, 16, 16).clone() + 0.01 * torch.randn(1, 1, 12, 16, 16, generator=gen)
    y1 = infer_ou_per_sample(proj, x1, 1.0, 5.0, mask_mode="all")
    y2 = infer_ou_per_sample(proj, x2, 1.0, 5.0, mask_mode="all")
    y12 = infer_ou_per_sample(proj, torch.cat([x1, x2], dim=0), 1.0, 5.0, mask_mode="all")
    assert float((y12[0:1] - y1).abs().max().item()) == 0.0
    assert float((y12[1:2] - y2).abs().max().item()) == 0.0

    bn = ResUNet3D(1, 1, channels=(8, 16, 32), norm_type="batch").eval()
    rm_before = bn.enc_stages[0].norm1.running_mean.clone()
    _ = forward_with_adabn(bn, x1)
    assert float((bn.enc_stages[0].norm1.running_mean - rm_before).abs().max().item()) == 0.0


def test_nnunet_preprocess_nifti_pipeline_and_simulation() -> None:
    """Verify crop_to_nonzero, Gaussian map, thick-slice simulator, GFLOPs, and end-to-end NIfTI prediction."""
    rng = np.random.default_rng(7)
    raw = np.zeros((16, 32, 32), dtype=np.float32)
    raw[2:14, 4:28, 4:28] = rng.normal(100.0, 15.0, size=(12, 24, 24)).astype(np.float32)
    raw[6:9, 14:18, 14:18] = 0.0  # internal cavity filled by binary_fill_holes
    prep = nnunet_crop_and_zscore(raw, use_mask_for_norm=True)
    assert prep["bbox"] == ((2, 14), (4, 28), (4, 28))
    assert bool(prep["nz_mask_crop"][4:7, 10:14, 10:14].all())
    restored = uncrop_to_full(np.ones(prep["image_norm"].shape, dtype=np.uint8), prep["bbox"], prep["orig_shape"])
    assert restored.shape == raw.shape

    g = nnunet_gaussian_importance_map((16, 32, 32), device=torch.device("cpu"))
    assert float(g.max().item()) == 1.0 and 0.0 < float(g.min().item()) < 1e-4

    # Thick-slice simulation
    mask = (raw > 90.0).astype(np.uint8)
    sim = simulate_thick_slice_acquisition(raw, mask, s0=1.0, s_target=4.0, regime="gaussian", num_classes=1)
    assert sim["d_thick"] == 4 and sim["vol_thick"].shape == (4, 32, 32)

    # End-to-end NIfTI prediction smoke test on lightweight synthetic nnU-Net
    net = OfficialNNUNetPlainConvUNet(
        in_channels=1,
        num_classes=2,
        features_per_stage=[4, 8, 8],
        strides=[[1, 1, 1], [2, 2, 2], [2, 2, 2]],
        n_conv_per_stage=[2, 2, 2],
        n_conv_per_stage_decoder=[2, 2],
    ).eval()
    proj = NNUNetDeflate3DProjector(net, device=torch.device("cpu"))
    gf, nt = compute_sliding_window_gflops(net, (12, 32, 32), (12, 32, 32))
    assert gf > 0.0 and nt == 1

    with tempfile.TemporaryDirectory() as td:
        in_nii = Path(td) / "thick.nii.gz"
        out_nii = Path(td) / "pred.nii.gz"
        post_nii = Path(td) / "post.nii.gz"
        aff = np.diag([1.25, 1.25, 8.0, 1.0])
        nib.save(nib.Nifti1Image(raw.transpose(2, 1, 0), aff), str(in_nii))
        rec = predict_nifti_nnunet(
            in_nii,
            out_nii,
            projector=proj,
            s0=1.37,
            patch_orig=(16, 32, 32),
            use_mask_for_norm=True,
            mode="ou",
            partial_spacing=4.0,
            amp_dtype=torch.float32,
            posteriors_path=post_nii,
        )
        assert out_nii.is_file() and post_nii.is_file()
        assert nib.load(str(out_nii)).shape == raw.transpose(2, 1, 0).shape
        assert rec["s_in_mm"] == 8.0 and rec["adapted_z_strides"] == [1, 1, 2]
        rho_t, cl_t = estimate_correlation_length_tensor(torch.from_numpy(raw)[None, None], 8.0)
        assert math.isfinite(rho_t) and cl_t > 0.0


if __name__ == "__main__":
    tests = [
        test_proposition1_dc_conservation_and_whole_network_invariance,
        test_proposition1ii_conv_transpose3d_two_phase_average,
        test_theorem1_ou_variance_matching_and_multigrid_v1_equivalence,
        test_anisotropic_stride_schedule_heart_and_extreme_rho,
        test_inplace_projector_parity_and_reproducibility,
        test_nnunet_projector_parity_and_decoupled_schedule,
        test_per_sample_batched_ou_and_adabn,
        test_nnunet_preprocess_nifti_pipeline_and_simulation,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"=== ALL {len(tests)} INVARIANT TESTS PASSED ===")

