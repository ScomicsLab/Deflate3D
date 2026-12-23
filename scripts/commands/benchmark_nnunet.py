#!/usr/bin/env python3
"""Fixed-geometry GPU latency, peak memory, and GFLOPs profiler for official nnU-Net v2 MSD Heart (8 mm)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deflate3d.hub import load_official_nnunet
from deflate3d.predict import compute_sliding_window_gflops, compute_thick_patch_depth, sliding_window_predict
from deflate3d.projector import NNUNetDeflate3DProjector
from deflate3d.schedules import estimate_correlation_length_tensor


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Deflate3D vs full trilinear resampling on official nnU-Net v2 Heart.")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--s-thick", type=float, default=8.0)
    parser.add_argument("--s-inter", type=float, default=4.0)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--cache-dir", default="~/.cache/deflate3d")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for GPU latency and peak memory profiling.")

    dev = torch.device("cuda")
    base_m, meta = load_official_nnunet("nnunet_heart", fold=args.fold, device=dev, cache_dir=args.cache_dir)
    proj = NNUNetDeflate3DProjector(base_m, device=dev)

    s0 = meta["s0_mm"]
    patch_orig = meta["patch_size_dhw"]
    d_hr, H, W = 115, 320, 232  # Median cropped Fold-0 geometry
    d_t = max(2, int(round(d_hr * s0 / args.s_thick)))
    d_inter = max(2, int(round(d_hr * s0 / args.s_inter)))
    s_inter_eff = float(d_hr * s0) / float(d_inter)

    x_t = torch.randn(1, 1, d_t, H, W, device=dev)
    fg = torch.ones_like(x_t, dtype=torch.bool)

    def _run_sw(m, x_in, ratio_eff):
        pd = compute_thick_patch_depth(patch_orig[0], int(x_in.shape[2]), m.active_z_downs, ratio_eff)
        lg, _ = sliding_window_predict(m, x_in, (pd, patch_orig[1], patch_orig[2]), amp_dtype=torch.bfloat16)
        if int(lg.shape[2]) != d_t:
            lg = F.interpolate(lg, size=(d_t, H, W), mode="trilinear", align_corners=False)
        return lg

    def _bench(name, fn, gf_model, vol_dhw, p_d):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        for _ in range(args.warmup):
            fn()
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        times = []
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize(dev)
            times.append((time.perf_counter() - t0) * 1000.0)
        alloc_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
        res_gb = torch.cuda.max_memory_reserved(dev) / (1024 ** 3)
        gflops, n_tiles = compute_sliding_window_gflops(gf_model, vol_dhw, (p_d, patch_orig[1], patch_orig[2]))
        return {
            "arm": name,
            "gflops": gflops,
            "tiles": n_tiles,
            "lat_ms": float(np.median(times)),
            "iqr_ms": float(np.percentile(times, 75) - np.percentile(times, 25)),
            "alloc_gb": alloc_gb,
            "res_gb": res_gb,
        }

    results = []
    # Full trilinear (clean: no redundant interpolation)
    results.append(
        _bench(
            "full_trilinear",
            lambda: _run_sw(base_m, F.interpolate(x_t, size=(d_hr, H, W), mode="trilinear", align_corners=False), 1.0),
            base_m,
            (d_hr, H, W),
            patch_orig[0],
        )
    )
    # Direct Deflate3D-OU
    m_dou, _ = proj.project_inplace(s0, args.s_thick, mode="ou", corr_length=70.0)
    pd_d = compute_thick_patch_depth(patch_orig[0], d_t, m_dou.active_z_downs, args.s_thick / s0)

    def _dou():
        _, cl = estimate_correlation_length_tensor(x_t, args.s_thick, fg_mask=fg)
        m, _ = proj.project_inplace(s0, args.s_thick, mode="ou", corr_length=cl)
        return _run_sw(m, x_t, args.s_thick / s0)

    results.append(_bench("direct_ou", _dou, m_dou, (d_t, H, W), pd_d))

    # Hybrid partial resampling + Deflate3D-OU
    m_hou, _ = proj.project_inplace(s0, s_inter_eff, mode="ou", corr_length=70.0)
    pd_h = compute_thick_patch_depth(patch_orig[0], d_inter, m_hou.active_z_downs, s_inter_eff / s0)

    def _hou():
        _, cl = estimate_correlation_length_tensor(x_t, args.s_thick, fg_mask=fg)
        xi = F.interpolate(x_t, size=(d_inter, H, W), mode="trilinear", align_corners=False)
        m, _ = proj.project_inplace(s0, s_inter_eff, mode="ou", corr_length=cl)
        return _run_sw(m, xi, s_inter_eff / s0)

    results.append(_bench(f"hybrid_{int(args.s_thick)}to{int(args.s_inter)}_ou", _hou, m_hou, (d_inter, H, W), pd_h))

    tri_lat = results[0]["lat_ms"]
    tri_res = results[0]["res_gb"]
    print(f"\n{'Arm':<20} {'GFLOPs':>9} {'Tiles':>6} {'Lat (ms)':>10} {'IQR':>7} {'Alloc/Res (GB)':>15} {'Speedup':>9} {'VRAM Saved':>11}")
    print("-" * 95)
    for r in results:
        spd = tri_lat / r["lat_ms"]
        saved = 100.0 * (1.0 - r["res_gb"] / tri_res)
        print(
            f"{r['arm']:<20} {r['gflops']:>9.1f} {r['tiles']:>6d} {r['lat_ms']:>10.2f} {r['iqr_ms']:>7.2f} "
            f"{r['alloc_gb']:>6.2f} / {r['res_gb']:<6.2f} {spd:>8.2f}x {saved:>10.1f}%"
        )


if __name__ == "__main__":
    main()
