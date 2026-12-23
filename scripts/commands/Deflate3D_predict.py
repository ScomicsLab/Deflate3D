#!/usr/bin/env python3
"""Command-line interface for training-free Deflate3D inference on thick-slice MRI NIfTI scans.

Examples
--------
Segment a single thick-slice cardiac MRI directly on its native grid using official nnU-Net v2:
    python scripts/commands/Deflate3D_predict.py \
        --i /path/to/thick_heart.nii.gz \
        --o /path/to/pred_heart.nii.gz \
        --model nnunet_heart --mode ou

Use partial resampling (8 -> 4 mm) + Deflate3D-OU for higher accuracy under severe anisotropy:
    python scripts/commands/Deflate3D_predict.py \
        --i /path/to/thick_heart.nii.gz \
        --o /path/to/pred_heart_hybrid.nii.gz \
        --model nnunet_heart --mode ou --partial-spacing 4.0

Segment a whole folder of NIfTI scans using a fixed cohort correlation length (e.g., 70 mm):
    python scripts/commands/Deflate3D_predict.py \
        --i /path/to/input_dir \
        --o /path/to/output_dir \
        --model nnunet_heart --mode ou --fixed-L 70.0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import torch

# Allow running directly from repository root without editable install
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deflate3d.hub import OFFICIAL_NNUNET_MODELS, load_official_nnunet
from deflate3d.predict import predict_nifti_nnunet
from deflate3d.projector import NNUNetDeflate3DProjector


def _resolve_io_pairs(
    in_arg: str,
    out_arg: str,
    post_arg: Optional[str] = None,
) -> List[Tuple[Path, Path, Optional[Path]]]:
    in_p = Path(in_arg)
    out_p = Path(out_arg)
    post_p = Path(post_arg) if post_arg else None

    if in_p.is_dir():
        scans = sorted([p for p in in_p.iterdir() if p.name.endswith((".nii", ".nii.gz"))])
        if not scans:
            raise FileNotFoundError(f"No .nii / .nii.gz files found in {in_p}")
        out_p.mkdir(parents=True, exist_ok=True)
        if post_p is not None:
            post_p.mkdir(parents=True, exist_ok=True)
        pairs = []
        for s in scans:
            stem = s.name[:-7] if s.name.endswith(".nii.gz") else s.stem
            pairs.append(
                (s, out_p / f"{stem}_deflate3d.nii.gz", None if post_p is None else post_p / f"{stem}_post.nii.gz")
            )
        return pairs

    if in_p.suffix == ".txt":
        in_lines = [Path(l.strip()) for l in in_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        out_lines = [Path(l.strip()) for l in out_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(in_lines) != len(out_lines):
            raise ValueError("Input and output path lists must contain the same number of lines.")
        post_lines = (
            [Path(l.strip()) for l in post_p.read_text(encoding="utf-8").splitlines() if l.strip()]
            if post_p is not None
            else [None] * len(in_lines)
        )
        return list(zip(in_lines, out_lines, post_lines))

    return [(in_p, out_p, post_p)]


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Deflate3D: Training-free adaptation of frozen 3D segmentation CNNs to thick-slice MRI."
    )
    p.add_argument("--i", required=True, help="Input NIfTI file, folder of NIfTI files, or .txt path list.")
    p.add_argument("--o", required=True, help="Output segmentation NIfTI file, folder, or .txt path list.")
    p.add_argument(
        "--model",
        default="nnunet_heart",
        choices=sorted(OFFICIAL_NNUNET_MODELS.keys()),
        help="Pretrained official MIC-DKFZ nnU-Net v2 checkpoint to load from HuggingFace.",
    )
    p.add_argument("--fold", type=int, default=0, choices=[0, 1, 2, 3, 4], help="Checkpoint fold (default: 0).")
    p.add_argument(
        "--mode",
        default="ou",
        choices=["ou", "static", "v1", "stride_only", "native", "2d"],
        help="Deflate3D adaptation rule (default: ou).",
    )
    p.add_argument(
        "--spacing-z",
        type=float,
        default=None,
        help="Override through-plane slice spacing s (mm). Defaults to NIfTI header zoom[2].",
    )
    p.add_argument(
        "--partial-spacing",
        type=float,
        default=None,
        help="Optional intermediate spacing s_inter (mm) for partial resampling + Deflate3D (e.g., 4.0 for 8->4 mm).",
    )
    p.add_argument(
        "--fixed-L",
        type=float,
        default=None,
        help="Optional fixed cohort correlation length L (mm) to skip per-scan correlation estimation.",
    )
    p.add_argument("--post", default=None, help="Optional path to save softmax posterior probability maps.")
    p.add_argument("--step-size", type=float, default=0.5, help="Sliding-window tile step size (default: 0.5).")
    p.add_argument("--mirror", action="store_true", help="Enable 8-mirror test-time augmentation.")
    p.add_argument("--cpu", action="store_true", help="Force CPU execution even if CUDA is available.")
    p.add_argument("--fp32", action="store_true", help="Run in FP32 instead of BF16 mixed precision on CUDA.")
    p.add_argument("--cache-dir", default="~/.cache/deflate3d", help="Local cache directory for checkpoints.")
    p.add_argument("--summary-json", default=None, help="Optional JSON path to save per-scan adaptation metadata.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda")
    amp_dtype = torch.float32 if (device.type == "cpu" or args.fp32) else torch.bfloat16

    print(f"[Deflate3D] Loading {args.model} (fold {args.fold}) on {device}...", flush=True)
    model, meta = load_official_nnunet(args.model, fold=args.fold, device=device, cache_dir=args.cache_dir)
    projector = NNUNetDeflate3DProjector(model, device=device)

    pairs = _resolve_io_pairs(args.i, args.o, args.post)
    records = []
    for idx, (inp, outp, postp) in enumerate(pairs, start=1):
        rec = predict_nifti_nnunet(
            input_path=inp,
            output_path=outp,
            projector=projector,
            s0=meta["s0_mm"],
            patch_orig=meta["patch_size_dhw"],
            use_mask_for_norm=meta["use_mask_for_norm"],
            mode=args.mode,
            spacing_z=args.spacing_z,
            fixed_corr_length=args.fixed_L,
            partial_spacing=args.partial_spacing,
            tile_step_size=args.step_size,
            use_mirroring=args.mirror,
            amp_dtype=amp_dtype,
            posteriors_path=postp,
        )
        records.append(rec)
        print(
            f"[{idx}/{len(pairs)}] {inp.name} -> {outp.name} | "
            f"s={rec['s_in_mm']:.2f}mm (eff {rec['s_eff_mm']:.2f}mm), "
            f"strides={rec['adapted_z_strides']}, L={rec['corr_length_mm']}mm, tiles={rec['n_tiles']}",
            flush=True,
        )

    if args.summary_json:
        sp = Path(args.summary_json)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
