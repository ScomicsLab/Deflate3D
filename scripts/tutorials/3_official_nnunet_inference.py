"""Tutorial 3: Running unmodified official MIC-DKFZ nnU-Net v2 checkpoints on thick-slice MRI."""

from __future__ import annotations

import torch

from deflate3d import NNUNetDeflate3DProjector, load_official_nnunet, predict_nifti_nnunet


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Auto-download official MIC-DKFZ/nnUNet_msd-heart Fold 0 (safetensors + plans.json)
    model, meta = load_official_nnunet("nnunet_heart", fold=0, device=device)
    projector = NNUNetDeflate3DProjector(model, device=device)
    print(f"Loaded {meta['repo_id']} fold {meta['fold']} ({meta['n_tensors']} tensors, s0={meta['s0_mm']} mm)")

    # Replace paths with your own thick-slice cardiac MRI NIfTI scan:
    #
    # Direct native-grid inference (3.40x faster, -48.0% peak reserved VRAM vs full trilinear):
    #   info = predict_nifti_nnunet(
    #       input_path="thick_8mm_heart.nii.gz",
    #       output_path="pred_direct_ou.nii.gz",
    #       projector=projector,
    #       s0=meta["s0_mm"],
    #       patch_orig=meta["patch_size_dhw"],
    #       use_mask_for_norm=meta["use_mask_for_norm"],
    #       mode="ou",
    #   )
    #
    # Partial resampling (8 -> 4 mm) + Deflate3D-OU (0.912 Dice at 2.19x speedup):
    #   info_hybrid = predict_nifti_nnunet(
    #       input_path="thick_8mm_heart.nii.gz",
    #       output_path="pred_hybrid_8to4_ou.nii.gz",
    #       projector=projector,
    #       s0=meta["s0_mm"],
    #       patch_orig=meta["patch_size_dhw"],
    #       use_mask_for_norm=meta["use_mask_for_norm"],
    #       mode="ou",
    #       partial_spacing=4.0,
    #   )
    _ = predict_nifti_nnunet


if __name__ == "__main__":
    main()
