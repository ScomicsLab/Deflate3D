"""Deflate3D: Adapting pretrained 3D segmentation networks to thick-slice MRI without retraining."""

from deflate3d.hub import OFFICIAL_NNUNET_MODELS, download_nnunet_checkpoint, load_official_nnunet
from deflate3d.kernels import (
    collapse_conv_transpose3d_weight,
    decompose_kernel_3d,
    deflate_kernel_3d,
    kernel_energy_diagnostics,
    zero_offcenter_kernel_3d,
)
from deflate3d.models import (
    OfficialNNUNetPlainConvUNet,
    PlainConvUNet3D,
    ResUNet3D,
    UpsampleBlock3D,
    ZRepConv3d,
    count_model_macs,
    match_spatial_3d,
)
from deflate3d.predict import (
    compute_sliding_window_gflops,
    compute_thick_patch_depth,
    nnunet_crop_and_zscore,
    nnunet_gaussian_importance_map,
    predict_nifti_nnunet,
    sliding_window_predict,
    uncrop_to_full,
)
from deflate3d.projector import (
    Deflate3DProjector,
    NNUNetDeflate3DProjector,
    adapt_nnunet_copy,
    adapt_unet_copy,
    forward_with_adabn,
    infer_ou_per_sample,
)
from deflate3d.schedules import (
    StageSchedule,
    build_decoupled_schedule,
    compute_anisotropic_schedule,
    compute_gamma_anti_ou,
    compute_gamma_anti_static,
    compute_gamma_linear,
    compute_gamma_sym_ou,
    compute_pair_gammas,
    estimate_correlation_length,
    estimate_correlation_length_tensor,
)
from deflate3d.simulation import dice_multiclass, simulate_thick_slice_acquisition

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "OFFICIAL_NNUNET_MODELS",
    "download_nnunet_checkpoint",
    "load_official_nnunet",
    "decompose_kernel_3d",
    "deflate_kernel_3d",
    "zero_offcenter_kernel_3d",
    "collapse_conv_transpose3d_weight",
    "kernel_energy_diagnostics",
    "StageSchedule",
    "compute_gamma_linear",
    "compute_gamma_sym_ou",
    "compute_gamma_anti_static",
    "compute_gamma_anti_ou",
    "compute_pair_gammas",
    "compute_anisotropic_schedule",
    "build_decoupled_schedule",
    "estimate_correlation_length",
    "estimate_correlation_length_tensor",
    "ZRepConv3d",
    "UpsampleBlock3D",
    "ResUNet3D",
    "PlainConvUNet3D",
    "OfficialNNUNetPlainConvUNet",
    "match_spatial_3d",
    "count_model_macs",
    "Deflate3DProjector",
    "NNUNetDeflate3DProjector",
    "adapt_unet_copy",
    "adapt_nnunet_copy",
    "infer_ou_per_sample",
    "forward_with_adabn",
    "nnunet_crop_and_zscore",
    "nnunet_gaussian_importance_map",
    "compute_thick_patch_depth",
    "sliding_window_predict",
    "uncrop_to_full",
    "compute_sliding_window_gflops",
    "predict_nifti_nnunet",
    "simulate_thick_slice_acquisition",
    "dice_multiclass",
]
