"""Tutorial 2: Adapting any frozen 3D U-Net (ResUNet3D or PlainConvUNet3D) in place without retraining."""

from __future__ import annotations

import torch

from deflate3d import Deflate3DProjector, PlainConvUNet3D, ResUNet3D, infer_ou_per_sample


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load any frozen 3D U-Net trained on thin slices (e.g. s0 = 1.0 mm)
    base_model = PlainConvUNet3D(
        in_channels=1,
        out_channels=2,
        channels=(16, 32, 64, 128, 160),
        norm_type="instance",
        upsample_mode="trilinear",
    ).eval()

    # 2. Wrap once with Deflate3DProjector (caches decomposed kernels; base_model is never modified)
    projector = Deflate3DProjector(base_model, device=device)

    # 3. Direct native-grid inference on an 8.0 mm thick-slice MRI (no volume upsampling!)
    x_thick = torch.randn(1, 1, 18, 64, 64, device=device)
    logits_ou = projector.infer_single(x_thick, s0=1.0, s=8.0, mode="ou", mask_mode="nonzero")
    logits_static = projector.infer_single(x_thick, s0=1.0, s=8.0, mode="static")
    logits_fixed_l = projector.infer_single(x_thick, s0=1.0, s=8.0, mode="ou", corr_length=20.5)
    print("Direct output shape:", tuple(logits_ou.shape), "| Static:", tuple(logits_static.shape), "| Fixed-L:", tuple(logits_fixed_l.shape))

    # 4. Batch-safe per-volume dynamic OU inference (B > 1)
    x_batch = torch.randn(2, 1, 18, 64, 64, device=device)
    logits_batch = infer_ou_per_sample(projector, x_batch, s0=1.0, s=8.0, mode="ou", mask_mode="nonzero")
    print("Batched per-sample OU shape:", tuple(logits_batch.shape))

    # 5. Composing Deflate3D-OU with AdaBN on a BatchNorm3d model
    bn_model = ResUNet3D(in_channels=1, out_channels=2, channels=(16, 32, 64, 128, 160), norm_type="batch").eval()
    bn_proj = Deflate3DProjector(bn_model, device=device)
    logits_adabn = bn_proj.infer_single(x_thick, s0=1.0, s=8.0, mode="ou", mask_mode="p20", use_adabn=True)
    print("BatchNorm + Deflate3D-OU + AdaBN shape:", tuple(logits_adabn.shape))


if __name__ == "__main__":
    main()
