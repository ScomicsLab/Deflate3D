"""Pure-PyTorch 3D U-Net architectures and official MIC-DKFZ nnU-Net v2 PlainConvUNet."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def match_spatial_3d(x: torch.Tensor, target_dhw: Tuple[int, int, int]) -> torch.Tensor:
    """Align decoder feature map to encoder skip shape via replicate pad or trailing crop."""
    td, th, tw = target_dhw
    d, h, w = x.shape[2], x.shape[3], x.shape[4]
    if d == td and h == th and w == tw:
        return x
    if d < td or h < th or w < tw:
        x = F.pad(x, (0, max(0, tw - w), 0, max(0, th - h), 0, max(0, td - d)), mode="replicate")
    return x[:, :, :td, :th, :tw]


def _make_norm3d(norm_type: str, num_features: int, num_groups: int = 8) -> nn.Module:
    if norm_type == "batch":
        return nn.BatchNorm3d(num_features)
    if norm_type == "instance":
        return nn.InstanceNorm3d(num_features, affine=True)
    if norm_type == "group":
        g = min(int(num_groups), int(num_features))
        while num_features % g != 0 and g > 1:
            g -= 1
        return nn.GroupNorm(num_groups=g, num_channels=num_features, affine=True)
    raise ValueError(f"Unknown norm_type '{norm_type}'. Choose 'instance', 'group', or 'batch'.")


class ZRepConv3d(nn.Module):
    """3D convolution with depth-replicate padding and in-plane zero padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int, int] = (3, 3, 3),
        stride: Tuple[int, int, int] = (1, 1, 1),
        bias: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.pad_z = kernel_size[0] // 2
        self.pad_y = kernel_size[1] // 2
        self.pad_x = kernel_size[2] // 2
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=(0, self.pad_y, self.pad_x),
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_z > 0:
            x = F.pad(x, (0, 0, 0, 0, self.pad_z, self.pad_z), mode="replicate")
        return self.conv(x)


class UpsampleBlock3D(nn.Module):
    """Decoder upsampler supporting trilinear interpolation and ConvTranspose3d."""

    def __init__(self, in_ch: int, out_ch: int, upsample_mode: str = "trilinear"):
        super().__init__()
        self.upsample_mode = upsample_mode
        self.scale_z = 2
        if upsample_mode == "trilinear":
            self.proj = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=True)
            self.deconv = None
        elif upsample_mode == "conv_transpose":
            self.proj = None
            self.deconv = nn.ConvTranspose3d(
                in_ch, out_ch, kernel_size=(2, 2, 2), stride=(2, 2, 2), bias=True
            )
        else:
            raise ValueError(f"Unknown upsample_mode '{upsample_mode}'.")

    def forward(self, x: torch.Tensor, target_dhw: Tuple[int, int, int]) -> torch.Tensor:
        if self.upsample_mode == "trilinear":
            x = F.interpolate(
                x,
                scale_factor=(float(self.scale_z), 2.0, 2.0),
                mode="trilinear",
                align_corners=False,
            )
            x = match_spatial_3d(x, target_dhw)
            return self.proj(x)
        x = self.deconv(x)
        return match_spatial_3d(x, target_dhw)


class ResBlock3D(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: Tuple[int, int, int] = (1, 1, 1),
        norm_type: str = "instance",
        num_groups: int = 8,
    ):
        super().__init__()
        self.stride = stride
        self.conv1 = ZRepConv3d(in_ch, out_ch, kernel_size=(3, 3, 3), stride=stride, bias=False)
        self.norm1 = _make_norm3d(norm_type, out_ch, num_groups=num_groups)
        self.act1 = nn.LeakyReLU(0.01, inplace=True)
        self.conv2 = ZRepConv3d(out_ch, out_ch, kernel_size=(3, 3, 3), stride=(1, 1, 1), bias=False)
        self.norm2 = _make_norm3d(norm_type, out_ch, num_groups=num_groups)
        self.act2 = nn.LeakyReLU(0.01, inplace=True)
        if in_ch != out_ch or stride != (1, 1, 1):
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                _make_norm3d(norm_type, out_ch, num_groups=num_groups),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act2(out + self.shortcut(x))


class ResUNet3D(nn.Module):
    """Five-stage 3D Residual U-Net supporting InstanceNorm, GroupNorm(8), and BatchNorm."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        channels: Tuple[int, ...] = (32, 64, 128, 256, 320),
        norm_type: str = "instance",
        num_groups: int = 8,
        upsample_mode: str = "trilinear",
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.channels = tuple(channels)
        self.n_stages = len(self.channels)
        self.norm_type = norm_type
        self.num_groups = int(num_groups)
        self.upsample_mode = upsample_mode
        self.active_z_downs = self.n_stages - 1

        self.enc_stages = nn.ModuleList()
        for l, c_out in enumerate(self.channels):
            c_in = in_channels if l == 0 else self.channels[l - 1]
            stride = (1, 1, 1) if l == 0 else (2, 2, 2)
            self.enc_stages.append(
                ResBlock3D(c_in, c_out, stride=stride, norm_type=norm_type, num_groups=num_groups)
            )

        self.upsamplers = nn.ModuleList()
        self.dec_stages = nn.ModuleList()
        for l in range(self.n_stages - 2, -1, -1):
            c_low, c_high = self.channels[l + 1], self.channels[l]
            self.upsamplers.append(UpsampleBlock3D(c_low, c_high, upsample_mode=upsample_mode))
            self.dec_stages.append(
                ResBlock3D(c_high * 2, c_high, stride=(1, 1, 1), norm_type=norm_type, num_groups=num_groups)
            )

        self.head = nn.Conv3d(self.channels[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: List[torch.Tensor] = []
        h = x
        for l, enc in enumerate(self.enc_stages):
            h = enc(h)
            if l < self.n_stages - 1:
                skips.append(h)
        for idx, (up, dec) in enumerate(zip(self.upsamplers, self.dec_stages)):
            skip = skips[self.n_stages - 2 - idx]
            h = up(h, (int(skip.shape[2]), int(skip.shape[3]), int(skip.shape[4])))
            h = dec(torch.cat([h, skip], dim=1))
        return self.head(h)


class PlainConvBlock3D(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: Tuple[int, int, int] = (1, 1, 1),
        norm_type: str = "instance",
        num_groups: int = 8,
    ):
        super().__init__()
        self.stride = stride
        self.conv1 = ZRepConv3d(in_ch, out_ch, kernel_size=(3, 3, 3), stride=stride, bias=False)
        self.norm1 = _make_norm3d(norm_type, out_ch, num_groups=num_groups)
        self.act1 = nn.LeakyReLU(0.01, inplace=True)
        self.conv2 = ZRepConv3d(out_ch, out_ch, kernel_size=(3, 3, 3), stride=(1, 1, 1), bias=False)
        self.norm2 = _make_norm3d(norm_type, out_ch, num_groups=num_groups)
        self.act2 = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.norm1(self.conv1(x)))
        return self.act2(self.norm2(self.conv2(out)))


class PlainConvUNet3D(nn.Module):
    """Non-residual strided 3D U-Net supporting InstanceNorm, GroupNorm(8), and BatchNorm."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        channels: Tuple[int, ...] = (32, 64, 128, 256, 320),
        norm_type: str = "instance",
        num_groups: int = 8,
        upsample_mode: str = "trilinear",
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.channels = tuple(channels)
        self.n_stages = len(self.channels)
        self.norm_type = norm_type
        self.num_groups = int(num_groups)
        self.upsample_mode = upsample_mode
        self.active_z_downs = self.n_stages - 1

        self.enc_stages = nn.ModuleList()
        for l, c_out in enumerate(self.channels):
            c_in = in_channels if l == 0 else self.channels[l - 1]
            stride = (1, 1, 1) if l == 0 else (2, 2, 2)
            self.enc_stages.append(
                PlainConvBlock3D(c_in, c_out, stride=stride, norm_type=norm_type, num_groups=num_groups)
            )

        self.upsamplers = nn.ModuleList()
        self.dec_stages = nn.ModuleList()
        for l in range(self.n_stages - 2, -1, -1):
            c_low, c_high = self.channels[l + 1], self.channels[l]
            self.upsamplers.append(UpsampleBlock3D(c_low, c_high, upsample_mode=upsample_mode))
            self.dec_stages.append(
                PlainConvBlock3D(c_high * 2, c_high, stride=(1, 1, 1), norm_type=norm_type, num_groups=num_groups)
            )

        self.head = nn.Conv3d(self.channels[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: List[torch.Tensor] = []
        h = x
        for l, enc in enumerate(self.enc_stages):
            h = enc(h)
            if l < self.n_stages - 1:
                skips.append(h)
        for idx, (up, dec) in enumerate(zip(self.upsamplers, self.dec_stages)):
            skip = skips[self.n_stages - 2 - idx]
            h = up(h, (int(skip.shape[2]), int(skip.shape[3]), int(skip.shape[4])))
            h = dec(torch.cat([h, skip], dim=1))
        return self.head(h)


# ---------------------------------------------------------------------------
# Pure-PyTorch Official MIC-DKFZ nnU-Net v2 PlainConvUNet (Zero nnunetv2 dep)
# ---------------------------------------------------------------------------

class NNUNetConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: Tuple[int, int, int] = (1, 1, 1)):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=(3, 3, 3), stride=stride, padding=(1, 1, 1), bias=True)
        self.norm = nn.InstanceNorm3d(out_ch, eps=1e-5, affine=True)
        self.nonlin = nn.LeakyReLU(negative_slope=0.01, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.nonlin(self.norm(self.conv(x)))


class NNUNetStackedConvs(nn.Module):
    def __init__(self, n_convs: int, in_ch: int, out_ch: int, first_stride: Tuple[int, int, int] = (1, 1, 1)):
        super().__init__()
        convs = [NNUNetConvBlock(in_ch, out_ch, stride=first_stride)]
        for _ in range(1, n_convs):
            convs.append(NNUNetConvBlock(out_ch, out_ch, stride=(1, 1, 1)))
        self.convs = nn.Sequential(*convs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convs(x)


class OfficialNNUNetEncoder(nn.Module):
    def __init__(
        self,
        in_ch: int,
        features: Sequence[int],
        strides: Sequence[Sequence[int]],
        n_convs: Sequence[int],
    ):
        super().__init__()
        stages = []
        cur = in_ch
        for f, st_t, nc in zip(features, strides, n_convs):
            stages.append(
                nn.Sequential(NNUNetStackedConvs(int(nc), cur, int(f), first_stride=tuple(int(s) for s in st_t)))
            )
            cur = int(f)
        self.stages = nn.Sequential(*stages)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        skips: List[torch.Tensor] = []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)
        return skips


class OfficialNNUNetDecoder(nn.Module):
    def __init__(
        self,
        features: Sequence[int],
        strides: Sequence[Sequence[int]],
        n_convs_dec: Sequence[int],
        num_classes: int,
    ):
        super().__init__()
        n_stages = len(features)
        transpconvs, stages, seg_layers = [], [], []
        for i in range(1, n_stages):
            in_low = int(features[-i])
            in_skip = int(features[-(i + 1)])
            st_up = tuple(int(s) for s in strides[-i])
            transpconvs.append(nn.ConvTranspose3d(in_low, in_skip, kernel_size=st_up, stride=st_up, bias=True))
            stages.append(NNUNetStackedConvs(int(n_convs_dec[i - 1]), 2 * in_skip, in_skip, first_stride=(1, 1, 1)))
            seg_layers.append(nn.Conv3d(in_skip, int(num_classes), kernel_size=1, bias=True))
        self.transpconvs = nn.ModuleList(transpconvs)
        self.stages = nn.ModuleList(stages)
        self.seg_layers = nn.ModuleList(seg_layers)

    def forward(self, skips: List[torch.Tensor]) -> torch.Tensor:
        lres = skips[-1]
        for i in range(len(self.stages)):
            x = self.transpconvs[i](lres)
            skip = skips[-(i + 2)]
            td, th, tw = int(skip.shape[2]), int(skip.shape[3]), int(skip.shape[4])
            if x.shape[2:] != (td, th, tw):
                x = match_spatial_3d(x, (td, th, tw))
            lres = self.stages[i](torch.cat((x, skip), dim=1))
        return self.seg_layers[-1](lres)


class OfficialNNUNetPlainConvUNet(nn.Module):
    """Exact state-dict-compatible pure-PyTorch implementation of official MIC-DKFZ nnU-Net v2 PlainConvUNet."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        features_per_stage: Sequence[int],
        strides: Sequence[Sequence[int]],
        n_conv_per_stage: Sequence[int],
        n_conv_per_stage_decoder: Sequence[int],
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.features_per_stage = tuple(int(f) for f in features_per_stage)
        self.strides_orig = tuple(tuple(int(s) for s in st_t) for st_t in strides)
        self.n_stages = len(self.features_per_stage)
        self.encoder = OfficialNNUNetEncoder(in_channels, self.features_per_stage, self.strides_orig, n_conv_per_stage)
        self.decoder = OfficialNNUNetDecoder(
            self.features_per_stage, self.strides_orig, n_conv_per_stage_decoder, num_classes
        )
        self.active_z_downs = sum(1 for st_t in self.strides_orig[1:] if st_t[0] == 2)

    def load_safetensors_strict(self, path: str | Path) -> int:
        import safetensors.torch as st

        raw_sd = st.load_file(str(path), device="cpu")
        clean_sd = {k: v for k, v in raw_sd.items() if k != "__nnunet_checkpoint_state__"}
        missing, unexpected = self.load_state_dict(clean_sd, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"Checkpoint state_dict mismatch: missing={missing}, unexpected={unexpected}")
        return len(clean_sd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def count_model_macs(model: nn.Module, input_shape: Tuple[int, ...], device: str | torch.device = "cpu") -> int:
    """Count exact multiply-accumulate operations (MACs) for one forward pass."""
    total_macs = [0]
    hooks = []

    def conv_hook(module: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        if isinstance(module, (nn.Conv3d, nn.Conv2d)):
            total_macs[0] += int(out.numel()) * (module.in_channels // module.groups) * int(math.prod(module.kernel_size))
        elif isinstance(module, nn.ConvTranspose3d):
            inp_t = inp[0]
            in_spatial = int(math.prod(inp_t.shape[2:]))
            total_macs[0] += (
                int(inp_t.shape[0])
                * in_spatial
                * module.in_channels
                * (module.out_channels // module.groups)
                * int(math.prod(module.kernel_size))
            )

    for m in model.modules():
        if isinstance(m, (nn.Conv3d, nn.Conv2d, nn.ConvTranspose3d)):
            hooks.append(m.register_forward_hook(conv_hook))

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(torch.zeros(input_shape, device=device))
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)

    return total_macs[0]
