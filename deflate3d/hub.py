"""Download and load unmodified official MIC-DKFZ nnU-Net v2 checkpoints from HuggingFace Hub."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Dict, Tuple

import torch

from deflate3d.models import OfficialNNUNetPlainConvUNet

OFFICIAL_NNUNET_MODELS: Dict[str, Dict] = {
    "nnunet_heart": {
        "repo_id": "MIC-DKFZ/nnUNet_msd-heart",
        "dataset_dir": "Dataset002_Heart",
        "base_url": "https://huggingface.co/MIC-DKFZ/nnUNet_msd-heart/resolve/main/Dataset002_Heart",
        "plans_rel": "nnUNetTrainer__nnUNetPlans__3d_fullres/plans.json",
        "fold_rel_template": "nnUNetTrainer__nnUNetPlans__3d_fullres/fold_{fold}/checkpoint_final.safetensors",
        "num_classes": 2,
        "s0_mm": 1.37,
        "use_mask_for_norm": True,
        "description": "Official MIC-DKFZ nnU-Net v2 3D full-resolution Left Atrium model (MSD Task02 Heart, 6 stages, q=[1,2,2,2,2,1]).",
    },
    "nnunet_hippocampus": {
        "repo_id": "MIC-DKFZ/nnUNet_msd-hippocampus",
        "dataset_dir": "Dataset004_Hippocampus",
        "base_url": "https://huggingface.co/MIC-DKFZ/nnUNet_msd-hippocampus/resolve/main/Dataset004_Hippocampus",
        "plans_rel": "nnUNetTrainer__nnUNetPlans__3d_fullres/plans.json",
        "fold_rel_template": "nnUNetTrainer__nnUNetPlans__3d_fullres/fold_{fold}/checkpoint_final.safetensors",
        "num_classes": 3,
        "s0_mm": 1.0,
        "use_mask_for_norm": False,
        "description": "Official MIC-DKFZ nnU-Net v2 3D full-resolution Hippocampus model (MSD Task04 Hippocampus, 4 stages, q=[1,2,2,2]).",
    },
}


def _download_atomic(url: str, dst: Path, min_bytes: int = 200) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size >= min_bytes:
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Deflate3D/1.0"})
    with urllib.request.urlopen(req, timeout=240) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    if tmp.stat().st_size < min_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file unexpectedly small: {url}")
    tmp.replace(dst)
    return dst


def download_nnunet_checkpoint(
    model_name: str = "nnunet_heart",
    fold: int = 0,
    cache_dir: str | Path = "~/.cache/deflate3d",
) -> Tuple[Path, Path, Dict]:
    """Download ``plans.json`` and fold ``safetensors`` for an official MIC-DKFZ nnU-Net v2 model."""
    if model_name not in OFFICIAL_NNUNET_MODELS:
        raise ValueError(f"Unknown model '{model_name}'. Available: {sorted(OFFICIAL_NNUNET_MODELS.keys())}")
    if fold not in (0, 1, 2, 3, 4):
        raise ValueError(f"fold must be in 0..4, got {fold}")
    spec = OFFICIAL_NNUNET_MODELS[model_name]
    root = Path(cache_dir).expanduser() / model_name
    plans_path = _download_atomic(f"{spec['base_url']}/{spec['plans_rel']}", root / "plans.json")
    ckpt_path = _download_atomic(
        f"{spec['base_url']}/{spec['fold_rel_template'].format(fold=fold)}",
        root / f"fold_{fold}.safetensors",
        min_bytes=1024 * 1024,
    )
    return plans_path, ckpt_path, spec


def load_official_nnunet(
    model_name: str = "nnunet_heart",
    fold: int = 0,
    device: str | torch.device = "cpu",
    cache_dir: str | Path = "~/.cache/deflate3d",
) -> Tuple[OfficialNNUNetPlainConvUNet, Dict]:
    """Download (if needed) and strictly load an official MIC-DKFZ nnU-Net v2 checkpoint in pure PyTorch."""
    plans_path, ckpt_path, spec = download_nnunet_checkpoint(model_name, fold=fold, cache_dir=cache_dir)
    plans = json.loads(plans_path.read_text(encoding="utf-8"))
    cfg = plans["configurations"]["3d_fullres"]
    ak = cfg["architecture"]["arch_kwargs"]
    model = OfficialNNUNetPlainConvUNet(
        in_channels=1,
        num_classes=int(spec["num_classes"]),
        features_per_stage=ak["features_per_stage"],
        strides=ak["strides"],
        n_conv_per_stage=ak["n_conv_per_stage"],
        n_conv_per_stage_decoder=ak["n_conv_per_stage_decoder"],
    )
    n_tensors = model.load_safetensors_strict(ckpt_path)
    model.eval().to(device)
    meta = {
        "model_name": model_name,
        "fold": int(fold),
        "repo_id": spec["repo_id"],
        "s0_mm": float(spec["s0_mm"]),
        "patch_size_dhw": tuple(int(v) for v in cfg["patch_size"]),
        "use_mask_for_norm": bool(spec["use_mask_for_norm"]),
        "num_classes": int(spec["num_classes"]),
        "n_tensors": int(n_tensors),
    }
    return model, meta
