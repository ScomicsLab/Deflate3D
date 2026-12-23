# Deflate3D

In this repository, we present **Deflate3D**, a closed-form, training-free inference-time method that adapts frozen $3\times 3\times 3$ 3D convolutional segmentation networks (including unmodified official [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) checkpoints) directly to thick-slice MRI sampling grids without retraining, gradient updates, or source training data.

Deflate3D works out-of-the-box on frozen thin-slice 3D CNNs and unifies:
- **Even–odd depth-tap kernel decomposition** preserving exact layer-wise zeroth-moment (depth-constant) responses ($W_{\mathrm{DC}}$)
- **Ornstein–Uhlenbeck (OU) variance-aware antisymmetric scaling** (connecting directly to algebraic multigrid linear restriction as its first-moment special case, `Deflate3D-V1`)
- **Stage-wise anisotropic axial stride collapse** respecting mixed stride schedules ($q_\ell \in \{1, 2\}$) with paired two-phase averaging of `ConvTranspose3d` layers or halving of trilinear $z$-scales
- **Optional partial resampling** (e.g., $8 \to 4\text{ mm}$) under severe anisotropy to interpolate between direct native-grid adaptation and full resampling
- **Zero per-scan model copies** via an in-place cached projector (`NNUNetDeflate3DProjector` / `Deflate3DProjector`) with PyTorch 2.6+ `bf16` autocast-cache safety.

![Deflate3D Method Overview](assets/method_overview.png)

**Deflate3D: Adapting pretrained 3D segmentation networks to thick-slice MRI without retraining** \
Yuxuan Jiang\*, Yiqun Dong, Xuancheng Zhou, Yuming Chen, Hao Chi\* \
*Submitted to Medical Image Analysis* \
[ [bibtex](bibtex.bib) | [configs](configs/benchmark_manifest.json) ]

![Graphical Abstract](assets/graphical_abstract.png)

---

### Key Features and Benchmark Summary

Across four MRI cohorts (586 evaluated 3D volume instances across BraTS2021, MSD Heart, MSD Hippocampus, and clinically acquired 10 mm ACDC cardiac MRI) and 10 unmodified official MIC-DKFZ nnU-Net v2 fold checkpoints:

| Benchmark / Setting | Native 3D | Full Trilinear | Direct Deflate3D-OU | Hybrid (Partial + OU) | Speedup vs. Trilinear | Peak Reserved VRAM Saved |
|---|---:|---:|---:|---:|---:|---:|
| Official nnU-Net v2 Heart (8 mm, $N=20$, 5-fold CV) | 0.131 | 0.921 | **0.889** | **0.912** ($8{\to}4$ mm) | **3.40×** (Direct) / **2.19×** (Hybrid) | **48.0%** (Direct) / **32.6%** (Hybrid) |
| Official nnU-Net v2 Heart (5 mm, $N=20$, 5-fold CV) | 0.513 | 0.928 | **0.913** | — | **2.74×** | **45.6%** |
| Official nnU-Net v2 Hippocampus (3 mm, $N=93$ zero-overlap clusters) | 0.139 | 0.856 | **0.806** | **0.815** ($3{\to}2$ mm) | 2.27× fewer FLOPs | — |
| Controlled BraTS2021 `ResUNet3D-GN(8)` (8 mm, $N=52$, 3 seeds) | 0.630 | 0.703 | **0.736** | — | **5.91×** | **80.3%** (5.08× lower) |
| Acquired Clinical ACDC (10 mm, $N=127$, 3 seeds; single-model LVEF MAE ↓) | 17.65 pp | 15.18 pp | **12.67 pp** *(EDV: 42.67 vs. 37.15 mL; Dice: 0.639 vs. 0.655)* | — | — | — |

![Pareto Frontiers and GPU Memory Scaling](assets/pareto_and_vram.png)

![Qualitative MRI Comparisons](assets/qualitative_mri.png)

---

### How to Use Deflate3D (Command-Line Interface)

Following the single-command design of [SynthSeg](https://github.com/BBillot/SynthSeg), you can run official MIC-DKFZ nnU-Net v2 checkpoints directly on thick-slice NIfTI scans with one command (checkpoints are automatically downloaded and cached from HuggingFace Hub):

```bash
python scripts/commands/Deflate3D_predict.py \
    --i <input> \
    --o <output> \
    [--model nnunet_heart] [--fold 0] [--mode ou] \
    [--partial-spacing 4.0] [--fixed-L 70.0] \
    [--spacing-z <mm>] [--post <posteriors>] [--mirror] [--cpu]
```

*(If installed via `pip install -e .`, you can also invoke `deflate3d-predict` directly.)*

**Arguments:**
- `--i`: Path to an input NIfTI scan (`.nii` / `.nii.gz`), a folder of NIfTI scans, or a `.txt` file listing one scan path per line.
- `--o`: Path to save the predicted segmentation (must match `--i`: file, folder, or `.txt` list). Outputs are saved in the **exact native NIfTI geometry** (affine and header preserved).
- `--model`: Official MIC-DKFZ nnU-Net v2 checkpoint to download and adapt:
  - `nnunet_heart`: `MIC-DKFZ/nnUNet_msd-heart` (6 stages, $q=[1,2,2,2,2,1]$, $s_0=1.37\text{ mm}$, left atrium)
  - `nnunet_hippocampus`: `MIC-DKFZ/nnUNet_msd-hippocampus` (4 stages, $q=[1,2,2,2]$, $s_0=1.0\text{ mm}$, anterior/posterior hippocampus)
- `--fold`: Official cross-validation fold in `{0, 1, 2, 3, 4}` (default: `0`).
- `--mode`: Adaptation mode:
  - `ou` *(default)*: **Deflate3D-OU** ($\gamma_{\mathrm{sym}}=\sinh(s_{0,\ell}/\hat{L})/\sinh(s_\ell/\hat{L})$, $\gamma_{\mathrm{anti}}=\sqrt{(1-e^{-2s_{0,\ell}/\hat{L}})/(1-e^{-2s_\ell/\hat{L}})}$)
  - `static`: **Deflate3D-Static** (parameter-free long-correlation limit: $\gamma_{\mathrm{sym}}=s_{0,\ell}/s_\ell$, $\gamma_{\mathrm{anti}}=\sqrt{s_{0,\ell}/s_\ell}$)
  - `v1`: **Deflate3D-V1** (first-moment linear multigrid restriction: $\gamma_{\mathrm{sym}}=\gamma_{\mathrm{anti}}=s_{0,\ell}/s_\ell$)
  - `stride_only`: Axial stride & decoder collapse without kernel deflation ($\gamma_{\mathrm{sym}}=\gamma_{\mathrm{anti}}=1$)
  - `2d`: Full 2D slice-wise collapse ($\gamma_{\mathrm{sym}}=\gamma_{\mathrm{anti}}=0$)
  - `native`: Unadapted native-grid baseline
- `--partial-spacing`: *(optional)* Intermediate through-plane spacing $s_{\mathrm{inter}}$ (mm) for partial trilinear resampling + Deflate3D (e.g., `--partial-spacing 4.0` for $8{\to}4\text{ mm}$ cardiac MRI).
- `--fixed-L`: *(optional)* Fixed cohort correlation length $L$ (mm) to bypass per-scan lag-1 correlation estimation (e.g., `--fixed-L 70.0` for thoracic MRI or `--fixed-L 10.0` for hippocampal ROIs).
- `--spacing-z`: *(optional)* Override through-plane slice spacing $s$ (mm); defaults to `nii.header.get_zooms()[2]`.
- `--post`: *(optional)* Save 4D softmax posterior probability maps alongside hard labels.
- `--mirror`: *(optional)* Enable 8-mirror test-time augmentation.
- `--cpu` / `--fp32`: *(optional)* Force CPU execution or disable CUDA `bf16` mixed precision.

---

### Python API Quickstart

#### 1. Adapt an official MIC-DKFZ nnU-Net v2 checkpoint in 5 lines

```python
import torch
from deflate3d import NNUNetDeflate3DProjector, load_official_nnunet, predict_nifti_nnunet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, meta = load_official_nnunet("nnunet_heart", fold=0, device=device)
projector = NNUNetDeflate3DProjector(model, device=device)

# Direct native-grid inference (or pass partial_spacing=4.0 for 8->4 mm hybrid inference)
info = predict_nifti_nnunet(
    input_path="thick_8mm_heart.nii.gz",
    output_path="pred_heart_ou.nii.gz",
    projector=projector,
    s0=meta["s0_mm"],
    patch_orig=meta["patch_size_dhw"],
    use_mask_for_norm=meta["use_mask_for_norm"],
    mode="ou",
)
```

#### 2. Adapt any frozen 3D U-Net (`ResUNet3D` / `PlainConvUNet3D`) in place

```python
import torch
from deflate3d import Deflate3DProjector, PlainConvUNet3D

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
base_model = PlainConvUNet3D(1, 2, norm_type="instance").eval()
projector = Deflate3DProjector(base_model, device=device)  # base_model stays untouched

x_thick = torch.randn(1, 1, 20, 128, 128, device=device)
logits_ou = projector.infer_single(x_thick, s0=1.0, s=8.0, mode="ou", mask_mode="nonzero")
logits_static = projector.infer_single(x_thick, s0=1.0, s=8.0, mode="static")
```

#### 3. Standalone 3D kernel deflation

```python
from deflate3d import compute_anisotropic_schedule, deflate_kernel_3d

sched = compute_anisotropic_schedule(s0=1.37, s=8.0, stage_z_strides_orig=[1, 2, 2, 2, 2, 1], mode="ou", corr_length=71.8)
# sched.adapted_z_strides -> [1, 1, 1, 2, 2, 1]
w_adapted = deflate_kernel_3d(conv3d.weight, gamma_sym=sched.gamma_syms[0], gamma_anti=sched.gamma_antis[0])
```

---

### Installation

1. Clone this repository:
```bash
git clone https://github.com/ScomicsLab/Deflate3D.git
cd Deflate3D
```

2. Create a Python 3.10+ environment and install dependencies (PyTorch 2.x + pure-Python `safetensors`, `nibabel`, `scipy` — **no `nnunetv2` installation required** to load official nnU-Net v2 checkpoints):
```bash
conda create -n deflate3d python=3.10 -y
conda activate deflate3d
pip install -r requirements.txt
pip install -e .
```

3. Verify all mathematical invariants and runtime tests (pure CPU, ~2 seconds):
```bash
pytest -v tests/test_invariants.py
```

---

### Tutorials and Benchmarking

- [scripts/tutorials/1_quickstart_kernel_and_schedule.py](scripts/tutorials/1_quickstart_kernel_and_schedule.py): Even–odd kernel decomposition, exact DC-sum invariance, and anisotropic OU stage schedules.
- [scripts/tutorials/2_adapt_custom_3d_unet.py](scripts/tutorials/2_adapt_custom_3d_unet.py): Adapting frozen `ResUNet3D` and `PlainConvUNet3D` models with dynamic OU, static, fixed-$L$, batch-safe per-sample OU ($B > 1$), and AdaBN composition.
- [scripts/tutorials/3_official_nnunet_inference.py](scripts/tutorials/3_official_nnunet_inference.py): Direct and partial-resampling ($8{\to}4$ mm) inference with unmodified official MIC-DKFZ nnU-Net v2 checkpoints.
- [scripts/commands/benchmark_nnunet.py](scripts/commands/benchmark_nnunet.py): Fixed-geometry GPU latency, peak allocated/reserved memory, and sliding-window GFLOPs profiler for official nnU-Net v2 Heart.

---

### Operating Boundaries (When to Use What)

Consistent with our manuscript analysis, Deflate3D has explicit operating boundaries:
- **Contiguous thick-slice acquisitions** (Gaussian/slab PSF): Direct `Deflate3D-OU` (or partial resampling + `Deflate3D-OU` at high anisotropy such as 8 mm) recovers severe native-grid collapse while cutting latency and GPU memory.
- **Zero-PSF inter-slice gaps**: Strong aliasing without slab averaging degrades `Deflate3D-OU` relative to trilinear resampling.
- **Normalization & architecture**: On frozen `BatchNorm3d`, `Deflate3D-OU` prevents deep variance collapse (and composes cleanly with `AdaBN`). On residual `ResUNet3D` at moderate spacing (3–5 mm) on smooth tumors, `stride_only` can outperform kernel deflation; on non-residual `PlainConvUNet`, kernel deflation consistently yields substantial gains.
- **Small ROIs & batched inference**: On tiny single-tile volumes ($\sim 3\text{ ms}$) or batched inference ($B > 1$), use `mode="static"` or a cohort-calibrated `--fixed-L` to remove per-scan correlation overhead.
- **Scope**: Applies to discrete $3\times 3\times 3$ 3D CNNs, not patch-tokenized 3D Vision Transformers.

---

### Repository Layout

```text
Deflate3D/
├── assets/                     # Overview, graphical abstract, Pareto/VRAM, and qualitative figures
├── configs/                    # Public benchmark & official checkpoint manifest
├── deflate3d/                  # Core PyTorch library (kernels, schedules, models, projector, predict, hub, simulation)
├── scripts/
│   ├── commands/               # CLI prediction (Deflate3D_predict.py) and GPU benchmarking
│   └── tutorials/              # Minimal runnable walkthrough scripts
├── tests/                      # Mathematical & runtime invariant test suite
├── bibtex.bib                  # BibTeX citation
├── LICENSE                     # Apache-2.0 License
├── pyproject.toml / setup.py   # Package installation metadata
└── requirements.txt            # Minimal runtime dependencies
```

---

### Citation

If you find this code or methodology useful in your research, please cite:

```bibtex
@article{jiang2026deflate3d,
  title   = {Deflate3D: Adapting pretrained 3D segmentation networks to thick-slice MRI without retraining},
  author  = {Jiang, Yuxuan and Dong, Yiqun and Zhou, Xuancheng and Chen, Yuming and Chi, Hao},
  journal = {Medical Image Analysis},
  year    = {2026},
  note    = {Manuscript under review}
}
```

---

### License and Contact

This repository is released under the [Apache-2.0 License](LICENSE). Official MIC-DKFZ nnU-Net v2 checkpoints downloaded via `deflate3d.hub` remain subject to their original HuggingFace repository licenses.

For questions, bug reports, or collaboration inquiries, please open an issue or contact the corresponding authors:
- **Yuxuan Jiang**: `jiangyuxuan0208@163.com` (School of Clinical Medicine, Southwest Medical University, Luzhou, Sichuan, China)
- **Hao Chi**: `chihao@hawaii.edu` (Department of Quantitative Health Sciences, John A. Burns School of Medicine, University of Hawaii at Manoa, Honolulu, Hawaii, USA)
