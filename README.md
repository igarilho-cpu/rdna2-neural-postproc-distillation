# RDNA 2 Neural Post-Processing Distillation

**Offline dual-diffusion teacher pipeline, 1.38M-param pyramidal student distillation framework, verified ONNX/FP16 export, and empirical hardware feasibility post-mortem targeting 8 GB AMD RDNA 2 GPUs (no dedicated Tensor/WMMA matrix cores).**

> **Honest Research Outcome:** This project was **stopped and archived before Phase 2 shader integration**. The offline Hybrid Teacher, hallucination guards, cloud orchestration infrastructure, and ONNX/FP16 export pipeline all passed strict validation, while the distilled 1.38M student hit a near-identity plateau (`+0.31% / -0.23%` holdout gap closed vs. a `>= 40%` gate) and presented poor compute-to-quality ROI at `10.85–15.33 GMACs` on RDNA 2 without matrix cores. Publishing negative empirical results saves other graphics and ML engineers from repeating the same dead ends.

---

## Architecture Overview

Target environment: **1080p HDR deferred rendering pipeline** (`1920×1072` active frame: linear RGB + reversed-Z Depth + pixel-space Motion Vectors) targeting an **AMD Radeon RX 6650 XT (8 GB GDDR6, RDNA 2 / `gfx1032`, 32 CUs, no WMMA/Tensor Cores)** with a strict **`<= 250 MiB` runtime VRAM cap**.

```text
Offline Distillation (NVIDIA A100-SXM4-40GB)
─────────────────────────────────────────────
1080p HDR Sequence (RGB + Depth + MV, 32f)
  ├── Fixed ACES exposure per clip (zero pumping)
  ├── Teacher A: FLUX.2-klein-4B  ──► Guided-Filter residual anchoring (halo-free)
  ├── Teacher B: RealVisXL_V5.0 + ControlNet Depth 0.85 (39–41 / 77 CLIP tokens)
  ├── Depth Sky Gate + Specular/Text Masks + ArcFace Identity Guard
  └── Adaptive Material Fusion + Bidirectional MV Consensus ──► Hybrid Target

Student A/B (~1.38M–1.39M params, ON/OFF fixed operating point)
────────────────────────────────────────────────────────────────
480×270 (1/4×) Recurrent Pyramidal U-Net (32/64/96/160, ZERO DWConv, Global SE)
  ├── Bounded 16ch latent state H_t gated by depth disocclusion mask
  ├── Variant A (`s4_passive`):          1×1 @ 960×540 + upsample  (10.85 GMACs | 61.89 MiB)
  └── Variant B (`s4_refiner_halfres`):  2×3×3 C=24 @ 960×540      (15.33 GMACs | 85.13 MiB)
```

---

## Key Empirical Results

### 1. Hybrid Teacher Stability & Identity Preservation

![Teacher temporal stability and ArcFace identity benchmarks](benchmarks/plots/teacher_temporal_stability.png)

- **Zero hallucinations across all 6 scenes** after removing object nouns from prompts, trimming CLIP length to **`39–41 / 77` tokens**, and enforcing the depth-based **Sky Gate**.
- **Halo elimination:** replacing Gaussian residual decomposition with `guided_filter_rgb` removed ~3 px double-edge halos on high-contrast jewelry and emblems.
- **Temporal stability:** bidirectional MV residual consensus achieved **`warped_l1_ratio = 1.020–1.097`** on every scene (gate `<= 1.15`).
- **Identity preservation:** `ArcFace` cosine similarity reached **`0.9423 min / 0.9585 mean`** on the pilot character sequence (`scene_02_daylight_character`) and **`0.981 / 0.982`** on `scene_08_sky_signage` (gate `>= 0.88`).

### 2. Student Distillation Dynamics (Identity Plateau)

![Student training loss rebound and holdout plateau](benchmarks/plots/training_loss_and_plateau.png)

Running **2,400 AdamW steps** (`60` epochs × `40` 4-frame unrolled sequences) on an A100-40GB revealed why the student stayed near identity:
- Loss dropped steadily (`0.061 → 0.049`) while `w_temp = 0.0`, then **rebounded to `0.063`** once the temporal weight ramped up to `0.200`.
- Exported final-layer weights in `s4_passive` actually **shrank** from `std = 0.010` initialization to `std = 0.00746`, confirming a saddle point at `delta ≈ 0` caused by unnormalized `batch_size=1` conflicting residuals and premature temporal weighting.

### 3. Hardware Budget A/B & Export Parity

![Student hardware budget comparison on RDNA 2](benchmarks/plots/hardware_budget_ab.png)

| Variant | Parameters | Weights (FP16 / INT8) | Compute @ 1080p | Est. HLSL INT8 VRAM | 64f Drift | ONNX Parity (`max_err`) | Holdout Gap Closed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`s4_passive`** | `1,385,995` | `2.64 / 1.32 MiB` | `10.85 GMACs` | **`61.89 MiB`** (`<= 250`) | `0.77%` | **`5.62e-6`** (`5.31 MiB`) | `+0.31%` *(fail)* |
| **`s4_refiner_halfres`** | `1,394,515` | `2.66 / 1.33 MiB` | `15.33 GMACs` | **`85.13 MiB`** (`<= 250`) | `0.59%` | **`2.51e-6`** (`5.34 MiB`) | `-0.23%` *(fail)* |

Read the full technical analysis in [`docs/POST_MORTEM_RDNA2.md`](docs/POST_MORTEM_RDNA2.md).

---

## Repository Layout

```text
rdna2-neural-postproc-distillation/
├── README.md
├── LICENSE
├── .gitignore
├── src/
│   ├── architecture/
│   │   └── v5_pyramid_student.py        # V5PyramidStudent (~1.38M / 1.39M) + budget estimator
│   ├── distillation/
│   │   ├── hybrid_teacher_pipeline.py   # FLUX + RealVisXL Depth + Guided Filter + Sky Gate + MV consensus
│   │   └── train_student.py             # Unrolled 4-frame loop + ONNX parity export + FP16 manifest packer
│   └── infra/
│       └── cloud_run_watcher.py         # Zero-quota sentinel watcher (anti-sleep + SHA-256 verification)
├── benchmarks/
│   ├── metrics_phase1b_sanitized.json   # Sanitized real metrics & epoch curves (6 daylight scenes)
│   ├── weights_v5_manifest.json         # FP16 tensor shapes/offsets manifest (no binary weights)
│   └── plots/
│       ├── training_loss_and_plateau.png
│       ├── teacher_temporal_stability.png
│       └── hardware_budget_ab.png
├── scripts/
│   └── generate_plots.py                # Reproduces all 3 plots from sanitized JSON
└── docs/
    └── POST_MORTEM_RDNA2.md             # Deep dive into all 4 technical bottlenecks
```

---

## Reproducing Audits & Plots

```bash
# 1. Verify exact parameter count, GMACs, and HLSL INT8 VRAM budget
python src/architecture/v5_pyramid_student.py

# 2. Regenerate all benchmark plots from sanitized metrics
pip install matplotlib numpy
python scripts/generate_plots.py
```

---

## Sanitization & Licensing

This repository contains **engineering core code, sanitized aggregate benchmark JSONs, layer-offset manifests, and documentation only**. No proprietary assets, rendered media frames, video clips, model weights, or private credentials are included. Licensed under the [MIT License](LICENSE).
