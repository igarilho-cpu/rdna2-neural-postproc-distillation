# RDNA 2 Neural Post-Processing Distillation — Engineering Post-Mortem

## Executive Summary

We set out to test whether an offline **dual-diffusion Hybrid Teacher** (`FLUX.2-klein-4B` + `RealVisXL_V5.0` with real depth ControlNet) could be distilled into a **~1.38M-parameter recurrent pyramidal CNN** running in real time inside a 1080p HDR deferred rendering pipeline on an **8 GB AMD Radeon RX 6650 XT (RDNA 2 / `gfx1032`, 32 CUs, no dedicated Tensor/WMMA matrix cores)**.

- **What succeeded completely:** the offline teacher pipeline, depth-based hallucination suppression (`Sky Gate`), halo-free guided-filter residual anchoring, temporal motion-vector stabilization (`warped_l1_ratio = 1.020–1.097` across all 6 scenes), facial identity preservation (`ArcFace = 0.9423 min / 0.9585 mean`), cloud resilience/zero-quota monitoring infrastructure, and ONNX/FP16 export verification (`max_abs_err <= 5.62e-6`).
- **What failed the deployment gate:** both student variants collapsed into a **near-identity plateau** (`delta ≈ 0`, holdout perceptual gap closed `+0.31%` / `-0.23%` vs. our `>= 40%` gate). Combined with structural compute and resolution limits on RDNA 2 without matrix cores, we made the disciplined engineering decision to **halt and archive the project before investing in Phase 2 HLSL/DX12 integration**.

---

## Bottleneck 1 — Student Identity Plateau (`delta ≈ 0`)

Despite scaling training from a quick pilot (`2.66M` params, `280` steps) to a calibrated run (`1.386M` / `1.395M` params, `2,400` optimizer steps on an NVIDIA A100-SXM4-40GB, strict FP32 residual addition and loss evaluation, depth-based disocclusion masks, and curriculum temporal weighting), both variants failed to close the perceptual gap against the Hybrid Teacher:

| Variant | Train Gap Closed | Holdout Gap Closed | `mean \|delta\|` (ep 60) | Final `refiner.weight` std |
| :--- | :---: | :---: | :---: | :---: |
| `s4_passive` | `+0.10%` | `+0.31%` | `0.00743` | `0.00746` *(shrank from `0.010` init!)* |
| `s4_refiner_halfres` | `+0.05%` | `-0.23%` | `0.00990` | `0.02592` *(bias-dominated)* |

### Root-Cause Analysis
1. **Premature temporal loss ramp:** During epochs 1–20 (`w_temp = 0.0`), training loss steadily decreased (`0.061 → 0.049`). Immediately after `w_temp` ramped from `0.046` (ep 30) to `0.200` (ep 60), the composite loss **rebounded upward to `0.063`** — punishing residual changes before the network had learned to reproduce the teacher.
2. **Unnormalized `batch_size=1` gradients with conflicting scene residuals:** Each AdamW step sampled a single 4-frame sequence without `GroupNorm` or `LayerNorm`. Because overexposed close-ups (`scene_06_closeup_skin`) and darker high-contrast scenes push residuals in opposing directions, `E[y - x]` fluctuates around zero, making `delta → 0` a strong saddle point.
3. **Final-layer small initialization (`std=0.01`) + BF16 conv autocast:** Although the residual addition and loss terms ran in FP32, the convolutional backbone still ran under `bfloat16` autocast while `refiner.weight` started near zero, encouraging the optimizer to dampen `refiner.weight` rather than grow expressive tonal/material filters.

> **Fast fix identified (not executed after hardware ROI decision):** Verify single-frame overfit first (`L1` only, pure FP32, `assert gap_closed >= 80%`), add `GroupNorm`, switch to gradient accumulation across all training scenes (`effective_batch = 4`), and keep `w_temp = 0.0` until `holdout_gap >= 40%`.

---

## Bottleneck 2 — Nyquist Resolution Barrier (`540p → 1080p`) vs. 1×1 Dither

The raw pre-upscaler HDR color buffer contains **single-pixel (`1×1`) stochastic dither/stipple artifacts** on skin, foliage, hair edges, and distant asphalt.
- Offline diffusion teachers running near full resolution clean that dither cleanly while synthesizing coherent pores, clearcoat reflections, and natural fabric texture.
- In contrast, a real-time student restricted to a **`480×270` (`1/4×`) backbone** and at most a **`960×540` (`1/2×`) refiner** operates below the Nyquist frequency of `1×1` 1080p stipple. Bilinear/depth-aware upsampling back to `1920×1080` can shift low-frequency lighting, contrast, and color grading, but **cannot hallucinate crisp high-frequency micro-texture matching a 4B–6B diffusion model** without substantial compute or post-TAA clean inputs.

---

## Bottleneck 3 — Limited Lighting Diversity (Daylight-Only Dataset)

All 6 captured sequences (`192` continuous frames at `1920×1072`) were captured under morning/daylight conditions because the test environment initialized at `08:42` local scene time. Our automated capture gate strictly required `raw_luma_mean < 0.8` for night sequences and therefore **intentionally skipped labeling daytime footage as night** rather than corrupting the benchmark.

Even if the student had converged, a model trained solely on daylight scenes would not be validated for low-light urban tone-mapping, specular light-source glare, or deep shadow noise — key scenarios where neural post-processing matters most.

---

## Bottleneck 4 — RDNA 2 Compute-to-Quality ROI (No Dedicated Matrix Cores)

The target GPU (**AMD Radeon RX 6650 XT**, 8 GB GDDR6, `gfx1032`, 32 CUs) lacks dedicated Tensor / WMMA matrix cores (~10.8 TFLOPS FP32, ~21.6 TFLOPS FP16 packed, ~43.2 TOPS INT8 DP4a peak; ~240 GB/s effective DRAM bandwidth outside the 32 MB Infinity Cache).

| Variant | Parameters | Compute @ 1080p | Est. HLSL INT8 VRAM | 64f Rollout Drift | ONNX Parity (`max_err`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `s4_passive` | `1,385,995` | `10.85 GMACs` | **`61.89 MiB`** (`24.8%` of cap) | `0.77%` | `5.62e-6` |
| `s4_refiner_halfres` | `1,394,515` | `15.33 GMACs` | **`85.13 MiB`** (`34.1%` of cap) | `0.59%` | `2.51e-6` |

While both variants easily fit inside the **`250 MiB` VRAM cap**, executing **`10.85–15.33 GMACs` per frame** via custom HLSL DP4a compute shaders alongside a heavy deferred rendering pipeline consumes **`~3–5.5 ms` of GPU frame time** (~15–25% of a 30–45 FPS budget). Without hardware matrix cores (unlike RTX Tensor Cores or RDNA 3/4 WMMA), spending 15–25% of frame time to imitate a lightweight 1.38M-param approximation of an offline teacher yields **unfavorable engineering ROI** compared to classical shader-level tuning and upscaler improvements.

---

## Engineering Practices Worth Reusing

1. **Prompt Token Discipline (`<= 72` tokens):** Early `RealVisXL_V5.0` runs silently truncated `", zero added objects"` past CLIP's 77-token ceiling. Shortening prompts to 39–41 material-only tokens eliminated hallucinations completely.
2. **Edge-Aligned Guided Filter Residual Anchoring:** Replacing `GaussianBlur` with a box-filter-based `guided_filter_rgb` removed ~3 px double-edge halos around high-contrast fine details (neck jewelry, emblems, signs).
3. **Depth-Buffer Sky Gate:** Using real linearized depth prevents diffusion teachers from inventing trees, skyline silhouettes, or signs over open sky pixels while allowing smooth atmospheric color shifts.
4. **Zero-Quota Sentinel Infrastructure:** Writing `HEARTBEAT`, `DONE`, and `ERROR` sentinels with explicit FUSE flush delays (`os.sync()` + 20 s + sentinel + 15 s + `runtime.unassign()`) prevented idle cloud GPU billing and survived transient API rate limits without ever polling a browser UI.
