"""
Unrolled 4-frame student distillation training loop, FP16 layer manifest packer,
and validated ONNX exporter (`dynamo=False` + ONNXRuntime parity check < 1e-3).

This script preserves the exact Phase 1B experimental configuration used to
reproduce the benchmark curves in `benchmarks/metrics_phase1b_sanitized.json`
and documents the plateau behavior analyzed in `docs/POST_MORTEM_RDNA2.md`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.architecture.v5_pyramid_student import V5PyramidStudent, estimate_hardware_budget

TRAIN_EPOCHS = 60
SEQS_PER_EPOCH = 40
WARMUP_STEPS = 150
LR_MAX = 6e-4
LR_MIN = 1e-5


def warp_tensor_mv(t: torch.Tensor, mv: torch.Tensor) -> torch.Tensor:
    _, _, h, w = t.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=t.device, dtype=t.dtype),
        torch.arange(w, device=t.device, dtype=t.dtype),
        indexing="ij",
    )
    gx = 2.0 * (xx[None] + mv[:, 0]) / max(w - 1, 1) - 1.0
    gy = 2.0 * (yy[None] + mv[:, 1]) / max(h - 1, 1) - 1.0
    return F.grid_sample(t, torch.stack([gx, gy], dim=-1), mode="bilinear", padding_mode="border", align_corners=True)


def charbonnier(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.mean(torch.sqrt((a.float() - b.float()) ** 2 + eps * eps))


def grad_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    af, bf = a.float(), b.float()
    return F.l1_loss(af[..., :, 1:] - af[..., :, :-1], bf[..., :, 1:] - bf[..., :, :-1]) + F.l1_loss(
        af[..., 1:, :] - af[..., :-1, :], bf[..., 1:, :] - bf[..., :-1, :]
    )


def fft_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(
        torch.abs(torch.fft.rfft2(a.float(), norm="ortho")),
        torch.abs(torch.fft.rfft2(b.float(), norm="ortho")),
    )


def lr_at_step(step: int, total_steps: int) -> float:
    if step < WARMUP_STEPS:
        return LR_MAX * float(step + 1) / float(max(WARMUP_STEPS, 1))
    prog = float(step - WARMUP_STEPS) / float(max(total_steps - WARMUP_STEPS, 1))
    return LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1.0 + math.cos(math.pi * min(prog, 1.0)))


def train_variant(
    variant_name: str,
    use_refiner_halfres: bool,
    cache: Dict[str, Dict[str, torch.Tensor]],
    train_scenes: List[str],
    lpips_fn: nn.Module,
    seed: int = 20261228,
) -> Tuple[V5PyramidStudent, List[Dict]]:
    """
    Runs 2,400 AdamW steps (60 epochs x 40 4-frame unrolled sequences) with:
    - BF16 autocast for convs, strict FP32 residual & loss evaluation
    - Depth-based disocclusion masks gating temporal state and temporal loss
    - 15% history dropout to prevent exposure bias
    - Curriculum temporal loss (`w_temp=0.0` for first 35%, ramping to `0.20`)
    """
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = V5PyramidStudent(use_refiner_halfres=use_refiner_halfres).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    assert 1_100_000 <= n_params <= 1_480_000, f"{variant_name}: params={n_params} out of target range"

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR_MAX, weight_decay=1e-4)
    total_steps = TRAIN_EPOCHS * SEQS_PER_EPOCH
    global_step = 0
    history: List[Dict] = []
    rng = np.random.default_rng(seed)

    for epoch in range(TRAIN_EPOCHS):
        model.train()
        ep_loss = 0.0
        ep_delta = 0.0
        for _ in range(SEQS_PER_EPOCH):
            lr = lr_at_step(global_step, total_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            prog = float(global_step) / float(max(total_steps, 1))
            w_temp = 0.0 if prog < 0.35 else 0.20 * min(1.0, (prog - 0.35) / 0.65)

            scene = train_scenes[int(rng.integers(0, len(train_scenes)))]
            t0 = int(rng.integers(0, cache[scene]["x"].shape[0] - 4))
            flip = bool(rng.random() < 0.5)
            ev_scale = float(2.0 ** rng.uniform(-0.22, 0.22))

            h_prev = torch.zeros(1, 16, 270, 480, device=device)
            y_prev = None
            optimizer.zero_grad(set_to_none=True)
            loss_seq = torch.tensor(0.0, device=device, dtype=torch.float32)

            for k in range(4):
                ti = t0 + k
                x = torch.clamp(cache[scene]["x"][ti : ti + 1].to(device) * ev_scale, 0.0, 1.0)
                y = torch.clamp(cache[scene]["y"][ti : ti + 1].to(device) * ev_scale, 0.0, 1.0)
                d = cache[scene]["d"][ti : ti + 1].to(device)
                n = cache[scene]["n"][ti : ti + 1].to(device).clone()
                mv = cache[scene]["mv"][ti : ti + 1].to(device).clone()
                vf = cache[scene]["v"][ti : ti + 1].to(device)

                if flip:
                    x = torch.flip(x, [3])
                    y = torch.flip(y, [3])
                    d = torch.flip(d, [3])
                    n = torch.flip(n, [3])
                    mv = torch.flip(mv, [3])
                    vf = torch.flip(vf, [3])
                    n[:, 0] = -n[:, 0]
                    mv[:, 0] = -mv[:, 0]

                mv_q = F.interpolate(mv, size=(270, 480), mode="bilinear", align_corners=False) * (480.0 / mv.shape[3])
                vq = F.interpolate(vf, size=(270, 480), mode="area")
                if k == 0 or rng.random() < 0.15:
                    h_in = torch.zeros_like(h_prev)
                    valid_q = torch.zeros_like(vq)
                else:
                    h_in = warp_tensor_mv(h_prev, mv_q)
                    valid_q = vq

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pred, h_new = model(x, d, n, h_in, valid_q)

                pred_f, x_f, y_f = pred.float(), x.float(), y.float()
                loss_k = (
                    charbonnier(pred_f, y_f)
                    + 0.50 * F.l1_loss(pred_f - x_f, y_f - x_f)
                    + 0.25 * grad_loss(pred_f, y_f)
                    + 0.08 * fft_loss(pred_f[:, :, ::2, ::2], y_f[:, :, ::2, ::2])
                )
                if k in (1, 3):
                    loss_k = loss_k + 0.20 * lpips_fn(
                        pred_f[:, :, ::2, ::2] * 2.0 - 1.0, y_f[:, :, ::2, ::2] * 2.0 - 1.0
                    ).mean()
                if w_temp > 0.0 and y_prev is not None:
                    pw = warp_tensor_mv(y_prev.float(), mv)
                    l_t = torch.sum(torch.abs(pred_f - pw) * vf) / torch.clamp(torch.sum(vf) * 3.0, min=1.0)
                    loss_k = loss_k + w_temp * l_t

                loss_seq = loss_seq + loss_k / 4.0
                h_prev = h_new.float()
                y_prev = pred_f

            loss_seq.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            global_step += 1
            ep_loss += float(loss_seq.item())
            ep_delta += float((y_prev - x_f).abs().mean().item())

        if (epoch + 1) % 10 == 0 or epoch == TRAIN_EPOCHS - 1:
            history.append(
                {
                    "epoch": epoch + 1,
                    "step": global_step,
                    "lr": lr,
                    "w_temp": w_temp,
                    "loss": ep_loss / SEQS_PER_EPOCH,
                    "mean_abs_delta": ep_delta / SEQS_PER_EPOCH,
                }
            )
    return model, history


def build_fp16_manifest(model: nn.Module, out_bin: str, out_manifest: str) -> Dict:
    """Packs FP16 weights aligned to 16 bytes and writes a C++/HLSL ingestion manifest."""
    tensors = []
    offset = 0
    buf = bytearray()
    for name, param in model.state_dict().items():
        arr = param.detach().cpu().numpy().astype(np.float16)
        raw = arr.tobytes()
        pad = (-len(raw)) % 16
        tensors.append(
            {
                "name": name,
                "dtype": "fp16",
                "shape": list(arr.shape),
                "offset": offset,
                "nbytes": len(raw),
                "scale_absmax": round(float(np.max(np.abs(arr))) if arr.size else 0.0, 6),
            }
        )
        buf.extend(raw)
        buf.extend(b"\x00" * pad)
        offset += len(raw) + pad

    with open(out_bin, "wb") as bf:
        bf.write(buf)
    sha256 = hashlib.sha256(buf).hexdigest()
    manifest = {
        "schema": "neural_postproc_weights_fp16_manifest_v1",
        "total_bytes": len(buf),
        "total_mib": round(len(buf) / (1024 ** 2), 3),
        "sha256": sha256,
        "tensor_count": len(tensors),
        "tensors": tensors,
    }
    with open(out_manifest, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    return manifest


def export_and_verify_onnx(model: nn.Module, onnx_path: str) -> Dict[str, object]:
    """Exports model with legacy TorchScript exporter (`dynamo=False`) and verifies ORT parity."""
    m_cpu = model.cpu().eval().float()
    dummy = (
        torch.rand(1, 3, 1080, 1920, dtype=torch.float32),
        torch.rand(1, 1, 1080, 1920, dtype=torch.float32),
        torch.randn(1, 2, 1080, 1920, dtype=torch.float32) * 0.2,
        torch.randn(1, 16, 270, 480, dtype=torch.float32) * 0.1,
        torch.ones(1, 1, 270, 480, dtype=torch.float32),
    )
    with torch.no_grad():
        pt_y, pt_h = m_cpu(*dummy)

    try:
        torch.onnx.export(
            m_cpu,
            dummy,
            onnx_path,
            opset_version=17,
            dynamo=False,
            input_names=["x_full", "d_full", "n_full", "h_prev", "valid_mask"],
            output_names=["y_full", "h_new"],
        )
    except TypeError:
        torch.onnx.export(
            m_cpu,
            dummy,
            onnx_path,
            opset_version=17,
            input_names=["x_full", "d_full", "n_full", "h_prev", "valid_mask"],
            output_names=["y_full", "h_new"],
        )

    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    feeds = {k: v.numpy() for k, v in zip(["x_full", "d_full", "n_full", "h_prev", "valid_mask"], dummy)}
    ort_y, ort_h = sess.run(None, feeds)
    max_err = float(max(np.max(np.abs(pt_y.numpy() - ort_y)), np.max(np.abs(pt_h.numpy() - ort_h))))
    return {
        "onnx_mib": round(os.path.getsize(onnx_path) / (1024 ** 2), 2),
        "onnx_max_abs_err": max_err,
        "valid_under_1e3": max_err < 1e-3,
        "budget": estimate_hardware_budget(model.use_refiner_halfres),
    }
