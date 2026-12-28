"""
Dual-diffusion Hybrid Teacher pipeline for offline pseudo-ground-truth generation
over 1080p HDR deferred rendering sequences (RGB + Depth + Motion Vectors).

Key engineering techniques validated during Phase 1A/1B:
1. Per-sequence fixed ACES exposure normalization (zero temporal exposure pumping).
2. Teacher A (`FLUX.2-klein-4B`): reference-image relighting with edge-preserving
   guided-filter residual anchoring (eliminates ~3 px high-contrast edge halos).
3. Teacher B (`RealVisXL_V5.0` + `ControlNet Depth` + `sdxl-vae-fp16-fix`):
   depth-conditioned img2img with concise prompts (39-41 CLIP tokens, strictly <= 72
   to prevent silent 77-token truncation of negative constraints).
4. Depth-buffer Sky Gate: blocks hallucinated opaque objects (trees/buildings/signs)
   in far-plane sky pixels while permitting smooth atmospheric gradients.
5. ArcFace identity preservation + adaptive material fusion (retaining Teacher A
   shadow depth & clearcoat highlights while using Teacher B for stochastic dither
   cleanup) + bidirectional motion-vector residual consensus.
"""
from __future__ import annotations

import inspect
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import sobel, uniform_filter


def aces_tonemap_hdr_to_srgb(hdr: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    """Linear HDR -> sRGB [0, 1] using the ACES filmic curve."""
    x = np.maximum(hdr.astype(np.float32) * float(exposure), 0.0)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
    return np.clip(
        np.where(mapped <= 0.0031308, mapped * 12.92, 1.055 * np.power(np.maximum(mapped, 1e-8), 1.0 / 2.4) - 0.055),
        0.0,
        1.0,
    ).astype(np.float32)


def compute_clip_exposure(frames: List[Dict], target_mid: float = 0.22) -> float:
    """Fixed per-sequence linear exposure derived from median luminance."""
    idxs = sorted({0, len(frames) // 4, len(frames) // 2, (3 * len(frames)) // 4, len(frames) - 1})
    meds = []
    for i in idxs:
        c = np.maximum(frames[i]["color"].astype(np.float32), 0.0)
        luma = 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]
        meds.append(float(np.median(luma)))
    clip_med = max(float(np.median(meds)), 1e-4)
    return float(np.clip(target_mid / clip_med, 1e-4, 20.0))


def linearize_depth_revz(depth: np.ndarray, near_z: float, far_z: float, inverted: bool = True) -> np.ndarray:
    d_c = np.clip(depth.astype(np.float32), 0.0, 1.0)
    n = np.float32(max(near_z, 1e-4))
    f = np.float32(max(far_z, float(n) + 1e-3))
    denom = (n + d_c * (f - n)) if inverted else (f - d_c * (f - n))
    return (n * f) / np.maximum(denom, np.float32(1e-6))


def depth_to_controlnet_pil(depth: np.ndarray, near_z: float, far_z: float, inverted: bool = True) -> Image.Image:
    z = linearize_depth_revz(depth, near_z, far_z, inverted)
    disp = 1.0 / np.maximum(z, 0.1)
    p2, p98 = np.percentile(disp, [2.0, 98.0])
    norm = np.clip((disp - p2) / max(p98 - p2, 1e-6), 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    return Image.fromarray(np.stack([u8, u8, u8], axis=-1), mode="RGB")


def warp_by_mv(src: np.ndarray, mv_px: np.ndarray, mv_sign: float = 1.0) -> np.ndarray:
    h, w = src.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = xx + mv_px[..., 0].astype(np.float32) * mv_sign
    map_y = yy + mv_px[..., 1].astype(np.float32) * mv_sign
    return cv2.remap(src.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def compute_disocclusion_mask(depth_curr: np.ndarray, depth_prev: np.ndarray, mv_px: np.ndarray) -> np.ndarray:
    # Note: cv2.remap squeezes (H, W, 1) -> (H, W), so keep depth_prev 2D and guard ndim
    prev_w = warp_by_mv(depth_prev, mv_px)
    if prev_w.ndim == 3:
        prev_w = prev_w[..., 0]
    rel_diff = np.abs(depth_curr - prev_w) / np.maximum(np.maximum(depth_curr, prev_w), 1e-4)
    return np.clip(1.0 - rel_diff / 0.08, 0.0, 1.0).astype(np.float32)


def guided_filter_rgb(guide_srgb: np.ndarray, src_delta: np.ndarray, radius: int = 8, eps: float = 0.004) -> np.ndarray:
    """Edge-aligned guided filter for halo-free residual decomposition."""
    g = (0.2126 * guide_srgb[..., 0] + 0.7152 * guide_srgb[..., 1] + 0.0722 * guide_srgb[..., 2]).astype(np.float32)
    k = (2 * radius + 1, 2 * radius + 1)
    mean_g = cv2.boxFilter(g, cv2.CV_32F, k)
    var_g = np.maximum(cv2.boxFilter(g * g, cv2.CV_32F, k) - mean_g * mean_g, 0.0)
    out = np.empty_like(src_delta, dtype=np.float32)
    for c in range(src_delta.shape[2]):
        p = src_delta[..., c].astype(np.float32)
        mean_p = cv2.boxFilter(p, cv2.CV_32F, k)
        cov_gp = cv2.boxFilter(g * p, cv2.CV_32F, k) - mean_g * mean_p
        a = cov_gp / (var_g + eps)
        b = mean_p - a * mean_g
        out[..., c] = cv2.boxFilter(a, cv2.CV_32F, k) * g + cv2.boxFilter(b, cv2.CV_32F, k)
    return out


def text_highfreq_mask(srgb: np.ndarray) -> np.ndarray:
    luma = 0.2126 * srgb[..., 0] + 0.7152 * srgb[..., 1] + 0.0722 * srgb[..., 2]
    gmag = np.hypot(sobel(luma, axis=1), sobel(luma, axis=0))
    local_mean = uniform_filter(gmag, size=9)
    mask = np.clip((gmag - 0.55) / 0.55, 0.0, 1.0) * np.clip((local_mean - 0.18) / 0.22, 0.0, 1.0)
    return cv2.GaussianBlur(mask.astype(np.float32), (5, 5), 1.0)


def apply_sky_gate(orig_srgb: np.ndarray, edit_srgb: np.ndarray, depth: np.ndarray, meta: Dict) -> np.ndarray:
    """Restricts far-plane sky edits to smooth atmospheric gradients only."""
    lin_z = linearize_depth_revz(
        depth,
        float(meta.get("near_z", 0.05)),
        float(meta.get("far_z", 10000.0)),
        bool(meta.get("depth_inverted", True)),
    )
    sky_raw = np.where(depth <= 1e-5, 1.0, np.clip((lin_z - 1500.0) / 3500.0, 0.0, 1.0)).astype(np.float32)
    sky_mask = cv2.GaussianBlur(sky_raw, (7, 7), 1.5)[..., None]
    delta_sky = np.clip(cv2.GaussianBlur((edit_srgb - orig_srgb).astype(np.float32), (0, 0), 35.0), -0.06, 0.10)
    return (edit_srgb * (1.0 - sky_mask) + np.clip(orig_srgb + delta_sky, 0.0, 1.0) * sky_mask).astype(np.float32)


def build_short_prompt(scene_kind: str) -> str:
    """Concise material/lighting-only prompts (39-41 CLIP tokens, strictly <= 72)."""
    if scene_kind == "vehicle":
        return (
            "photorealistic daylight cinema, ARRI Alexa 35, automotive clearcoat Fresnel reflections, "
            "clean denoised road texture, soft contact shadows, preserve exact geometry and text, zero added objects"
        )
    if scene_kind == "signage":
        return (
            "photorealistic daylight cinema, ARRI Alexa 35, crisp existing signs and vegetation, "
            "natural sky gradient and metallic reflections, clean denoised surfaces, preserve exact geometry, zero added objects"
        )
    return (
        "photorealistic daylight cinema, ARRI Alexa 35, natural skin pores and SSS, crisp dark fabric weave, "
        "clean denoised background, preserve exact face identity and colors, zero added objects"
    )


def apply_protections(
    orig_srgb: np.ndarray,
    edit_srgb: np.ndarray,
    orig_hdr: np.ndarray,
    exposure: float,
    depth: np.ndarray,
    meta: Dict,
    face_app: Optional[object] = None,
    specular_hdr_thresh: float = 2.5,
    arcface_floor: float = 0.89,
) -> Tuple[np.ndarray, Optional[float]]:
    out = apply_sky_gate(orig_srgb, edit_srgb.copy(), depth, meta)
    tmask = text_highfreq_mask(orig_srgb)[..., None] * 0.55
    out = out * (1.0 - tmask) + orig_srgb * tmask

    luma_hdr = (0.2126 * orig_hdr[..., 0] + 0.7152 * orig_hdr[..., 1] + 0.0722 * orig_hdr[..., 2]) * float(exposure)
    spec_mask = np.clip((luma_hdr - specular_hdr_thresh) / 2.5, 0.0, 1.0)[..., None] * 0.75
    out = out * (1.0 - spec_mask) + orig_srgb * spec_mask

    arc_sim = None
    if face_app is not None:
        orig_bgr = (np.clip(orig_srgb, 0.0, 1.0) * 255.0).astype(np.uint8)[..., ::-1]
        edit_bgr = (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)[..., ::-1]
        faces_o = face_app.get(orig_bgr)
        faces_e = face_app.get(edit_bgr)
        if faces_o and faces_e:
            fo = max(faces_o, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            fe = max(faces_e, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            arc_sim = float(np.dot(fo.normed_embedding, fe.normed_embedding))
            if arc_sim < arcface_floor:
                h, w = orig_srgb.shape[:2]
                x1, y1, x2, y2 = [int(v) for v in fo.bbox]
                pad = int(0.12 * max(x2 - x1, y2 - y1))
                x1, y1, x2, y2 = max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)
                blend = float(np.clip((arcface_floor - arc_sim) * 3.2 + 0.35, 0.35, 0.82))
                fmask = np.zeros((h, w), dtype=np.float32)
                fmask[y1:y2, x1:x2] = blend
                fmask = cv2.GaussianBlur(fmask, (21, 21), 6.0)[..., None]
                out = out * (1.0 - fmask) + orig_srgb * fmask
    return np.clip(out, 0.0, 1.0).astype(np.float32), arc_sim


def propagate_residuals_mv(
    frames: List[Dict],
    orig_srgb_list: List[np.ndarray],
    kf_indices: List[int],
    kf_edits_srgb: Dict[int, np.ndarray],
    temporal_ema: float = 0.0,
) -> List[np.ndarray]:
    """Bidirectional motion-vector residual propagation with disocclusion gating."""
    n = len(frames)
    kf_sorted = sorted(kf_indices)
    kf_deltas = {i: (kf_edits_srgb[i] - orig_srgb_list[i]).astype(np.float32) for i in kf_sorted}

    fwd: List[Optional[np.ndarray]] = [None] * n
    fwd[kf_sorted[0]] = kf_deltas[kf_sorted[0]]
    for i in range(kf_sorted[0] + 1, n):
        if i in kf_deltas:
            fwd[i] = kf_deltas[i]
        else:
            prev_w = warp_by_mv(fwd[i - 1], frames[i]["mv"])
            valid = compute_disocclusion_mask(frames[i]["depth"], frames[i - 1]["depth"], frames[i]["mv"])[..., None]
            fwd[i] = prev_w * valid

    bwd: List[Optional[np.ndarray]] = [None] * n
    bwd[kf_sorted[-1]] = kf_deltas[kf_sorted[-1]]
    for i in range(kf_sorted[-1] - 1, -1, -1):
        if i in kf_deltas:
            bwd[i] = kf_deltas[i]
        else:
            next_w = warp_by_mv(bwd[i + 1], -frames[i + 1]["mv"])
            valid = compute_disocclusion_mask(frames[i]["depth"], frames[i + 1]["depth"], -frames[i + 1]["mv"])[..., None]
            bwd[i] = next_w * valid

    deltas = []
    for i in range(n):
        if i in kf_deltas:
            d = kf_deltas[i]
        else:
            k_prev = max([k for k in kf_sorted if k < i], default=kf_sorted[0])
            k_next = min([k for k in kf_sorted if k > i], default=kf_sorted[-1])
            w_next = float(i - k_prev) / float(max(k_next - k_prev, 1))
            d = (1.0 - w_next) * fwd[i] + w_next * bwd[i]
        deltas.append(d)

    if temporal_ema > 0.0:
        smoothed = [deltas[0]]
        for i in range(1, n):
            prev_w = warp_by_mv(smoothed[i - 1], frames[i]["mv"])
            valid = compute_disocclusion_mask(frames[i]["depth"], frames[i - 1]["depth"], frames[i]["mv"])[..., None]
            alpha = temporal_ema * valid
            smoothed.append((1.0 - alpha) * deltas[i] + alpha * prev_w)
        deltas = smoothed

    return [np.clip(orig_srgb_list[i] + deltas[i], 0.0, 1.0).astype(np.float32) for i in range(n)]


def fuse_hybrid_targets(
    frames: List[Dict],
    orig_list: List[np.ndarray],
    teacher_a_list: List[np.ndarray],
    teacher_b_list: List[np.ndarray],
    exposure: float,
    face_app: Optional[object] = None,
    consensus_ema: float = 0.38,
) -> Tuple[List[np.ndarray], List[float]]:
    """
    Adaptive material fusion + bidirectional temporal residual consensus:
    - Favors Teacher A (FLUX) in deep shadows and specular highlights (preserves contrast/clearcoat).
    - Favors Teacher B (RealVisXL) in high-frequency stochastic dither regions.
    """
    fused_raw: List[np.ndarray] = []
    arc_sims: List[float] = []
    for i, frame in enumerate(frames):
        o, a, b = orig_list[i], teacher_a_list[i], teacher_b_list[i]
        luma_o = 0.2126 * o[..., 0] + 0.7152 * o[..., 1] + 0.0722 * o[..., 2]
        noise_hf = uniform_filter(np.abs(luma_o - cv2.GaussianBlur(luma_o, (0, 0), 1.2)), size=7)
        dither_w = np.clip((noise_hf - 0.018) / 0.045, 0.0, 1.0)
        dark_keep_a = np.clip((0.16 - luma_o) / 0.12, 0.0, 1.0)
        hi_keep_a = np.clip((luma_o - 0.55) / 0.35, 0.0, 1.0) * 0.18
        w_b = np.clip(0.32 + 0.42 * dither_w - 0.36 * dark_keep_a - hi_keep_a, 0.10, 0.72)[..., None]

        mix = (1.0 - w_b) * a + w_b * b
        if i % 4 == 0 or i == len(frames) - 1:
            mix, sim = apply_protections(o, mix, frame["color"], exposure, frame["depth"], frame["meta"], face_app)
            if sim is not None:
                arc_sims.append(sim)
        else:
            mix = apply_sky_gate(o, mix, frame["depth"], frame["meta"])
        fused_raw.append(np.clip(mix, 0.0, 1.0).astype(np.float32))

    deltas = [fused_raw[i] - orig_list[i] for i in range(len(frames))]
    fwd = [deltas[0]]
    for i in range(1, len(frames)):
        pw = warp_by_mv(fwd[i - 1], frames[i]["mv"])
        v = compute_disocclusion_mask(frames[i]["depth"], frames[i - 1]["depth"], frames[i]["mv"])[..., None]
        a_t = consensus_ema * v
        fwd.append((1.0 - a_t) * deltas[i] + a_t * pw)

    bwd: List[Optional[np.ndarray]] = [None] * len(frames)
    bwd[-1] = deltas[-1]
    for i in range(len(frames) - 2, -1, -1):
        nw = warp_by_mv(bwd[i + 1], -frames[i + 1]["mv"])
        v = compute_disocclusion_mask(frames[i]["depth"], frames[i + 1]["depth"], -frames[i + 1]["mv"])[..., None]
        a_t = consensus_ema * v
        bwd[i] = (1.0 - a_t) * deltas[i] + a_t * nw

    out = [np.clip(orig_list[i] + 0.5 * (fwd[i] + bwd[i]), 0.0, 1.0).astype(np.float32) for i in range(len(frames))]
    return out, arc_sims


def call_teacher_a_safe(pipe: object, img_pil: Image.Image, prompt: str, generator: object) -> Image.Image:
    """
    Signature-adaptive invocation supporting both img2img (`strength`) and reference-edit
    (`Flux2KleinPipeline`, no `strength`) pipelines cleanly.
    """
    sig = set(inspect.signature(pipe.__call__).parameters.keys())  # type: ignore[attr-defined]
    kwargs: Dict[str, object] = {
        "prompt": prompt,
        "image": img_pil,
        "num_inference_steps": 4,
        "guidance_scale": 1.0,
        "generator": generator,
    }
    if "strength" in sig:
        kwargs["strength"] = 0.38
    else:
        if "height" in sig:
            kwargs["height"] = img_pil.height
        if "width" in sig:
            kwargs["width"] = img_pil.width
    return pipe(**kwargs).images[0]  # type: ignore[operator]


def enable_vae_tiling_safe(pipe: object) -> None:
    """Compatibility helper across diffusers versions where enable_vae_tiling moved to pipe.vae."""
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()  # type: ignore[attr-defined]
    elif hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):  # type: ignore[attr-defined]
        pipe.vae.enable_tiling()  # type: ignore[attr-defined]
