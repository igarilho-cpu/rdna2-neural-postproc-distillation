"""
Reproducibly generates the 3 publication-style technical benchmark plots from
`benchmarks/metrics_phase1b_sanitized.json` into `benchmarks/plots/`.
"""
from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS_PATH = os.path.join(ROOT, "benchmarks", "metrics_phase1b_sanitized.json")
PLOTS_DIR = os.path.join(ROOT, "benchmarks", "plots")

plt.rcParams.update(
    {
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.8,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#cbd5e1",
    }
)


def plot_training_loss_and_plateau(data: dict) -> str:
    curves = data["training_curves"]
    ep_p = [r["epoch"] for r in curves["s4_passive"]]
    loss_p = [r["loss"] for r in curves["s4_passive"]]
    gap_p = [r["holdout_gap_closed_pct"] for r in curves["s4_passive"]]
    d_p = [r["mean_abs_delta"] for r in curves["s4_passive"]]

    ep_h = [r["epoch"] for r in curves["s4_refiner_halfres"]]
    loss_h = [r["loss"] for r in curves["s4_refiner_halfres"]]
    gap_h = [r["holdout_gap_closed_pct"] for r in curves["s4_refiner_halfres"]]
    d_h = [r["mean_abs_delta"] for r in curves["s4_refiner_halfres"]]
    w_temp = [r["w_temp"] for r in curves["s4_refiner_halfres"]]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)
    fig.suptitle(
        "Phase 1B Student Distillation Dynamics — Loss Rebound & Near-Identity Plateau (2,400 Steps, A100-40GB)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Left: Total loss vs temporal weight ramp
    ax = axes[0]
    ax.axvspan(21, 60, color="#fee2e2", alpha=0.45, label="Temporal loss ramp (w_temp > 0)")
    ax.plot(ep_p, loss_p, marker="o", linewidth=2.3, color="#2563eb", label="s4_passive (1.386M params)")
    ax.plot(ep_h, loss_h, marker="s", linewidth=2.3, color="#d97706", label="s4_refiner_halfres (1.395M params)")
    ax.annotate("ep=30 min\n0.049", xy=(30, loss_h[2]), xytext=(41.0, 0.0448),
                arrowprops=dict(arrowstyle="->", color="#92400e", lw=1.2), fontsize=9, fontweight="bold", color="#92400e")
    ax.annotate("ep=60 rebound\n0.063 (w_temp=0.20)", xy=(60, loss_h[-1]), xytext=(35.5, 0.0660),
                arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.2), fontsize=8.8, fontweight="bold", color="#991b1b")
    ax.set_xlabel("Epoch (40 unrolled 4-frame sequences / epoch)")
    ax.set_ylabel("Composite Training Loss (FP32)")
    ax.set_title("Total Loss vs. Temporal Loss Curriculum")
    ax.set_xlim(8, 63)
    ax.set_ylim(0.042, 0.0705)
    ax.set_xticks(ep_p)
    ax.legend(loc="lower left", fontsize=8.3)

    ax_t = ax.twinx()
    ax_t.plot(ep_h, w_temp, linestyle=":", linewidth=1.7, color="#dc2626", label="w_temp weight")
    ax_t.set_ylabel("w_temp Coefficient", color="#dc2626")
    ax_t.tick_params(axis="y", labelcolor="#dc2626")
    ax_t.set_ylim(-0.02, 0.26)
    ax_t.grid(False)

    # Right: Holdout gap closed (%) and residual magnitude
    ax2 = axes[1]
    ax2.axhline(40.0, color="#16a34a", linestyle="--", linewidth=1.8, label="Pass gate: 40% gap closed")
    ax2.axhline(0.0, color="#64748b", linestyle="-", linewidth=0.9)
    ax2.plot(ep_p, gap_p, marker="o", linewidth=2.2, color="#2563eb", label="s4_passive holdout gap (%)")
    ax2.plot(ep_h, gap_h, marker="s", linewidth=2.2, color="#d97706", label="s4_refiner_halfres holdout gap (%)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Holdout Perceptual Gap Closed (%)")
    ax2.set_title("Holdout Gap Closed vs. Mean |delta| (Identity Collapse)")
    ax2.set_xlim(8, 63)
    ax2.set_ylim(-5, 47)
    ax2.set_xticks(ep_p)
    ax2.text(34, 41.2, "Gate >= 40% (NOT met)", color="#15803d", fontsize=9, fontweight="bold", ha="center")
    ax2.text(36, 12.2, "Observed plateau: -0.25% to +0.77%\nmean|delta| <= 0.0099 (~2.5 / 255)",
             color="#334155", fontsize=8.8, ha="center",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#f1f5f9", edgecolor="#94a3b8"))

    ax2_r = ax2.twinx()
    ax2_r.plot(ep_p, d_p, linestyle="--", linewidth=1.5, color="#0284c7", alpha=0.85, label="s4_passive mean|delta|")
    ax2_r.plot(ep_h, d_h, linestyle="--", linewidth=1.5, color="#b45309", alpha=0.85, label="s4_refiner_halfres mean|delta|")
    ax2_r.set_ylabel("Mean Absolute Residual |delta| (sRGB [0,1])", color="#475569")
    ax2_r.set_ylim(0.0, 0.045)
    ax2_r.grid(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="center left", bbox_to_anchor=(0.01, 0.62), fontsize=8.2)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(PLOTS_DIR, "training_loss_and_plateau.png")
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_teacher_temporal_stability(data: dict) -> str:
    scene_order = [
        "scene_01_daylight_vehicle",
        "scene_02_daylight_character",
        "scene_06_closeup_skin",
        "scene_08_sky_signage",
        "scene_05_high_contrast_shadow",
        "scene_07_high_velocity_motion",
    ]
    short_labels = [
        "scene_01\nvehicle\n[TRAIN]",
        "scene_02\ncharacter\n[TRAIN]",
        "scene_06\ncloseup\n[TRAIN]",
        "scene_08\nsky/sign\n[TRAIN]",
        "scene_05\nshadow\n[HOLDOUT]",
        "scene_07\nhigh-vel\n[HOLDOUT]",
    ]
    wl1 = [data["scenes"][s]["hybrid_teacher"]["warped_l1_ratio"] for s in scene_order]
    lpips_v = [data["scenes"][s]["hybrid_teacher"]["lpips_vs_orig"] for s in scene_order]
    colors = ["#0284c7"] * 4 + ["#7c3aed"] * 2

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180, gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.suptitle(
        "Hybrid Teacher (FLUX.2-klein-4B + RealVisXL_V5.0 Depth + Sky Gate) — Stability & Identity",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    ax = axes[0]
    x = np.arange(len(scene_order))
    bars = ax.bar(x, wl1, width=0.62, color=colors, edgecolor="#1e293b", linewidth=0.7)
    ax.axhline(1.15, color="#16a34a", linestyle="--", linewidth=1.8, label="Stability gate <= 1.15")
    ax.axhline(1.00, color="#64748b", linestyle=":", linewidth=1.1, label="Source frame baseline (1.00)")
    for b, val, lp in zip(bars, wl1, lpips_v):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.008, f"{val:.3f}\n(LPIPS {lp:.3f})", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.4)
    ax.set_ylim(0.95, 1.21)
    ax.set_ylabel("Warped L1 Ratio vs. Source (lower = stabler)")
    ax.set_title("Temporal Stability Across All 6 Scenes (ALL PASS <= 1.15)")
    ax.legend(loc="upper right", fontsize=8.6)

    # Right: ArcFace identity preservation benchmarks
    ax2 = axes[1]
    id_labels = [
        "Teacher A\n(Phase 1A\nrun2)",
        "Teacher B\n(Phase 1A\nrun2)",
        "Hybrid v5\n(scene_02\npilot)",
        "Hybrid v5\n(scene_08\nofficial)",
    ]
    arc_mean = [
        data["teacher_models"]["phase1a_run2_reference"]["scene_02_daylight_character"]["teacher_a_arcface_mean"],
        data["teacher_models"]["phase1a_run2_reference"]["scene_02_daylight_character"]["teacher_b_arcface_mean"],
        data["teacher_models"]["pilot_character_arcface_hybrid"]["arcface_mean"],
        data["scenes"]["scene_08_sky_signage"]["hybrid_teacher"]["arcface_mean"],
    ]
    arc_min = [0.9294, 0.9200, data["teacher_models"]["pilot_character_arcface_hybrid"]["arcface_min"], data["scenes"]["scene_08_sky_signage"]["hybrid_teacher"]["arcface_min"]]

    x2 = np.arange(len(id_labels))
    w = 0.36
    b1 = ax2.bar(x2 - w / 2, arc_min, width=w, color="#0ea5e9", edgecolor="#0f172a", linewidth=0.6, label="ArcFace min")
    b2 = ax2.bar(x2 + w / 2, arc_mean, width=w, color="#16a34a", edgecolor="#0f172a", linewidth=0.6, label="ArcFace mean")
    ax2.axhline(0.88, color="#dc2626", linestyle="--", linewidth=1.7, label="Identity gate >= 0.88")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(id_labels, fontsize=8.4)
    ax2.set_ylim(0.82, 1.03)
    ax2.set_ylabel("Cosine Similarity (ArcFace)")
    ax2.set_title("Facial Identity Preservation (PASS >= 0.88)")
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(PLOTS_DIR, "teacher_temporal_stability.png")
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_hardware_budget_ab(data: dict) -> str:
    p = data["student_architecture_audit"]["s4_passive"]
    h = data["student_architecture_audit"]["s4_refiner_halfres"]
    variants = ["s4_passive\n(bilinear S4 head)", "s4_refiner_halfres\n(2x3x3 C=24 @ 540p)"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7), dpi=180)
    fig.suptitle(
        "Student Architecture A/B Hardware Budget — 1080p Target on 8 GB AMD RDNA 2 (RX 6650 XT)",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )

    x = np.arange(2)
    cols = ["#2563eb", "#f59e0b"]

    # Panel 1: Parameters (M)
    ax = axes[0]
    vals = [p["params"] / 1e6, h["params"] / 1e6]
    bars = ax.bar(x, vals, width=0.52, color=cols, edgecolor="#1e293b", linewidth=0.7)
    ax.axhline(1.48, color="#dc2626", linestyle="--", linewidth=1.4, label="Max assert: 1.48M")
    ax.axhline(1.10, color="#64748b", linestyle=":", linewidth=1.2, label="Min assert: 1.10M")
    for b, v, raw in zip(bars, vals, [p["params"], h["params"]]):
        ax.text(b.get_x() + b.get_width() / 2, v * 0.56, f"{raw:,}\n({v:.3f}M)", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#ffffff")
    ax.set_xticks(x)
    ax.set_xticklabels(variants, fontsize=8.5)
    ax.set_ylim(0, 1.80)
    ax.set_ylabel("Parameters (Millions)")
    ax.set_title("Model Capacity")
    ax.legend(loc="upper center", fontsize=8.2)

    # Panel 2: Estimated HLSL INT8 Runtime VRAM vs 250 MiB cap
    ax = axes[1]
    vals = [p["est_runtime_vram_hlsl_int8_mib"], h["est_runtime_vram_hlsl_int8_mib"]]
    bars = ax.bar(x, vals, width=0.52, color=cols, edgecolor="#1e293b", linewidth=0.7)
    ax.axhline(250.0, color="#dc2626", linestyle="--", linewidth=1.8, label="Hard VRAM cap: 250 MiB")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 5.0, f"{v:.2f} MiB\n({v/250*100:.1f}% of cap)", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(variants, fontsize=8.5)
    ax.set_ylim(0, 290)
    ax.set_ylabel("Estimated Runtime VRAM (MiB)")
    ax.set_title("HLSL INT8 (DP4a) VRAM Budget")
    ax.legend(loc="upper right", fontsize=8.3)

    # Panel 3: GMACs @ 1080p + ONNX parity
    ax = axes[2]
    vals = [p["gmacs_1080p"], h["gmacs_1080p"]]
    bars = ax.bar(x, vals, width=0.52, color=cols, edgecolor="#1e293b", linewidth=0.7)
    for b, v, err, dr in zip(bars, vals, [p["onnx_max_abs_err"], h["onnx_max_abs_err"]], [p["rollout_64f_drift_pct"], h["rollout_64f_drift_pct"]]):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.4,
            f"{v:.2f} GMACs\nONNX err {err:.1e}\ndrift 64f {dr:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(variants, fontsize=8.5)
    ax.set_ylim(0, 21.0)
    ax.set_ylabel("Compute per Frame (GMACs @ 1080p)")
    ax.set_title("Compute Cost & Export Parity")

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = os.path.join(PLOTS_DIR, "hardware_budget_ab.png")
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> int:
    os.makedirs(PLOTS_DIR, exist_ok=True)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    outputs = [
        plot_training_loss_and_plateau(data),
        plot_teacher_temporal_stability(data),
        plot_hardware_budget_ab(data),
    ]
    for p in outputs:
        print(f"[PLOT OK] {p} ({os.path.getsize(p)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
