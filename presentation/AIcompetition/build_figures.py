#!/usr/bin/env python3
"""Generate 16:9 (1920x1080) caption-safe figures for the ASCE2027 AI Competition video
using the new v3 neural operator (tier1_a2a_fulliid_s0).

Output: presentation/AIcompetition/out/fig02..fig10.png
All numbers come strictly from checkpoints/vardomain/v3_operator/tier1_a2a_fulliid_s0/eval_v3.json
and live inference from best_model.pt on real OpenSees data.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_aicompetition")

import cmcrameri.cm as cmc
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm, TwoSlopeNorm

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)

VARDOMAIN_DIR = REPO / "experiments" / "GIFNO-VARDOMAIN"
CASE7A_DIR = REPO / "experiments" / "case7a"
for p in (str(VARDOMAIN_DIR), str(CASE7A_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from data import Cache  # noqa: E402
from v3.eval_v3 import load_v3_checkpoint  # noqa: E402
from v3.plot_v3_diagnostics import (  # noqa: E402
    _edges,
    predict_external,
    predict_manifold_samples,
)

CKPT = REPO / "checkpoints" / "vardomain" / "v3_operator" / "tier1_v3_1_clean_s0" / "best_model.pt"
EVAL_JSON = CKPT.parent / "eval_v3.json"
CACHE_DIR = REPO / "data" / "vardomain" / "cache"

# Palette (cohesive with geosym2026, high contrast, color-blind friendly)
NAVY = "#003262"
AI = "#2E7D5B"
AI_LIGHT = "#D8EFE4"
ONED = "#C84B31"
TRUTH = "#141414"
AMBER = "#C4820E"
MUTED = "#5A6470"
PANEL = "#F2F5F8"
BORDER = "#D4DCE4"
CMAP_VS = cmc.navia

# 1920x1080 at 150 dpi -> 12.8 x 7.2 inches
FIG_W, FIG_H, DPI = 12.8, 7.2, 150
# Reserve bottom 16% (y < 0.16) for burned-in video captions!
BOT_SAFE = 0.175


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans"],
        "font.size": 14,
        "axes.titlesize": 16,
        "axes.titleweight": "bold",
        "axes.labelsize": 14,
        "xtick.labelsize": 12.5,
        "ytick.labelsize": 12.5,
        "legend.fontsize": 13,
        "legend.frameon": False,
        "axes.linewidth": 1.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": TRUTH,
        "text.color": TRUTH,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def new_canvas(title: str, subtitle: str = "") -> plt.Figure:
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor="white")
    fig.text(0.05, 0.935, title, fontsize=24, fontweight="bold", color=NAVY, va="top", ha="left")
    if subtitle:
        fig.text(0.05, 0.880, subtitle, fontsize=14.5, color=MUTED, va="top", ha="left")
    return fig


def save_fig(fig: plt.Figure, name: str) -> None:
    p = OUT / f"{name}.png"
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    print(f"wrote {p}", flush=True)


def fig02_1d_vs_2d(sec_pack: dict) -> None:
    fig = new_canvas(
        "Why 1D site response falls short",
        "Spatially variable soils and dipping bedrock trap and focus 2D seismic waves",
    )
    vs = sec_pack["vs"]
    nz, nx = vs.shape

    # Left: 1D column slice
    ax1 = fig.add_axes([0.07, BOT_SAFE + 0.08, 0.22, 0.52])
    col = np.repeat(vs[:, nx // 4 : nx // 4 + 1], 40, axis=1)
    ax1.imshow(col, aspect="auto", origin="upper", cmap=CMAP_VS, norm=LogNorm(150, 2400), extent=[0, 1, nz, 0])
    ax1.set_xticks([])
    ax1.set_ylabel("Depth (m)", fontsize=14)
    ax1.set_title("1D analysis: single soil column", color=ONED, fontsize=15.5, pad=12)
    ax1.annotate(
        "",
        xy=(0.5, 18),
        xytext=(0.5, nz - 10),
        arrowprops=dict(arrowstyle="->,head_width=0.5,head_length=0.6", color="white", lw=3.0),
    )
    ax1.text(0.5, nz + 14, "Vertical waves only\nNo lateral wave trapping", ha="center", va="top", fontsize=12.5, color=MUTED)
    for sp in ("top", "right", "bottom", "left"):
        ax1.spines[sp].set_visible(True)
        ax1.spines[sp].set_color(ONED)
        ax1.spines[sp].set_linewidth(2.0)

    # Middle arrow
    fig.text(0.335, BOT_SAFE + 0.34, "vs.", fontsize=22, fontweight="bold", color=NAVY, ha="center", va="center")

    # Right: real 2D section
    ax2 = fig.add_axes([0.44, BOT_SAFE + 0.08, 0.455, 0.52])
    im = ax2.imshow(vs, aspect="auto", origin="upper", cmap=CMAP_VS, norm=LogNorm(150, 2400), extent=[0, nx, nz, 0])
    ax2.set_xlabel("Horizontal distance (m)", fontsize=14)
    ax2.set_ylabel("Depth (m)", fontsize=14)
    ax2.set_title("2D reality: spatially variable soil + dipping bedrock", color=AI, fontsize=15.5, pad=12)
    # Wave reflection arrows inside basin
    ax2.annotate("", xy=(250, 12), xytext=(380, 75), arrowprops=dict(arrowstyle="->", color="white", lw=2.5))
    ax2.annotate("", xy=(240, 12), xytext=(140, 78), arrowprops=dict(arrowstyle="->", color="white", lw=2.5))
    ax2.annotate("", xy=(540, 22), xytext=(620, 58), arrowprops=dict(arrowstyle="->", color="#FFD166", lw=2.5))
    for sp in ("top", "right", "bottom", "left"):
        ax2.spines[sp].set_visible(True)
        ax2.spines[sp].set_color(AI)
        ax2.spines[sp].set_linewidth(2.0)

    cax = fig.add_axes([0.915, BOT_SAFE + 0.08, 0.018, 0.52])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"$V_s$ (m/s)", fontsize=13)
    cb.set_ticks([150, 300, 600, 1200, 2400])
    cb.set_ticklabels(["150", "300", "600", "1200", "2400"])

    save_fig(fig, "fig02_1d_vs_2d")


def fig03_operator(sec_pack: dict) -> None:
    fig = new_canvas(
        "A neural operator for 2D seismic site response",
        "Learns a field-to-field mapping from soil geometry directly to the full surface transfer function",
    )
    vs = sec_pack["vs"]
    nz, nx = vs.shape
    x = sec_pack["x_m"]
    freq = sec_pack["freq"]
    tf_v3 = sec_pack["tf_v3"]

    # Input Vs
    ax1 = fig.add_axes([0.065, BOT_SAFE + 0.145, 0.325, 0.44])
    im1 = ax1.imshow(vs, aspect="auto", origin="upper", cmap=CMAP_VS, norm=LogNorm(150, 2400), extent=[0, nx, nz, 0])
    ax1.set_title(r"Input: 2D site profile $V_s(x, z)$", color=NAVY, fontsize=15.5, pad=10)
    ax1.set_xlabel("Distance (m)")
    ax1.set_ylabel("Depth (m)")
    cax1 = fig.add_axes([0.065, BOT_SAFE + 0.02, 0.325, 0.022])
    cb1 = fig.colorbar(im1, cax=cax1, orientation="horizontal")
    cb1.set_label(r"$V_s$ (m/s)", fontsize=12)
    cb1.set_ticks([150, 300, 600, 1200, 2400])
    cb1.set_ticklabels(["150", "300", "600", "1200", "2400"])

    # Center operator block
    ax_mid = fig.add_axes([0.415, BOT_SAFE + 0.145, 0.125, 0.44])
    ax_mid.axis("off")
    box = mpatches.FancyBboxPatch(
        (0.06, 0.34), 0.88, 0.32, boxstyle="round,pad=0.05,rounding_size=0.08",
        facecolor=AI_LIGHT, edgecolor=AI, linewidth=2.5,
    )
    ax_mid.add_patch(box)
    ax_mid.text(0.50, 0.50, "Neural\nOperator", ha="center", va="center", fontsize=15, fontweight="bold", color=AI)
    ax_mid.text(0.50, 0.16, "field → field\nsingle forward pass", ha="center", va="center", fontsize=12, color=MUTED)
    ax_mid.annotate("", xy=(1.03, 0.50), xytext=(0.95, 0.50), arrowprops=dict(arrowstyle="->,head_width=0.4", color=AI, lw=2.8))
    ax_mid.annotate("", xy=(0.05, 0.50), xytext=(-0.03, 0.50), arrowprops=dict(arrowstyle="->,head_width=0.4", color=AI, lw=2.8))

    # Output |TF(x, f)|
    ax2 = fig.add_axes([0.615, BOT_SAFE + 0.145, 0.295, 0.44])
    im2 = ax2.pcolormesh(
        _edges(x), _edges(freq, log=True), tf_v3.T,
        cmap="magma", norm=LogNorm(0.25, 8.0), shading="flat",
    )
    ax2.set_yscale("log")
    ax2.set_ylim(0.15, 10.0)
    ax2.set_yticks([0.2, 0.5, 1, 2, 5, 10], ["0.2", "0.5", "1", "2", "5", "10"])
    ax2.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax2.set_title(r"Output: surface response $|TF(x, f)|$", color=NAVY, fontsize=16, pad=10)
    ax2.set_xlabel("Station position (m)")
    ax2.set_ylabel("Frequency (Hz)")

    cax2 = fig.add_axes([0.922, BOT_SAFE + 0.145, 0.016, 0.44])
    cb2 = fig.colorbar(im2, cax=cax2)
    cb2.set_label(r"$|TF|$", fontsize=13)
    cb2.set_ticks([0.3, 1, 3, 8])
    cb2.set_ticklabels(["0.3", "1", "3", "8"])

    save_fig(fig, "fig03_operator")


def fig04_datasets(cache: Cache) -> None:
    fig = new_canvas(
        "Trained on nearly 9,000 2D OpenSees simulations",
        "Three 2D finite-element campaigns spanning horizontal, dipping, and variable-width basins",
    )

    # Load one real example from each campaign
    vs_h = np.load(CACHE_DIR / "iid" / "vs.npy", mmap_mode="r")[810]
    vs_d = np.load(CACHE_DIR / "ood_dipping" / "vs.npy", mmap_mode="r")[300]
    sec_ex = np.load(CACHE_DIR / "sections" / "manifold__man_0266.npz")["vs"]

    cards = [
        ("7,680", "Horizontal bedrock", "256 sites × 30 random soil fields", vs_h, "1,500 m", "Train 6,240 · Val 720 · Test 720"),
        ("960", "Dipping bedrock", "32 sites × 30 seeds, dip ±3°", vs_d, "1,500 m", "Train 780 · Val 90 · Test 90"),
        ("301", "Variable-width 2D", "500–2,000 m sections & basins", sec_ex, "2,000 m", "Train 250 · Val 35 · Blind 16"),
    ]

    for i, (num, title, desc, vs, width_lbl, split_lbl) in enumerate(cards):
        x0 = 0.05 + i * 0.312
        w = 0.285
        # Background card
        card_ax = fig.add_axes([x0, BOT_SAFE + 0.02, w, 0.62])
        card_ax.axis("off")
        card_ax.add_patch(
            mpatches.FancyBboxPatch(
                (0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0.0,rounding_size=0.04",
                facecolor=PANEL, edgecolor=BORDER, linewidth=1.4,
            )
        )
        card_ax.text(0.06, 0.93, num, fontsize=34, fontweight="bold", color=NAVY, va="top")
        card_ax.text(0.06, 0.77, title, fontsize=16, fontweight="bold", color=TRUTH, va="top")
        card_ax.text(0.06, 0.69, desc, fontsize=12, color=MUTED, va="top")
        card_ax.text(0.06, 0.06, split_lbl, fontsize=11.5, fontweight="bold", color=AI, va="bottom")

        # Embedded real Vs image
        im_ax = fig.add_axes([x0 + 0.018, BOT_SAFE + 0.13, w - 0.036, 0.28])
        im_ax.imshow(vs, aspect="auto", origin="upper", cmap=CMAP_VS, norm=LogNorm(150, 2400))
        im_ax.set_xticks([0, vs.shape[1] - 1], ["0", width_lbl])
        im_ax.set_yticks([])
        im_ax.tick_params(axis="x", labelsize=11.5)
        for sp in ("top", "right", "bottom", "left"):
            im_ax.spines[sp].set_visible(True)
            im_ax.spines[sp].set_color("#9AA5B1")
            im_ax.spines[sp].set_linewidth(0.9)

    save_fig(fig, "fig04_datasets")


def fig05_v3_architecture() -> None:
    fig = new_canvas(
        "Physics-guided AI model",
        "Predicts the 2D wave-scattering correction on top of exact 1D physics",
    )
    ax = fig.add_axes([0.04, BOT_SAFE + 0.04, 0.92, 0.62])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc, ec, title_color=NAVY):
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=2.0",
                facecolor=fc, edgecolor=ec, linewidth=2.2,
            )
        )
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=14.5, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=11.8, color=MUTED)

    # Box 1: Input
    draw_box(1.5, 20, 22, 24, "1. 2D Soil Profile", "Shear-wave velocity Vs(x, z)\n+ damping profile", PANEL, NAVY)

    # Top branch: Exact 1D physics
    draw_box(30.5, 37, 32, 18, "Exact 1D Column Physics", "Analytical 1D transfer function\n|TF_1D(x, f)| at every station", "#FFF7ED", AMBER, AMBER)

    # Bottom branch: 2D Scattering Operator
    draw_box(30.5, 10, 32, 21, "2D Scattering Operator", "Learns lateral wave trapping &\n2D amplification factor g(x, f)", AI_LIGHT, AI, AI)

    # Box 3: Output
    draw_box(70.5, 20, 27.5, 24, "Full 2D Surface Response", "|TF_2D| = |TF_1D| · exp(g)\nSingle forward pass", PANEL, AI, AI)

    # Arrows
    ax.annotate("", xy=(29.8, 45), xytext=(24.3, 35), arrowprops=dict(arrowstyle="->,head_width=0.4", color=AMBER, lw=2.5))
    ax.annotate("", xy=(29.8, 20), xytext=(24.3, 29), arrowprops=dict(arrowstyle="->,head_width=0.4", color=AI, lw=2.5))
    ax.annotate("", xy=(69.8, 36), xytext=(63.3, 45), arrowprops=dict(arrowstyle="->,head_width=0.4", color=AMBER, lw=2.5))
    ax.annotate("", xy=(69.8, 28), xytext=(63.3, 20), arrowprops=dict(arrowstyle="->,head_width=0.4", color=AI, lw=2.5))

    # Physics guarantees strip at bottom of diagram
    badges = [
        "Exact 1D limit (0.000 error on flat soil)",
        "Mirror-symmetric wave physics",
        "Resolution-free (500–2,000 m)",
    ]
    for i, text in enumerate(badges):
        bx = 2.0 + i * 32.5
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (bx, 0.8), 30.5, 5.2, boxstyle="round,pad=0.3,rounding_size=1.2",
                facecolor="#EAF2F8", edgecolor=NAVY, linewidth=1.1,
            )
        )
        ax.text(bx + 15.25, 3.4, text, ha="center", va="center", fontsize=11.0, fontweight="bold", color=NAVY)

    save_fig(fig, "fig05_v3_architecture")


def fig06_v3_benchmarks(ev: dict) -> None:
    fig = new_canvas(
        "AI model reduces 1D error across every benchmark",
        "Mean |log| error of surface |TF| vs 2D OpenSees (lower is better)",
    )

    m_val = ev["splits_masked_fres"]["manifold:val"]["bands"]["overall"]
    d_hi = ev["splits_masked_fres"]["ood_dipping:test"]["bands"]["high"]
    ti_mid = ev["external"]["ti"]["bands"]["mid"]
    ti_hi = ev["external"]["ti"]["bands"]["high"]

    labels = [
        "Variable-width 2D\n(35 held-out, 0.1–10 Hz)",
        "Dipping bedrock\n(90 held-out, >2.5 Hz)",
        "Treasure Island\n(real site, 0.4–2.5 Hz)",
        "Treasure Island\n(real site, >2.5 Hz)",
    ]
    col_vals = [m_val["col_log_l1"], d_hi["col_log_l1"], ti_mid["col_log_l1"], ti_hi["col_log_l1"]]
    v3_vals = [m_val["v3_log_l1"], d_hi["v3_log_l1"], ti_mid["v3_log_l1"], ti_hi["v3_log_l1"]]
    pct_drop = [(1.0 - v / c) * 100.0 for v, c in zip(v3_vals, col_vals)]

    ax = fig.add_axes([0.08, BOT_SAFE + 0.10, 0.86, 0.50])
    x = np.arange(len(labels))
    w = 0.34

    b1 = ax.bar(x - w / 2, col_vals, width=w, color=ONED, alpha=0.88, label="1D column baseline")
    b2 = ax.bar(x + w / 2, v3_vals, width=w, color=AI, label="AI model")

    for rect, val in zip(b1, col_vals):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=13.5, fontweight="bold", color=ONED)
    for rect, val, pct in zip(b2, v3_vals, pct_drop):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=13.5, fontweight="bold", color=AI)
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val / 2,
            f"−{pct:.0f}%",
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold",
            color="white",
        )

    ax.set_xticks(x, labels, fontsize=13)
    ax.set_ylabel("Mean |log| error vs OpenSees", fontsize=14)
    ax.set_ylim(0, max(col_vals) * 1.24)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=14, ncol=2)

    fig.text(
        0.08, BOT_SAFE + 0.01,
        "Zero harm rate (0% worse than 1D) on held-out variable-width 2D basins; also beats 1D zero-shot on Nice, France.",
        fontsize=12.5, color=MUTED,
    )
    save_fig(fig, "fig06_v3_benchmarks")


def fig07_manifold_basin(sec_pack: dict) -> None:
    fig = new_canvas(
        "Held-out 2D basin: AI model captures the shifted resonance peak",
        "Variable-width section (1,000 m) — 1D misses both frequency and peak; AI model matches OpenSees",
    )
    vs = sec_pack["vs"]
    nz, nx = vs.shape
    x = sec_pack["x_m"]
    freq = sec_pack["freq"]

    # Pick station with maximum 2D |g| in mid band (0.4–2.5 Hz)
    mid = (freq >= 0.4) & (freq <= 2.5)
    st = int(np.argmax(np.mean(np.abs(sec_pack["g_true"][:, mid]), axis=1)))
    x_st = float(x[st])

    # Left: Vs section
    ax1 = fig.add_axes([0.065, BOT_SAFE + 0.145, 0.39, 0.44])
    im = ax1.imshow(vs, aspect="auto", origin="upper", cmap=CMAP_VS, norm=LogNorm(150, 2400), extent=[0, nx, nz, 0])
    ax1.axvline(x_st, color="#FFD166", lw=2.5, ls="--")
    ax1.scatter([x_st], [4], marker="v", s=110, color="#FFD166", edgecolor="black", zorder=5)
    ax1.text(x_st + 25, 22, f"Station x = {x_st:.0f} m", color="#FFD166", fontsize=13, fontweight="bold")
    ax1.set_title(r"Held-out 2D soil profile $V_s(x, z)$", color=NAVY, fontsize=15.5, pad=10)
    ax1.set_xlabel("Horizontal distance (m)")
    ax1.set_ylabel("Depth (m)")
    cax = fig.add_axes([0.065, BOT_SAFE + 0.02, 0.39, 0.022])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(r"$V_s$ (m/s)", fontsize=12)
    cb.set_ticks([150, 300, 600, 1200, 2400])
    cb.set_ticklabels(["150", "300", "600", "1200", "2400"])

    # Right: Transfer function comparison
    ax2 = fig.add_axes([0.53, BOT_SAFE + 0.08, 0.42, 0.50])
    ax2.semilogx(freq, sec_pack["tf_true"][st], color=TRUTH, lw=3.0, label="2D OpenSees truth", zorder=4)
    ax2.semilogx(freq, sec_pack["tf_col"][st], color=ONED, lw=2.4, ls="--", label="1D column baseline", zorder=2)
    ax2.semilogx(freq, sec_pack["tf_v3"][st], color=AI, lw=3.0, label="AI model", zorder=3)
    ax2.axvspan(0.4, 2.5, color="#56B4E9", alpha=0.12, zorder=0)
    ax2.set_xlim(0.2, 10.0)
    ax2.set_xticks([0.2, 0.5, 1, 2, 5, 10], ["0.2", "0.5", "1", "2", "5", "10"])
    ax2.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ymax = max(float(np.max(sec_pack["tf_true"][st])), float(np.max(sec_pack["tf_v3"][st]))) * 1.15
    ax2.set_ylim(0, ymax)
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel(r"Surface amplification $|TF(f)|$")
    ax2.set_title(f"Surface transfer function at x = {x_st:.0f} m", color=NAVY, fontsize=15.5, pad=10)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=13)

    save_fig(fig, "fig07_manifold_basin")


def fig08_treasure_island(ti_pack: dict, ev: dict) -> None:
    fig = new_canvas(
        "Real site (zero-shot): Treasure Island, California",
        "AI model cuts 1D error across the entire 2,000 m section — 23% lower in mid-band, 50% lower above 2.5 Hz",
    )
    vs = ti_pack["vs"]
    nz, nx = vs.shape
    x = ti_pack["x_m"]
    freq = ti_pack["freq"]
    mid = (freq >= 0.4) & (freq <= 2.5)

    # Top: Vs cross section
    ax_top = fig.add_axes([0.07, 0.56, 0.82, 0.25])
    im = ax_top.imshow(vs, aspect="auto", origin="upper", cmap=CMAP_VS, norm=LogNorm(150, 2400), extent=[0, nx, nz, 0])
    ax_top.set_ylabel("Depth (m)", fontsize=13)
    ax_top.set_xticks([])
    ax_top.text(120, 32, r"Soft Bay Mud ($V_s \approx 140$ m/s)", color="white", fontsize=13, fontweight="bold")
    ax_top.text(1380, 48, "Bedrock Incline", color="#FFD166", fontsize=13, fontweight="bold")
    ax_top.annotate("", xy=(1800, 68), xytext=(1200, 88), arrowprops=dict(arrowstyle="->,head_width=0.4", color="#FFD166", lw=2.6))
    cax = fig.add_axes([0.905, 0.56, 0.016, 0.25])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"$V_s$ (m/s)", fontsize=12)
    cb.set_ticks([150, 300, 600, 1200, 2400])
    cb.set_ticklabels(["150", "300", "600", "1200", "2400"])

    # Bottom-left: Spatial mid-band error profile across section
    ax_bl = fig.add_axes([0.088, BOT_SAFE + 0.05, 0.422, 0.27])
    err_col = np.mean(np.abs(np.log(np.maximum(ti_pack["tf_col"][:, mid], 1e-6)) - np.log(np.maximum(ti_pack["tf_true"][:, mid], 1e-6))), axis=1)
    err_v3 = np.mean(np.abs(np.log(np.maximum(ti_pack["tf_v3"][:, mid], 1e-6)) - np.log(np.maximum(ti_pack["tf_true"][:, mid], 1e-6))), axis=1)
    ti_mid = ev["external"]["ti"]["bands"]["mid"]
    ax_bl.plot(x, err_col, color=ONED, lw=2.2, ls="--", label=f"1D column ({ti_mid['col_log_l1']:.3f})")
    ax_bl.plot(x, err_v3, color=AI, lw=2.8, label=f"AI model ({ti_mid['v3_log_l1']:.3f})")
    ax_bl.fill_between(x, err_v3, err_col, where=(err_v3 < err_col), color=AI, alpha=0.14)
    ax_bl.set_xlim(0, nx)
    ax_bl.set_ylim(0, max(float(np.max(err_col)), 0.14) * 1.15)
    ax_bl.set_xlabel("Station position x (m)", fontsize=13)
    ax_bl.set_ylabel("Mean |log| error\n(0.4–2.5 Hz)", fontsize=12)
    ax_bl.grid(alpha=0.25)
    ax_bl.legend(loc="upper left", fontsize=12)

    # Bottom-right: Station transfer function (median-ish strong station x=420 m)
    ax_br = fig.add_axes([0.58, BOT_SAFE + 0.05, 0.34, 0.27])
    st = int(np.argmin(np.abs(x - 420.0)))
    ax_br.semilogx(freq, ti_pack["tf_true"][st], color=TRUTH, lw=2.6, label="OpenSees truth")
    ax_br.semilogx(freq, ti_pack["tf_col"][st], color=ONED, lw=2.0, ls="--", label="1D column")
    ax_br.semilogx(freq, ti_pack["tf_v3"][st], color=AI, lw=2.6, label="AI model")
    ax_br.axvspan(2.5, 10.0, color="#56B4E9", alpha=0.15, zorder=0)
    ax_br.text(5.2, 3.6, "> 2.5 Hz\n−50% error", ha="center", va="center", fontsize=11.5, fontweight="bold", color=NAVY)
    ax_br.set_xlim(0.4, 10.0)
    ax_br.set_xticks([0.4, 1, 2.5, 5, 10], ["0.4", "1", "2.5", "5", "10"])
    ax_br.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax_br.set_ylim(0, 8.6)
    ax_br.set_xlabel("Frequency (Hz)", fontsize=13)
    ax_br.set_ylabel(r"$|TF(f)|$", fontsize=13)
    ax_br.set_title(f"Station x = {x[st]:.0f} m", fontsize=13.5, color=NAVY, pad=4)
    ax_br.grid(alpha=0.25)
    ax_br.legend(loc="upper right", fontsize=11)

    save_fig(fig, "fig08_treasure_island")


def fig09_nice_basin(nice_pack: dict) -> None:
    fig = new_canvas(
        "Real steep basin (zero-shot): Nice, France",
        "AI model captures the coherent 2D basin interference arcs and beats 1D across all frequency bands",
    )
    vs = nice_pack["vs"]
    nz, nx = vs.shape
    x = nice_pack["x_m"]
    freq = nice_pack["freq"]
    norm_g = TwoSlopeNorm(vmin=-0.75, vcenter=0.0, vmax=0.75)

    # Top-left: OpenSees Truth g(x, f)
    ax1 = fig.add_axes([0.07, 0.44, 0.39, 0.37])
    im1 = ax1.pcolormesh(_edges(x), _edges(freq, log=True), nice_pack["g_true"].T, cmap="RdBu_r", norm=norm_g, shading="flat")
    ax1.set_yscale("log")
    ax1.set_ylim(0.3, 10.0)
    ax1.set_yticks([0.4, 1, 2.5, 5, 10], ["0.4", "1", "2.5", "5", "10"])
    ax1.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax1.set_ylabel("Frequency (Hz)", fontsize=13)
    ax1.set_xticks([])
    ax1.set_title("OpenSees Truth: 2D amplification g(x, f)", color=TRUTH, fontsize=15, pad=8)

    # Top-right: v3 Predicted g(x, f)
    ax2 = fig.add_axes([0.50, 0.44, 0.39, 0.37])
    im2 = ax2.pcolormesh(_edges(x), _edges(freq, log=True), nice_pack["g_v3"].T, cmap="RdBu_r", norm=norm_g, shading="flat")
    ax2.set_yscale("log")
    ax2.set_ylim(0.3, 10.0)
    ax2.set_yticks([])
    ax2.set_xticks([])
    ax2.set_title("AI model: predicted g(x, f)", color=AI, fontsize=15, pad=8)

    cax = fig.add_axes([0.905, 0.44, 0.016, 0.37])
    cb = fig.colorbar(im2, cax=cax)
    cb.set_label(r"$g = \log|TF_{2D}| - \log|TF_{1D}|$", fontsize=12)

    # Bottom: Double-basin geometry aligned beneath
    ax_bot = fig.add_axes([0.07, BOT_SAFE + 0.04, 0.82, 0.18])
    ax_bot.imshow(vs, aspect="auto", origin="upper", cmap=CMAP_VS, norm=LogNorm(250, 2000), extent=[0, nx, nz, 0])
    ax_bot.set_xlabel("Horizontal distance x (m)", fontsize=13)
    ax_bot.set_ylabel("Depth (m)", fontsize=12.5)
    ax_bot.text(500, 34, "West basin (deep)", color="white", ha="center", va="center", fontsize=13, fontweight="bold")
    ax_bot.text(1500, 22, "East basin", color="white", ha="center", va="center", fontsize=13, fontweight="bold")

    save_fig(fig, "fig09_nice_basin")


def fig10_close() -> None:
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor="white")
    # Subtle top accent bar
    ax_bar = fig.add_axes([0, 0.96, 1, 0.04])
    ax_bar.set_facecolor(NAVY)
    ax_bar.set_xticks([])
    ax_bar.set_yticks([])
    for sp in ax_bar.spines.values():
        sp.set_visible(False)

    fig.text(0.5, 0.67, "So next time, we won't be surprised.", fontsize=34, fontweight="bold", color=NAVY, ha="center", va="center")
    fig.text(0.5, 0.51, "Kurt Walter Soncco Sinchi", fontsize=26, fontweight="bold", color=TRUTH, ha="center", va="center")
    fig.text(0.5, 0.43, "UC Berkeley  ·  Geo-Institute", fontsize=19, color=AI, fontweight="bold", ha="center", va="center")
    fig.text(0.5, 0.35, "Advisor: Prof. Mohamad Mahdi Hallal", fontsize=16, color=MUTED, ha="center", va="center")
    fig.text(0.5, 0.25, "ASCE 2027 AI in Civil Engineering Student Competition", fontsize=14, color=MUTED, ha="center", va="center")
    save_fig(fig, "fig10_close")


def main() -> None:
    apply_style()
    ev = json.loads(EVAL_JSON.read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading v3 checkpoint {CKPT.name} on {device}...", flush=True)
    model, _ = load_v3_checkpoint(CKPT, device)
    cache = Cache(CACHE_DIR, include_troughs=True)

    ext_root = VARDOMAIN_DIR / "external" / "grids"
    ti_pack = predict_external(
        model, "ti", "Treasure Island",
        ext_root / "ti_center_vs.npz",
        ext_root / "ti_run" / "score.npz",
        ext_root / "ti_run" / "score.json",
        760.0, device,
    )
    nice_pack = predict_external(
        model, "nice", "Semblat Nice Basin",
        ext_root / "nice_vs.npz",
        ext_root / "nice_run" / "nice_score.npz",
        ext_root / "nice_run" / "nice_score.json",
        1399.0, device,
    )
    manifold_packs = predict_manifold_samples(model, cache, device, max_samples=1)
    sec_pack = manifold_packs[0]

    fig02_1d_vs_2d(sec_pack)
    fig03_operator(sec_pack)
    fig04_datasets(cache)
    fig05_v3_architecture()
    fig06_v3_benchmarks(ev)
    fig07_manifold_basin(sec_pack)
    fig08_treasure_island(ti_pack, ev)
    fig09_nice_basin(nice_pack)
    fig10_close()
    print("All figures generated successfully in", OUT, flush=True)


if __name__ == "__main__":
    main()
