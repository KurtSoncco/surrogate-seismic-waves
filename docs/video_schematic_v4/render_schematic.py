#!/usr/bin/env python3
"""16:9 Technical Presentation Video Schematic Renderer for SeisOperatorV3 (arch_version='v4').

Renders:
  1. Beat-by-beat progressive 1920x1080 PNG plates (26 plates across 7 scenes)
     ready for direct upload into invideo timeline (zero ffmpeg required).
  2. Smooth animated 16:9 WebP clips per scene (and optional 30fps H.264 MP4
     when ffmpeg is installed on PATH).
  3. Modular Scene 6 (--readout-mode) supporting A1-A4 band-split ablations so
     only Scene 6 needs to be re-rendered and swapped on the invideo timeline.

Visual rules:
  - 16:9 dark keynote canvas (#0B1120), consistent color coding across all scenes:
      * 1D Prior / Bedrock / Reference : muted slate-blue (#7C90B0 / #64748B)
      * 2D Residual / Surface Waves    : accent orange (#F97316 / #FB923C)
      * 2D Physics / Coherent Fields   : accent cyan (#22D3EE / #38BDF8)
      * Exact Zero / Gate Active       : emerald (#10B981)
      * Dropped / Masked               : coral-red (#F43F5E)
  - Crisp on-object labels (2-4 words max); never put narration sentences on screen.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from PIL import Image

# ── Palette & Typography ──────────────────────────────────────────────────────
BG = "#0B1120"
PANEL = "#111B2E"
PANEL_ALT = "#162238"
BORDER = "#243554"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
DIM = "#475569"

C_1D = "#7C90B0"       # 1D prior / vertical column (muted gray-blue)
C_1D_FILL = "#334155"  # Bedrock / 1D fill
C_2D = "#F97316"       # 2D residual / surface waves (accent orange)
C_2D_LT = "#FDBA74"
C_CYAN = "#22D3EE"     # 2D physics / coherent propagation (accent cyan)
C_CYAN_DK = "#0E7490"
C_GREEN = "#10B981"    # Exact 0.0 / gate / invariant guarantee
C_RED = "#F43F5E"      # Masked / dropped channels
C_PURPLE = "#A78BFA"   # Attention / spectral warp

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": BORDER,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "mathtext.fontset": "dejavusans",
})


# ── Drawing Primitives ────────────────────────────────────────────────────────
def new_canvas(scene_tag: str, scene_title: str, progress_idx: int, n_scenes: int = 7):
    """Create a 1920x1080 (16x9 @ 120 dpi) canvas with subtle top bar & progress dots."""
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    # Subtle top header rule
    ax.plot([0.55, 15.45], [8.18, 8.18], color=BORDER, lw=1.0, zorder=1)

    # Scene badge
    badge = FancyBboxPatch(
        (0.55, 8.33), 1.65, 0.42,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor=PANEL_ALT, edgecolor=C_CYAN, lw=1.3, zorder=2,
    )
    ax.add_patch(badge)
    ax.text(1.375, 8.54, scene_tag, color=C_CYAN, fontsize=11.5, fontweight="bold",
            ha="center", va="center", zorder=3)

    # Scene title
    ax.text(2.42, 8.54, scene_title, color=TEXT, fontsize=18, fontweight="bold",
            ha="left", va="center", zorder=3)

    # Progress dots (top right)
    for i in range(n_scenes):
        cx = 13.55 + i * 0.30
        if i + 1 == progress_idx:
            ax.scatter([cx], [8.54], s=68, color=C_2D, zorder=3)
        elif i + 1 < progress_idx:
            ax.scatter([cx], [8.54], s=38, color=C_CYAN, alpha=0.85, zorder=3)
        else:
            ax.scatter([cx], [8.54], s=32, color=DIM, alpha=0.6, zorder=3)

    # Consistent color-key pills (bottom right, unobtrusive)
    ax.scatter([11.85], [0.34], s=42, color=C_1D, zorder=3)
    ax.text(12.00, 0.34, "1D Prior", color=C_1D, fontsize=9.5, va="center", ha="left")
    ax.scatter([13.20], [0.34], s=42, color=C_2D, zorder=3)
    ax.text(13.35, 0.34, "2D Residual", color=C_2D, fontsize=9.5, va="center", ha="left")
    ax.scatter([14.70], [0.34], s=42, color=C_CYAN, zorder=3)
    ax.text(14.85, 0.34, "2D Field", color=C_CYAN, fontsize=9.5, va="center", ha="left")

    return fig, ax


def draw_box(ax, x, y, w, h, title="", subtitle="", edge=BORDER, fill=PANEL,
             title_color=TEXT, sub_color=MUTED, lw=1.6, title_size=12.5, sub_size=10.0,
             alpha=1.0, radius=0.14, zorder=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fill, edgecolor=edge, lw=lw, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(patch)
    if title and subtitle:
        ax.text(x + w / 2, y + h * 0.63, title, color=title_color, fontsize=title_size,
                fontweight="bold", ha="center", va="center", alpha=alpha, zorder=zorder + 6)
        ax.text(x + w / 2, y + h * 0.30, subtitle, color=sub_color, fontsize=sub_size,
                ha="center", va="center", alpha=alpha, zorder=zorder + 6)
    elif title:
        ax.text(x + w / 2, y + h / 2, title, color=title_color, fontsize=title_size,
                fontweight="bold", ha="center", va="center", alpha=alpha, zorder=zorder + 6)
    return patch


def draw_arrow(ax, x0, y0, x1, y1, color=C_CYAN, lw=2.2, alpha=1.0, rad=0.0,
               style="-|>", mutation_scale=15, ls="-", zorder=8):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style,
        mutation_scale=mutation_scale,
        color=color, lw=lw, linestyle=ls, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def basin_profile(x_norm: np.ndarray, kind: str = "bowl") -> np.ndarray:
    """Return normalized soil thickness h(x) in [0, 1] for schematic cross-sections."""
    if kind == "bowl":
        return np.clip(np.cos((x_norm - 0.5) * np.pi / 0.64), 0.0, 1.0) ** 1.35
    if kind == "wedge":
        t = np.clip((x_norm - 0.12) / 0.72, 0.0, 1.0)
        return np.where((x_norm > 0.12) & (x_norm < 0.88), np.sin(t * np.pi) * (0.35 + 0.75 * t), 0.0)
    if kind == "double":
        b1 = np.exp(-((x_norm - 0.32) / 0.16) ** 2) * 0.85
        b2 = np.exp(-((x_norm - 0.68) / 0.18) ** 2) * 1.0
        return np.clip(np.maximum(b1, b2) - 0.08, 0.0, 1.0) / 0.92
    if kind == "fault":
        step = 1.0 / (1.0 + np.exp(-(x_norm - 0.52) * 28.0))
        env = np.clip(np.sin(np.clip((x_norm - 0.08) / 0.84, 0, 1) * np.pi), 0, 1) ** 0.5
        return (0.28 + 0.68 * step) * env
    return np.zeros_like(x_norm)


def draw_2d_variable_profile(ax, x0, y0, w, h, kind="hetero", show_1d=False,
                             show_2d_waves=False, phase=0.0, alpha=1.0,
                             label_soil=True, show_width_bar=False, width_label="500–2500+ m"):
    """Draw a crisp 2D spatially variable Vs(x, z) subsurface cross-section."""
    nx, nz = 180, 64
    xs = np.linspace(0.0, 1.0, nx)
    zs = np.linspace(0.0, 1.0, nz)  # 0=surface, 1=bottom
    XX, ZZ = np.meshgrid(xs, zs)

    # Smooth 2D spatial variability field (multi-harmonic stochastic-like Vs fluctuations)
    var_2d = (
        0.42 * np.sin(2 * np.pi * (2.3 * XX + 1.1 * ZZ) + 0.4)
        + 0.30 * np.cos(2 * np.pi * (4.7 * XX - 1.8 * ZZ) + 1.2)
        + 0.22 * np.sin(2 * np.pi * (8.1 * XX + 2.7 * ZZ) + 2.1)
    )

    if kind == "hetero":
        iface = 0.50 + 0.16 * np.sin(2 * np.pi * 1.4 * xs - 0.5) + 0.08 * np.cos(2 * np.pi * 3.1 * xs)
    elif kind == "wedge":
        iface = 0.22 + 0.52 * xs + 0.05 * np.sin(2 * np.pi * 3.0 * xs)
    elif kind == "layered":
        iface = 0.56 + 0.18 * np.sin(2 * np.pi * 2.0 * xs - 0.8)
    elif kind == "fault":
        step = 1.0 / (1.0 + np.exp(-(xs - 0.50) * 26.0))
        iface = 0.28 + 0.42 * step + 0.04 * np.sin(2 * np.pi * 4.0 * xs)
    else:
        iface = 0.48 + 0.14 * np.sin(2 * np.pi * 1.5 * xs)

    # Build RGB image for 2D Vs(x, z) field: soil has rich cyan-blue spatial variability, bedrock is deep slate
    in_soil = ZZ < iface[None, :]
    # Normalize soil variability to [0, 1]
    soil_t = np.clip(0.5 + 0.38 * var_2d + 0.22 * ZZ, 0.0, 1.0)
    if kind == "layered":
        # Add intermediate layer contrast inside soil
        mid_iface = iface * 0.52
        soil_t = np.where(ZZ < mid_iface[None, :], soil_t * 0.65, np.clip(soil_t * 0.65 + 0.35, 0, 1))

    # Color map: soft low-Vs = bright cyan-teal (#22D3EE -> #1E4E79), stiffer soil = slate-blue, bedrock = #182234
    r = np.where(in_soil, 0.08 + 0.14 * (1.0 - soil_t), 0.10 + 0.03 * var_2d)
    g = np.where(in_soil, 0.20 + 0.42 * (1.0 - soil_t), 0.14 + 0.03 * var_2d)
    b = np.where(in_soil, 0.34 + 0.46 * (1.0 - soil_t), 0.22 + 0.04 * var_2d)
    rgb = np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)

    ax.imshow(rgb, extent=[x0, x0 + w, y0, y0 + h], origin="upper", aspect="auto",
              alpha=alpha, zorder=2.5, interpolation="bilinear")

    x_world = x0 + xs * w
    y_surf = y0 + h
    y_iface = y_surf - iface * h
    ax.plot(x_world, y_iface, color=C_CYAN, lw=1.8, alpha=0.9 * alpha, zorder=4)
    ax.plot([x0, x0 + w], [y_surf, y_surf], color=TEXT, lw=1.8, alpha=alpha, zorder=5)

    # 1D vertical column rays (independent columns, ignoring lateral heterogeneity)
    if show_1d:
        for rx in np.linspace(0.14, 0.86, 6):
            px = x0 + rx * w
            ax.plot([px, px], [y0 + 0.14, y_surf - 0.05], color=C_1D, lw=1.5, ls="--",
                    alpha=0.9 * alpha, zorder=5)
            ym = y0 + 0.25 + ((phase * 0.7) % 0.65) * (h - 0.45)
            draw_arrow(ax, px, y0 + 0.18, px, min(ym + 0.28, y_surf - 0.08),
                       color=C_1D, lw=1.6, alpha=0.9 * alpha, mutation_scale=11, zorder=6)

    # 2D scattered / focused / guided wavefield across lateral heterogeneities
    if show_2d_waves:
        # Scattered wavefront arcs emanating from lateral velocity anomalies
        scatters = [(0.26, 0.32), (0.58, 0.42), (0.78, 0.28)]
        for sx_n, sz_n in scatters:
            sx = x0 + sx_n * w
            sy = y_surf - sz_n * h
            for k in range(2):
                rad_r = 0.18 + ((phase + k * 0.5) % 1.0) * (w * 0.18)
                th = np.linspace(0, 2 * np.pi, 48)
                wx = sx + rad_r * np.cos(th)
                wy = sy + rad_r * 0.55 * np.sin(th)
                inside = (wx >= x0 + 0.04) & (wx <= x0 + w - 0.04) & (wy >= y0 + 0.08) & (wy <= y_surf - 0.02)
                if np.any(inside):
                    ax.plot(wx[inside], wy[inside], color=C_2D, lw=1.7,
                            alpha=max(0.15, (1.0 - rad_r / (w * 0.22)) * 0.85 * alpha), zorder=6)
        # Guided surface wave oscillation along ground surface
        wave = 0.085 * np.sin(2.0 * np.pi * (xs * 4.5 - phase * 2.0)) * (0.55 + 0.45 * np.sin(np.pi * xs))
        ax.plot(x_world, y_surf + wave, color=C_2D, lw=2.5, alpha=alpha, zorder=7)
        # Lateral ray bending arrows
        draw_arrow(ax, x0 + 0.22 * w, y0 + 0.25 * h, x0 + 0.44 * w, y_surf - 0.15 * h,
                   color=C_2D_LT, lw=1.6, rad=-0.22, mutation_scale=11, alpha=0.9 * alpha, zorder=7)
        draw_arrow(ax, x0 + 0.72 * w, y0 + 0.28 * h, x0 + 0.52 * w, y_surf - 0.16 * h,
                   color=C_2D_LT, lw=1.6, rad=0.22, mutation_scale=11, alpha=0.9 * alpha, zorder=7)

    if label_soil:
        ax.text(x0 + w * 0.17, y_surf - h * 0.22, r"2D $V_s(x, z)$", color=TEXT,
                fontsize=10.0, fontweight="bold", ha="center", va="center",
                bbox=dict(facecolor=BG, edgecolor=C_CYAN, alpha=0.75, pad=2.0), alpha=alpha, zorder=8)
        ax.text(x0 + w * 0.82, y0 + h * 0.15, "Bedrock", color=C_1D,
                fontsize=9.8, fontweight="bold", ha="center", va="center", alpha=alpha, zorder=8)

    if show_width_bar:
        yb = y0 - 0.26
        draw_arrow(ax, x0, yb, x0 + w, yb, color=C_CYAN, lw=1.6, style="<->", mutation_scale=12, alpha=alpha)
        ax.text(x0 + w / 2, yb - 0.20, width_label, color=C_CYAN, fontsize=10.2,
                fontweight="bold", ha="center", va="center", alpha=alpha, zorder=9)


# ── SCENE 1: Problem Setup ────────────────────────────────────────────────────
def render_scene1(beat: int, phase: float = 0.0):
    fig, ax = new_canvas("SCENE 01", "2D Spatial Variability Site-Response Residual", 1)

    # Beat 1: 1D vertical column approximation
    a1 = 1.0 if beat == 1 else 0.78
    draw_box(ax, 0.55, 4.40, 6.75, 3.45, edge=C_1D if beat == 1 else BORDER, fill=PANEL, alpha=a1)
    ax.text(0.85, 7.52, "1D Vertical Column Prior", color=C_1D, fontsize=13.5, fontweight="bold", alpha=a1)
    draw_2d_variable_profile(ax, 0.90, 4.95, 6.05, 2.25, kind="hetero", show_1d=True,
                             show_2d_waves=False, phase=phase, alpha=a1)
    ax.text(3.92, 4.62, "Ignores Lateral Heterogeneity", color=C_1D, fontsize=10.5, ha="center", alpha=a1)

    # Beat 2: 2D spatially variable wavefield (scattering, focusing, guided waves)
    if beat >= 2:
        a2 = 1.0 if beat == 2 else 0.88
        draw_box(ax, 8.70, 4.40, 6.75, 3.45, edge=C_2D if beat == 2 else BORDER, fill=PANEL, alpha=a2)
        ax.text(9.00, 7.52, "2D Spatially Variable Wavefield", color=C_2D, fontsize=13.5, fontweight="bold", alpha=a2)
        draw_2d_variable_profile(ax, 9.05, 4.95, 6.05, 2.25, kind="hetero", show_1d=False,
                                 show_2d_waves=True, phase=phase, alpha=a2,
                                 show_width_bar=True, width_label="Arbitrary Width: 500–2500+ m")
        ax.text(10.35, 7.33, "2D Scattering", color=C_2D, fontsize=10.0, fontweight="bold", ha="center", alpha=a2)
        ax.text(13.85, 7.33, "Focusing & Guided Waves", color=C_2D, fontsize=10.0, fontweight="bold", ha="center", alpha=a2)
        draw_arrow(ax, 7.42, 6.12, 8.58, 6.12, color=C_2D, lw=2.4, alpha=a2)
        ax.text(8.00, 6.42, "vs.", color=TEXT, fontsize=12, fontweight="bold", ha="center", alpha=a2)

    # Beat 3: Residual transfer function spectrum
    if beat >= 3:
        draw_box(ax, 0.55, 0.85, 14.90, 3.15, edge=C_CYAN if beat == 3 else C_2D, fill=PANEL)
        # Mini spectrum axes on left
        sax = fig.add_axes([0.065, 0.145, 0.43, 0.24], facecolor=PANEL_ALT)
        f = np.logspace(-0.8, 1.0, 260)
        tf_1d = 0.25 + 1.15 * np.exp(-((np.log10(f) - np.log10(0.85)) / 0.16) ** 2) \
                + 0.55 * np.exp(-((np.log10(f) - np.log10(2.55)) / 0.14) ** 2)
        res_2d = 0.55 * np.exp(-((np.log10(f) - np.log10(1.25)) / 0.14) ** 2) \
                 + 0.48 * np.sin(3.4 * np.log10(f / 0.6) - phase * 2 * np.pi) * np.clip((f - 0.5) / 2.0, 0, 1) * 0.55
        tf_2d = tf_1d + res_2d

        sax.semilogx(f, tf_1d, color=C_1D, lw=2.2, ls="--", label="1D Prior")
        sax.semilogx(f, tf_2d, color=C_2D, lw=2.5, label="2D True")
        sax.fill_between(f, tf_1d, tf_2d, color=C_2D, alpha=0.22)
        sax.set_xlim(0.16, 10.0)
        sax.set_ylim(-0.15, 2.3)
        sax.set_xlabel("Frequency f [Hz]", fontsize=9.5, color=MUTED)
        sax.set_ylabel("log |TF|", fontsize=9.5, color=MUTED)
        sax.grid(True, which="both", color=BORDER, alpha=0.35, lw=0.7)
        sax.tick_params(labelsize=8.5)
        sax.text(0.85, 1.62, "1D Prior", color=C_1D, fontsize=9.5, fontweight="bold", ha="center")
        sax.text(2.9, 1.82, "2D Residual g(x, f)", color=C_2D, fontsize=9.5, fontweight="bold", ha="center")

        # Equation card on right
        eq_box = FancyBboxPatch(
            (8.65, 1.30), 6.35, 2.25,
            boxstyle="round,pad=0.02,rounding_size=0.15",
            facecolor=PANEL_ALT, edgecolor=C_2D if beat == 4 else C_CYAN, lw=2.0, zorder=5,
        )
        ax.add_patch(eq_box)
        ax.text(11.82, 3.05, "Learning Target", color=MUTED, fontsize=11, fontweight="bold", ha="center", zorder=6)
        ax.text(11.82, 2.35, r"$g(x, f) = \log|\mathrm{TF}_{2\mathrm{D}}(x, f)| - \log|\mathrm{TF}_{1\mathrm{D}}(x, f)|$",
                color=TEXT, fontsize=14.5, fontweight="bold", ha="center", va="center", zorder=6)

    # Beat 4: Highlight SeisOperatorV3 (v4) role
    if beat >= 4:
        pill = FancyBboxPatch(
            (9.35, 1.48), 4.95, 0.48,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            facecolor="#2A1810", edgecolor=C_2D, lw=1.5, zorder=6,
        )
        ax.add_patch(pill)
        ax.text(11.82, 1.72, "SeisOperatorV3 (v4) Surrogate", color=C_2D_LT,
                fontsize=12.0, fontweight="bold", ha="center", va="center", zorder=7)

    return fig


# ── SCENE 2: Stage S0 — Geometry Pretraining ──────────────────────────────────
def render_scene2(beat: int, phase: float = 0.0):
    fig, ax = new_canvas("SCENE 02", "Stage S0 — Self-Supervised Geometry Pretraining", 2)

    # Beat 1: 10,000 Procedural 2D Subsurface Profiles (2x2 gallery)
    a1 = 1.0 if beat == 1 else 0.82
    draw_box(ax, 0.55, 1.15, 4.35, 6.70, edge=C_CYAN if beat == 1 else BORDER, fill=PANEL, alpha=a1)
    ax.text(2.72, 7.50, "10,000 Procedural 2D Sites", color=C_CYAN, fontsize=12.8, fontweight="bold", ha="center", alpha=a1)
    sub_kinds = [
        ("hetero", "Random Vs Fields", 0.80, 5.45),
        ("wedge", "Dipping Strata", 2.80, 5.45),
        ("layered", "3-Layer Valleys", 0.80, 3.25),
        ("fault", "Fault Steps", 2.80, 3.25),
    ]
    for kind, label, sx, sy in sub_kinds:
        draw_2d_variable_profile(ax, sx, sy, 1.85, 1.45, kind=kind, label_soil=False, alpha=a1)
        ax.text(sx + 0.925, sy - 0.24, label, color=TEXT, fontsize=9.8, fontweight="bold", ha="center", alpha=a1)

    # Masked patch overlay on Beat 2+
    if beat >= 2:
        # Masked log Vs patch highlight
        for sx, sy in [(0.80, 5.45), (2.80, 5.45)]:
            mp = patches.Rectangle((sx + 0.55, sy + 0.45), 0.72, 0.55,
                                   facecolor=C_RED, edgecolor=TEXT, lw=1.2, ls="--", alpha=0.55, zorder=8)
            ax.add_patch(mp)
        ax.text(2.72, 2.05, "Masked Subsurface", color=C_RED, fontsize=11.0, fontweight="bold", ha="center")
        ax.text(2.72, 1.65, "Zero FE Cost", color=C_GREEN, fontsize=10.5, fontweight="bold", ha="center")

    # Beat 2: Shared SeisCNO2Dv4 Encoder in middle
    if beat >= 2:
        draw_arrow(ax, 4.98, 4.65, 5.75, 4.65, color=C_CYAN, lw=2.4)
        draw_box(ax, 5.82, 3.45, 3.15, 2.40,
                 title="SeisCNO2Dv4", subtitle="Z2 Equivariant\nNo Rayleigh Anchors",
                 edge=C_CYAN if beat == 2 else C_2D, fill=PANEL_ALT, title_size=14.0, sub_size=10.5)
        # Pulsing ring indicator
        pulse = 0.45 + 0.45 * math.sin(phase * 2 * math.pi)
        ring = FancyBboxPatch(
            (5.76, 3.39), 3.27, 2.52,
            boxstyle="round,pad=0.02,rounding_size=0.16",
            facecolor="none", edgecolor=C_CYAN, lw=1.8, alpha=pulse, zorder=3,
        )
        ax.add_patch(ring)

    # Beat 3: Dual Targets (AREALS + GeoPT)
    if beat >= 3:
        draw_arrow(ax, 9.05, 5.20, 9.85, 6.20, color=C_2D, lw=2.3, rad=-0.12)
        draw_arrow(ax, 9.05, 4.10, 9.85, 3.05, color=C_CYAN, lw=2.3, rad=0.12)

        # AREALS Card
        draw_box(ax, 9.95, 4.85, 5.45, 2.95, edge=C_2D, fill=PANEL)
        ax.text(10.22, 7.45, "AREALS Geometry Targets", color=C_2D, fontsize=12.8, fontweight="bold")
        draw_box(ax, 10.20, 6.25, 1.52, 0.90, title=r"$\log V_s$", subtitle="Masked Patch",
                 edge=C_RED, fill=PANEL_ALT, title_size=12, sub_size=8.8)
        draw_box(ax, 11.92, 6.25, 1.52, 0.90, title=r"$d_{\mathrm{rock}}$", subtitle="Signed Dist.",
                 edge=C_2D, fill=PANEL_ALT, title_size=12, sub_size=8.8)
        draw_box(ax, 13.64, 6.25, 1.52, 0.90, title=r"$(n_x, n_z)$", subtitle="Interface Normal",
                 edge=C_2D, fill=PANEL_ALT, title_size=12, sub_size=8.8)
        # Mini normal arrows schematic
        xs = np.linspace(10.35, 15.0, 80)
        ys = 5.45 - 0.35 * np.sin(np.pi * (xs - 10.35) / 4.65)
        ax.plot(xs, ys, color=C_CYAN, lw=2.0, zorder=5)
        for ix in [18, 38, 58]:
            dxn = (xs[ix + 1] - xs[ix - 1])
            dyn = (ys[ix + 1] - ys[ix - 1])
            L = math.hypot(dxn, dyn)
            nx_, ny_ = -dyn / L * 0.34, dxn / L * 0.34
            draw_arrow(ax, xs[ix], ys[ix], xs[ix] + nx_, ys[ix] + ny_, color=C_2D, lw=1.8, mutation_scale=10)

        # GeoPT Card
        draw_box(ax, 9.95, 1.55, 5.45, 2.95, edge=C_CYAN, fill=PANEL)
        ax.text(10.22, 4.15, "GeoPT Physics Targets", color=C_CYAN, fontsize=12.8, fontweight="bold")
        draw_box(ax, 10.20, 2.90, 2.38, 0.92, title=r"$\tau_{2\mathrm{D}}(z, x)$", subtitle="Upward Eikonal",
                 edge=C_CYAN, fill=PANEL_ALT, title_size=12.5, sub_size=9.2)
        draw_box(ax, 12.78, 2.90, 2.38, 0.92, title=r"$f_0(x)$", subtitle="Column Resonance",
                 edge=C_CYAN, fill=PANEL_ALT, title_size=12.5, sub_size=9.2)
        # Eikonal wavefront contours
        for r in [0.18, 0.38, 0.58, 0.78]:
            xc = np.linspace(10.35, 15.0, 80)
            yc = 1.85 + r * (0.95 - 0.30 * np.sin(np.pi * (xc - 10.35) / 4.65))
            ax.plot(xc, yc, color=C_CYAN, lw=1.4, alpha=0.45 + 0.5 * r, zorder=5)
        ax.text(12.68, 1.72, "Eikonal Isochrones", color=MUTED, fontsize=9.2, ha="center")

    # Beat 4: Transfer badge (abl_a0_s0pre > scratch)
    if beat >= 4:
        draw_box(ax, 5.45, 1.15, 3.90, 1.65,
                 title="S0 → S2 Transfer",
                 subtitle="Beats Scratch on Val Loss\n& High-Freq OOD Skill",
                 edge=C_GREEN, fill="#0D2620", title_color=C_GREEN, sub_color=TEXT,
                 title_size=13.0, sub_size=9.8)
        draw_arrow(ax, 7.40, 3.38, 7.40, 2.86, color=C_GREEN, lw=2.4)

    return fig


# ── SCENE 3: Physics-Invariant Inputs & alpha(x) Gate ─────────────────────────
def render_scene3(beat: int, phase: float = 0.0):
    fig, ax = new_canvas("SCENE 03", "Physics-Invariant Inputs & α(x) Gate", 3)

    # Beat 1: Translation invariance — dropped global shortcuts
    a1 = 1.0 if beat == 1 else 0.80
    draw_box(ax, 0.55, 5.25, 4.65, 2.60, edge=C_RED if beat == 1 else BORDER, fill=PANEL, alpha=a1)
    ax.text(2.87, 7.50, "Dropped Shortcuts", color=C_RED, fontsize=12.8, fontweight="bold", ha="center", alpha=a1)
    dropped = [
        ("CH_X", "Absolute x", 6.62),
        ("CH_LOG_LX", "Domain Width", 5.95),
        ("Rayleigh Anchors", "Hurt OOD 3-Layer", 5.38),
    ]
    for name, sub, yy in dropped:
        draw_box(ax, 0.85, yy - 0.12, 4.05, 0.52, edge=C_RED, fill="#26121A", lw=1.2, alpha=a1)
        ax.text(1.05, yy + 0.14, f"✕  {name}", color=C_RED, fontsize=10.5, fontweight="bold", va="center", alpha=a1)
        ax.text(4.72, yy + 0.14, sub, color=MUTED, fontsize=9.2, va="center", ha="right", alpha=a1)

    # Beat 2: TravelTimeCoords (12 channels)
    if beat >= 2:
        a2 = 1.0 if beat == 2 else 0.85
        draw_box(ax, 5.65, 5.25, 4.75, 2.60, edge=C_CYAN if beat == 2 else BORDER, fill=PANEL, alpha=a2)
        ax.text(8.02, 7.50, "TravelTimeCoords (12 ch)", color=C_CYAN, fontsize=12.8, fontweight="bold", ha="center", alpha=a2)
        ch_pills = [
            (r"$\log V_s, \log \zeta$", 5.90, 6.72, C_CYAN),
            (r"$\tau(z, x) / \tau_{\mathrm{soil}}$", 8.10, 6.72, C_CYAN),
            (r"$\partial_z \log V_s$", 5.90, 6.02, C_1D),
            (r"$\partial_x \log V_s$ (Odd)", 8.10, 6.02, C_2D),
            (r"$\log f_0, \log \mathrm{Imp}$", 5.90, 5.38, C_CYAN),
            (r"$\mathrm{Rayleigh} = 0$", 8.10, 5.38, C_GREEN),
        ]
        for lbl, px, py, col in ch_pills:
            draw_box(ax, px, py, 2.05, 0.52, title=lbl, edge=col, fill=PANEL_ALT,
                     title_color=TEXT, title_size=9.8, lw=1.2, alpha=a2)

    # Beat 3: LocalContextStats
    if beat >= 3:
        a3 = 1.0 if beat == 3 else 0.88
        draw_box(ax, 10.85, 5.25, 4.60, 2.60, edge=C_2D if beat == 3 else BORDER, fill=PANEL, alpha=a3)
        ax.text(13.15, 7.50, "LocalContextStats", color=C_2D, fontsize=12.8, fontweight="bold", ha="center", alpha=a3)
        # Nested symmetric windows diagram
        cx_w = 13.15
        for rad_w, lbl, col in [(1.95, "500 m", C_1D), (1.30, "250 m", C_CYAN), (0.68, "125 m", C_2D)]:
            rect = patches.Rectangle((cx_w - rad_w, 6.32), 2 * rad_w, 0.65,
                                     facecolor="none", edgecolor=col, lw=1.8, alpha=a3, zorder=5)
            ax.add_patch(rect)
            ax.text(cx_w + rad_w - 0.06, 7.06, lbl, color=col, fontsize=8.8, fontweight="bold", ha="right", alpha=a3)
        ax.text(13.15, 5.78, r"Local Curvature: $\log f_0 - \overline{\log f_0}$",
                color=TEXT, fontsize=10.2, fontweight="bold", ha="center", alpha=a3)
        ax.text(13.15, 5.45, "Focusing vs. Defocusing", color=MUTED, fontsize=9.2, ha="center", alpha=a3)

    # Beat 4: LateralHeterogeneityGate alpha(x) profile
    if beat >= 4:
        draw_box(ax, 0.55, 0.90, 14.90, 3.95, edge=C_GREEN, fill=PANEL)
        ax.text(0.85, 4.52, r"LateralHeterogeneityGate  $\alpha(x) \in [0, 1)$",
                color=C_GREEN, fontsize=13.5, fontweight="bold")
        ax.text(15.15, 4.52, "Bit-Exact 0.0 on 1D & Rock Flanks",
                color=C_GREEN, fontsize=11.0, fontweight="bold", ha="right")

        # Left: Basin + alpha(x) curve
        gax = fig.add_axes([0.07, 0.15, 0.58, 0.30], facecolor=PANEL_ALT)
        x = np.linspace(0, 2000, 400)
        # Basin between 500m and 1500m
        h_soil = np.clip(np.sin(np.clip((x - 500) / 1000, 0, 1) * np.pi), 0, 1) ** 1.2
        # Alpha is bit-exact 0.0 on rock flanks (x < 420 or x > 1580)
        alpha_x = np.where((x > 460) & (x < 1540),
                           np.tanh(4.5 * (h_soil + 0.25 * np.abs(np.gradient(h_soil, x) * 300))),
                           0.0)
        gax.fill_between(x, 0, h_soil * 0.55, color=C_CYAN, alpha=0.18, label="Basin Depth")
        gax.plot(x, alpha_x, color=C_GREEN, lw=2.8, label=r"$\alpha(x)$")
        # Highlight exact zero flanks
        gax.plot([0, 460], [0.0, 0.0], color=C_1D, lw=4.5, alpha=0.9)
        gax.plot([1540, 2000], [0.0, 0.0], color=C_1D, lw=4.5, alpha=0.9)
        gax.text(230, 0.14, "1D Stratified\nα = 0.0 (exact)", color=C_1D, fontsize=9.2, fontweight="bold", ha="center")
        gax.text(1770, 0.14, "1D Stratified\nα = 0.0 (exact)", color=C_1D, fontsize=9.2, fontweight="bold", ha="center")
        gax.text(1000, 0.86, "2D Lateral Variability (α → 1)", color=C_GREEN, fontsize=10.0, fontweight="bold", ha="center")
        gax.set_xlim(0, 2000)
        gax.set_ylim(-0.08, 1.12)
        gax.set_xlabel("Horizontal Position x [m]", fontsize=9.5, color=MUTED)
        gax.set_ylabel(r"$\alpha(x)$", fontsize=10.5, color=C_GREEN)
        gax.grid(True, color=BORDER, alpha=0.35)
        gax.tick_params(labelsize=8.5)

        # Right: Gate formula box
        draw_box(ax, 10.85, 1.35, 4.25, 2.80, edge=C_GREEN, fill=PANEL_ALT, zorder=3)
        ax.text(12.97, 3.72, "Multi-Scale Lateral TV", color=C_CYAN, fontsize=11.0, fontweight="bold", ha="center", zorder=10)
        ax.text(12.97, 3.25, "Radii: 50 / 200 / 600 / 1200 m", color=MUTED, fontsize=9.5, ha="center", zorder=10)
        ax.text(12.97, 2.55, r"$\alpha(x) = \tanh(\kappa\,\eta)\cdot\tanh(\kappa_s\,\bar{\tau}_{\mathrm{soil}})$",
                color=TEXT, fontsize=11.2, fontweight="bold", ha="center", zorder=10)
        ax.text(12.97, 1.82, "1D Column ⇒ η = 0 ⇒ α = 0.0", color=C_GREEN, fontsize=10.2, fontweight="bold", ha="center", zorder=10)

    return fig


# ── SCENE 4: 2D Backbone — SeisCNO2Dv4 ────────────────────────────────────────
def render_scene4(beat: int, phase: float = 0.0):
    fig, ax = new_canvas("SCENE 04", "2D Backbone — SeisCNO2Dv4", 4)

    # Beat 1: Exact Z2 Mirror Equivariance wrapper on left
    a1 = 1.0 if beat == 1 else 0.82
    draw_box(ax, 0.55, 1.15, 3.55, 6.70, edge=C_CYAN if beat == 1 else BORDER, fill=PANEL, alpha=a1)
    ax.text(2.32, 7.50, r"Exact $Z_2$ Equivariance", color=C_CYAN, fontsize=12.8, fontweight="bold", ha="center", alpha=a1)
    ax.text(2.32, 7.12, "ParityEquivariantWrapper", color=MUTED, fontsize=9.5, ha="center", alpha=a1)

    # Original vs Mirrored 2D variable profile
    draw_2d_variable_profile(ax, 0.88, 5.45, 2.88, 1.25, kind="wedge", label_soil=False, alpha=a1)
    ax.text(2.32, 5.20, r"$u(x)$", color=TEXT, fontsize=11, fontweight="bold", ha="center", alpha=a1)
    # Mirror axis
    ax.plot([2.32, 2.32], [4.42, 4.92], color=C_2D, lw=1.8, ls=":", alpha=a1)
    ax.text(2.32, 4.67, "Flip x, −∂x", color=C_2D, fontsize=9.5, fontweight="bold", ha="center",
            bbox=dict(facecolor=PANEL, edgecolor="none", pad=1.5), alpha=a1)
    # Flipped 2D profile
    nx_f, nz_f = 120, 48
    xs_f = np.linspace(0, 1, nx_f)
    zs_f = np.linspace(0, 1, nz_f)
    XX_f, ZZ_f = np.meshgrid(1.0 - xs_f, zs_f)
    var_f = 0.42 * np.sin(2 * np.pi * (2.3 * XX_f + 1.1 * ZZ_f) + 0.4) + 0.30 * np.cos(2 * np.pi * (4.7 * XX_f - 1.8 * ZZ_f) + 1.2)
    iface_f = 0.22 + 0.52 * (1.0 - xs_f) + 0.05 * np.sin(2 * np.pi * 3.0 * (1.0 - xs_f))
    in_s = ZZ_f < iface_f[None, :]
    st = np.clip(0.5 + 0.38 * var_f + 0.22 * ZZ_f, 0.0, 1.0)
    rgb_f = np.clip(np.stack([
        np.where(in_s, 0.08 + 0.14 * (1.0 - st), 0.10 + 0.03 * var_f),
        np.where(in_s, 0.20 + 0.42 * (1.0 - st), 0.14 + 0.03 * var_f),
        np.where(in_s, 0.34 + 0.46 * (1.0 - st), 0.22 + 0.04 * var_f),
    ], axis=-1), 0.0, 1.0)
    ax.imshow(rgb_f, extent=[0.88, 3.76, 3.05, 4.30], origin="upper", aspect="auto", alpha=a1, zorder=2.5)
    xw = 0.88 + xs_f * 2.88
    ax.plot(xw, 4.30 - iface_f * 1.25, color=C_CYAN, lw=1.8, alpha=a1, zorder=4)
    ax.plot([0.88, 3.76], [4.30, 4.30], color=TEXT, lw=1.6, alpha=a1, zorder=5)
    ax.text(2.32, 2.80, r"$R_x u(x)$", color=TEXT, fontsize=11, fontweight="bold", ha="center", alpha=a1)

    draw_box(ax, 0.80, 1.45, 3.05, 1.05,
             title=r"$y = \frac{1}{2}[f(u) + R_x f(R_x u)]$",
             subtitle="Reynolds Symmetrization",
             edge=C_GREEN, fill=PANEL_ALT, title_size=11.0, sub_size=9.2, alpha=a1)

    # Beat 2: Multi-Resolution U-Net + HFS Skips
    if beat >= 2:
        draw_arrow(ax, 4.18, 4.65, 4.65, 4.65, color=C_CYAN, lw=2.2)
        draw_box(ax, 4.72, 1.15, 7.65, 6.70, edge=C_2D if beat in (2, 3) else BORDER, fill=PANEL)
        ax.text(8.54, 7.52, "Multi-Scale CNO U-Net + HFS Skips", color=TEXT, fontsize=13.0, fontweight="bold", ha="center")

        # Levels: 1m, 2m, 4m, 8m, 16m
        levels = [
            ("1 m", 6.55, C_2D, True),
            ("2 m", 5.30, C_2D_LT, True),
            ("4 m", 4.05, C_CYAN, True),
            ("8 m", 2.85, C_1D, False),
            ("16 m", 1.68, C_1D, False),
        ]
        for idx, (lbl, yy, col, has_hfs) in enumerate(levels):
            # Encoder node
            ex = 5.05 + idx * 0.42
            ew = 1.15
            draw_box(ax, ex, yy, ew, 0.62, title=f"e{idx} ({lbl})", edge=col, fill=PANEL_ALT,
                     title_size=9.8, lw=1.5)
            # Decoder node (except 16m bottleneck)
            if idx < 4:
                dx = 10.95 - idx * 0.42
                draw_box(ax, dx, yy, ew, 0.62, title=f"d{idx} ({lbl})", edge=col, fill=PANEL_ALT,
                         title_size=9.8, lw=1.5)
                # Down/up vertical arrows
                if idx < 3:
                    draw_arrow(ax, ex + ew / 2, yy - 0.02, ex + 0.42 + ew / 2, levels[idx + 1][1] + 0.64,
                               color=MUTED, lw=1.4, mutation_scale=10)
                    draw_arrow(ax, dx - 0.42 + ew / 2, levels[idx + 1][1] + 0.64, dx + ew / 2, yy - 0.02,
                               color=MUTED, lw=1.4, mutation_scale=10)
                # HFS Skip Connection
                if has_hfs:
                    mid_x = 0.5 * (ex + ew + dx)
                    draw_arrow(ax, ex + ew + 0.04, yy + 0.31, mid_x - 0.92, yy + 0.31, color=C_2D, lw=1.8, mutation_scale=10)
                    draw_box(ax, mid_x - 0.88, yy + 0.04, 1.76, 0.54,
                             title="HFS Skip", subtitle=r"$x + \gamma_{\mathrm{hi}}(x - \bar{x}_{3\times 3})$",
                             edge=C_2D, fill="#2A1810", title_color=C_2D_LT, sub_color=TEXT,
                             title_size=8.8, sub_size=7.6, lw=1.4)
                    draw_arrow(ax, mid_x + 0.92, yy + 0.31, dx - 0.04, yy + 0.31, color=C_2D, lw=1.8, mutation_scale=10)
                else:
                    draw_arrow(ax, ex + ew + 0.06, yy + 0.31, dx - 0.06, yy + 0.31, color=DIM, lw=1.4, ls="--", mutation_scale=10)
            else:
                # 16m bottleneck connects from e3 to d3
                draw_arrow(ax, 5.05 + 3 * 0.42 + ew / 2, 2.83, ex + ew / 2, yy + 0.64, color=MUTED, lw=1.4, mutation_scale=10)
                draw_arrow(ax, ex + ew + 0.05, yy + 0.31, 10.95 - 3 * 0.42 + ew / 2, 2.83, color=MUTED, lw=1.4, mutation_scale=10)

    # Beat 3: SC-NO Train-and-Unroll Scattering (4m fine + 16m coarse)
    if beat >= 3:
        # Highlight 4m fine scattering (resolves >= 8m, ~10 Hz in 100 m/s soil)
        k_val = [2, 3, 4][int(phase * 3) % 3]
        draw_box(ax, 10.22, 4.74, 2.02, 0.48,
                 title=f"Fine SC-NO (K={k_val})", subtitle="4m → λ ≥ 8m (10 Hz)",
                 edge=C_CYAN, fill="#0D2A36", title_color=C_CYAN, sub_color=TEXT,
                 title_size=8.4, sub_size=7.3, lw=1.7, zorder=9)
        draw_arrow(ax, 10.68, 4.72, 10.68, 4.68, color=C_CYAN, lw=1.4, mutation_scale=9, zorder=10)
        # Highlight 16m coarse scattering
        draw_box(ax, 8.20, 1.62, 2.85, 0.72,
                 title="Coarse SC-NO (K=2→3→4)", subtitle="16m Long-Range Modes",
                 edge=C_PURPLE, fill="#1E1736", title_color=C_PURPLE, sub_color=TEXT,
                 title_size=9.2, sub_size=8.2, lw=1.8, zorder=9)

    # Beat 4: Multi-Resolution Surface Latents (z_high, z_mid, z_low)
    if beat >= 4:
        draw_box(ax, 12.75, 1.15, 2.70, 6.70, edge=C_GREEN, fill=PANEL)
        ax.text(14.10, 7.50, "Surface Latents", color=C_GREEN, fontsize=12.5, fontweight="bold", ha="center")

        outs = [
            (r"$z_{\mathrm{high}}$", "1 m Fine (2C)", 6.25, C_2D, 6.86),
            (r"$z_{\mathrm{mid}}$", "2 m Mid (C)", 4.65, C_2D_LT, 5.61),
            (r"$z_{\mathrm{low}}$", "4 m Coarse (C)", 3.05, C_CYAN, 4.36),
        ]
        for lbl, sub, oy, col, src_y in outs:
            draw_box(ax, 13.02, oy, 2.16, 0.92, title=lbl, subtitle=sub,
                     edge=col, fill=PANEL_ALT, title_color=col, sub_color=TEXT, title_size=13.5, sub_size=9.2)
            draw_arrow(ax, 12.22, src_y, 12.98, oy + 0.46, color=col, lw=2.0, mutation_scale=12)

        draw_box(ax, 13.02, 1.50, 2.16, 1.05,
                 title="1D Coupling", subtitle="Dilations 1,4,16,64",
                 edge=C_GREEN, fill="#0D2620", title_color=C_GREEN, sub_color=TEXT, title_size=10.5, sub_size=8.8)
        draw_arrow(ax, 14.10, 3.00, 14.10, 2.60, color=C_GREEN, lw=2.0)

    return fig


# ── SCENE 5: Joint (x, f) Surface-Wave Sheet ──────────────────────────────────
def render_scene5(beat: int, phase: float = 0.0):
    fig, ax = new_canvas("SCENE 05", "Joint (x, f) Surface-Wave Sheet", 5)

    # Beat 1: Lift 1D surface latents onto uniform 5m (x, f) sheet
    a1 = 1.0 if beat == 1 else 0.85
    draw_box(ax, 0.55, 1.15, 3.30, 6.70, edge=C_CYAN if beat == 1 else BORDER, fill=PANEL, alpha=a1)
    ax.text(2.20, 7.50, "1D Surface Latents", color=C_CYAN, fontsize=12.5, fontweight="bold", ha="center", alpha=a1)
    draw_box(ax, 0.82, 5.85, 2.76, 1.15,
             title=r"$(z_{\mathrm{high}}, z_{\mathrm{mid}}, z_{\mathrm{low}})$",
             subtitle="1 m → Uniform 5 m Grid",
             edge=C_CYAN, fill=PANEL_ALT, title_size=11.0, sub_size=9.2, alpha=a1)
    draw_box(ax, 0.82, 4.15, 2.76, 1.25,
             title="Frequency Harmonics",
             subtitle=r"$\log(f/f_0)$, $\sin/\cos(\phi)$",
             edge=C_2D, fill=PANEL_ALT, title_size=10.8, sub_size=9.2, alpha=a1)

    # Beat 3: Effective f0_eff(x) card inside left/bottom
    if beat >= 3:
        draw_box(ax, 0.82, 1.48, 2.76, 2.20,
                 title=r"Effective $f_{0,\mathrm{eff}}(x)$",
                 subtitle=r"$\min(f_0, e^{\mathrm{box}_{500\mathrm{m}}(\log f_0)})$" + "\nStiff Zones Inherit\nAdjacent Soft Modes",
                 edge=C_GREEN, fill="#0D2620", title_color=C_GREEN, sub_color=TEXT,
                 title_size=10.8, sub_size=8.6)

    # Beat 2: 2D (x, f) Surface-Wave Sheet visualization
    if beat >= 2:
        draw_arrow(ax, 3.92, 5.55, 4.48, 5.55, color=C_CYAN, lw=2.3)
        draw_box(ax, 4.55, 1.15, 7.15, 6.70, edge=C_2D if beat == 2 else C_PURPLE, fill=PANEL)
        ax.text(8.12, 7.52, "Uniform 5 m  (x, f)  Sheet", color=C_2D, fontsize=13.5, fontweight="bold", ha="center")

        # Render synthetic 2D (x, f) dispersion + standing-wave checkerboard
        xax = fig.add_axes([0.325, 0.34, 0.37, 0.44], facecolor=PANEL_ALT)
        nx, nf = 140, 100
        xg = np.linspace(-1, 1, nx)
        fg = np.linspace(0.2, 10.0, nf)
        XX, FF = np.meshgrid(xg, fg)
        env = np.exp(-(XX / 0.68) ** 4)
        # Dispersion curve + standing-wave checkerboard
        checker = np.cos(7.5 * XX) * np.sin(1.4 * FF - 2.0 * np.pi * phase)
        disp = np.exp(-((FF - (1.8 + 4.5 * XX ** 2)) / 0.85) ** 2) * np.cos(10.0 * XX - 2.0 * np.pi * phase)
        sheet_img = env * (0.65 * checker + 0.95 * disp)
        xax.imshow(sheet_img, origin="lower", aspect="auto", cmap="RdBu_r",
                   extent=[-750, 750, 0.2, 10.0], vmin=-1.3, vmax=1.3)
        xax.set_xlabel("Surface Position x [m]  (5 m stride)", fontsize=9.5, color=MUTED)
        xax.set_ylabel("Frequency f [Hz]", fontsize=9.5, color=MUTED)
        xax.tick_params(labelsize=8.5)
        xax.text(0, 8.8, "Standing-Wave Checkerboards", color=TEXT, fontsize=9.8, fontweight="bold",
                 ha="center", bbox=dict(facecolor=BG, edgecolor=C_2D, alpha=0.82, pad=2.5))
        xax.text(-350, 2.3, "Dispersion Curves", color=C_CYAN, fontsize=9.2, fontweight="bold",
                 ha="center", bbox=dict(facecolor=BG, edgecolor=C_CYAN, alpha=0.82, pad=2.0))

        # Operators bar below sheet
        draw_box(ax, 4.82, 1.42, 2.10, 1.05, title="Dilated Convs", subtitle="Replicate Pad\ndx=1..32 (>315m)",
                 edge=C_2D, fill=PANEL_ALT, title_color=C_2D_LT, sub_color=TEXT, title_size=10.0, sub_size=8.2)
        draw_box(ax, 7.08, 1.42, 2.10, 1.05, title="ChannelRMSNorm", subtitle="Per-Pixel Norm\nZero Leakage",
                 edge=C_CYAN, fill=PANEL_ALT, title_color=C_CYAN, sub_color=TEXT, title_size=10.0, sub_size=8.2)
        draw_box(ax, 9.34, 1.42, 2.10, 1.05, title="Axial Attention", subtitle=r"$-\gamma_h |x_i - x_j|$" + "\nLong-Range Coupling",
                 edge=C_PURPLE, fill=PANEL_ALT, title_color=C_PURPLE, sub_color=TEXT, title_size=10.0, sub_size=8.2)

    # Beat 4: Query arbitrary station coordinates AFTER propagation
    if beat >= 4:
        draw_arrow(ax, 11.76, 4.95, 12.38, 4.95, color=C_GREEN, lw=2.5)
        draw_box(ax, 12.45, 1.15, 3.00, 6.70, edge=C_GREEN, fill=PANEL)
        ax.text(13.95, 7.50, "Arbitrary Query", color=C_GREEN, fontsize=12.8, fontweight="bold", ha="center")
        ax.text(13.95, 7.12, "After 2D Propagation", color=MUTED, fontsize=9.5, ha="center")

        # Vertical sample lines icon
        for qi, qx in enumerate([12.85, 13.45, 14.20, 14.95]):
            ax.plot([qx, qx], [4.35, 6.65], color=C_GREEN, lw=2.0, ls="--", zorder=5)
            ax.scatter([qx], [6.65], s=50, color=C_2D, edgecolor=TEXT, zorder=6)
            ax.text(qx, 4.05, f"q{qi+1}", color=TEXT, fontsize=9.5, fontweight="bold", ha="center")

        draw_box(ax, 12.72, 1.55, 2.46, 1.95,
                 title=r"$g_{\mathrm{xf}}(q_k, f)$",
                 subtitle="Linear Sample\nQuery-Set Invariant\nAny Width",
                 edge=C_GREEN, fill="#0D2620", title_color=C_GREEN, sub_color=TEXT,
                 title_size=13.0, sub_size=9.2)

    return fig


# ── SCENE 6: Dimensionless Warped Readout (MODULAR for A1–A4 Ablations) ───────
READOUT_MODES = {
    "baseline": {
        "badge": "MODULAR: BASELINE",
        "slot_title": "Single Unified Band",
        "slot_sub": "0.1 – 10 Hz Joint (x, f)\n(A1–A4 Slot Ready)",
        "slot_color": C_PURPLE,
    },
    "a1_hard2p5": {
        "badge": "ABLATION A1: HARD 2.5 Hz",
        "slot_title": "Hard Band Split",
        "slot_sub": "Low < 2.5 Hz | High ≥ 2.5 Hz",
        "slot_color": C_2D,
    },
    "a2_smooth2p5": {
        "badge": "ABLATION A2: SMOOTH 2.5 Hz",
        "slot_title": "Sigmoid Blend @ 2.5 Hz",
        "slot_sub": "Smooth + Overlap Reg",
        "slot_color": C_CYAN,
    },
    "a3_adaptive_f0": {
        "badge": "ABLATION A3: ADAPTIVE f0",
        "slot_title": "Site-Adaptive Split",
        "slot_sub": r"$f_c(x) = \mathrm{clip}(2.5 f_{0,\mathrm{eff}})$",
        "slot_color": C_GREEN,
    },
    "a4_threeband": {
        "badge": "ABLATION A4: THREE-BAND",
        "slot_title": "3-Band Hierarchy",
        "slot_sub": "< 0.4 Hz | Mid | > 2.5 Hz",
        "slot_color": C_PURPLE,
    },
}


def render_scene6(beat: int, phase: float = 0.0, readout_mode: str = "baseline"):
    cfg = READOUT_MODES.get(readout_mode, READOUT_MODES["baseline"])
    fig, ax = new_canvas("SCENE 06", "Dimensionless Warped Readout", 6)

    # Modular status pill (top right below dots)
    draw_box(ax, 11.45, 7.56, 3.98, 0.44, title=cfg["badge"],
             edge=cfg["slot_color"], fill=PANEL_ALT, title_color=cfg["slot_color"],
             title_size=9.5, lw=1.4, radius=0.08)

    # Beat 1: Dimensionless f / f0 coordinate & Frequency Warp
    a1 = 1.0 if beat == 1 else 0.85
    draw_box(ax, 0.55, 4.35, 6.85, 3.05, edge=C_CYAN if beat == 1 else BORDER, fill=PANEL, alpha=a1)
    ax.text(0.85, 7.05, r"Dimensionless $f / f_0(x)$ Frequency Warp",
            color=C_CYAN, fontsize=12.8, fontweight="bold", alpha=a1)

    wax = fig.add_axes([0.07, 0.515, 0.36, 0.195], facecolor=PANEL_ALT)
    u = np.linspace(0.2, 6.0, 200)
    prior_u = 1.15 * np.exp(-((u - 1.0) / 0.25) ** 2) + 0.55 * np.exp(-((u - 3.0) / 0.35) ** 2)
    shift = 0.14 * np.sin(phase * 2 * np.pi) + 0.22
    warped_u = 1.25 * np.exp(-((u - (1.0 + shift)) / 0.27) ** 2) + 0.65 * np.exp(-((u - (3.0 + shift * 1.4)) / 0.38) ** 2)
    wax.plot(u, prior_u, color=C_1D, lw=2.0, ls="--")
    wax.plot(u, warped_u, color=C_2D, lw=2.4)
    wax.annotate("", xy=(1.0 + shift, 1.25), xytext=(1.0, 1.15),
                 arrowprops=dict(arrowstyle="->", color=C_CYAN, lw=2.0))
    wax.set_xlim(0.2, 5.5)
    wax.set_ylim(-0.05, 1.55)
    wax.set_xlabel(r"$f / f_0(x)$", fontsize=9.5, color=MUTED)
    wax.set_ylabel("log |TF|", fontsize=9.0, color=MUTED)
    wax.tick_params(labelsize=8.0)
    wax.grid(True, color=BORDER, alpha=0.35)
    wax.text(1.75, 1.32, r"Monotone $\phi_x(f)$", color=C_CYAN, fontsize=9.2, fontweight="bold")

    # Beat 2: Quasistatic Low-Frequency Gate
    if beat >= 2:
        a2 = 1.0 if beat == 2 else 0.85
        draw_box(ax, 7.80, 4.35, 7.65, 3.05, edge=C_GREEN if beat == 2 else BORDER, fill=PANEL, alpha=a2)
        ax.text(8.10, 7.05, r"Quasistatic Low-Freq Gate  $\gamma_{\mathrm{low}}(x, f)$",
                color=C_GREEN, fontsize=12.8, fontweight="bold", alpha=a2)

        qax = fig.add_axes([0.525, 0.515, 0.24, 0.195], facecolor=PANEL_ALT)
        ff = np.logspace(-1.2, 1.0, 200)
        f_cut = 0.22 * 1.0
        r2 = (ff / f_cut) ** 2
        g_low = r2 / (1.0 + r2)
        qax.semilogx(ff, g_low, color=C_GREEN, lw=2.6)
        qax.axvline(f_cut, color=MUTED, ls=":", lw=1.2)
        qax.set_xlim(0.06, 10.0)
        qax.set_ylim(-0.08, 1.12)
        qax.set_xlabel(r"$f / f_{0,\mathrm{eff}}$", fontsize=9.0, color=MUTED)
        qax.set_ylabel(r"$\gamma_{\mathrm{low}}$", fontsize=9.5, color=C_GREEN)
        qax.tick_params(labelsize=8.0)
        qax.grid(True, which="both", color=BORDER, alpha=0.3)
        qax.text(0.11, 0.55, r"$g \to 0$", color=C_GREEN, fontsize=9.2, fontweight="bold")

        draw_box(ax, 12.60, 4.78, 2.55, 1.95,
                 title=r"$\frac{(f/f_{\mathrm{cut}})^2}{1 + (f/f_{\mathrm{cut}})^2}$",
                 subtitle=r"$f_{\mathrm{cut}} = 0.22\,f_{0,\mathrm{eff}}$" + "\nExact Static Limit",
                 edge=C_GREEN, fill=PANEL_ALT, title_color=TEXT, sub_color=C_GREEN,
                 title_size=12.0, sub_size=8.8, alpha=a2)

    # Beat 3: Zero-Init Residual + alpha(x) Gate Fusion
    if beat >= 3:
        draw_box(ax, 0.55, 0.90, 9.75, 3.05, edge=C_2D, fill=PANEL, zorder=1)
        ax.text(0.85, 3.60, "Zero-Init Gated Fusion", color=C_2D, fontsize=13.0, fontweight="bold", zorder=10)

        draw_box(ax, 0.85, 1.45, 2.35, 1.72,
                 title=r"$\log|\mathrm{TF}_{1\mathrm{D}}|$", subtitle="1D Prior Base",
                 edge=C_1D, fill=PANEL_ALT, title_color=C_1D, sub_color=MUTED, title_size=13.0, sub_size=9.5, zorder=4)
        ax.text(3.55, 2.31, "+", color=TEXT, fontsize=22, fontweight="bold", ha="center", va="center", zorder=10)
        draw_box(ax, 3.90, 1.45, 2.75, 1.72,
                 title=r"$\alpha(x)\cdot\gamma_{\mathrm{low}}\cdot g$",
                 subtitle="Zero-Init Residual",
                 edge=C_2D, fill="#2A1810", title_color=C_2D_LT, sub_color=TEXT, title_size=12.5, sub_size=9.5, zorder=4)
        ax.text(7.00, 2.31, "=", color=TEXT, fontsize=22, fontweight="bold", ha="center", va="center", zorder=10)
        draw_box(ax, 7.35, 1.45, 2.65, 1.72,
                 title=r"$\log|\mathrm{TF}_{\mathrm{pred}}|$", subtitle="Exact 1D Limit",
                 edge=C_GREEN, fill="#0D2620", title_color=C_GREEN, sub_color=TEXT, title_size=13.0, sub_size=9.5, zorder=4)

    # Beat 4: Modular A1–A4 Band-Split Slot
    if beat >= 4:
        draw_box(ax, 10.70, 0.90, 4.75, 3.05, edge=cfg["slot_color"], fill=PANEL, lw=2.2, zorder=1)
        ax.text(13.07, 3.60, "Modular Head Slot (A1–A4)", color=cfg["slot_color"],
                fontsize=12.0, fontweight="bold", ha="center", zorder=10)
        draw_box(ax, 11.05, 1.45, 4.05, 1.72,
                 title=cfg["slot_title"], subtitle=cfg["slot_sub"],
                 edge=cfg["slot_color"], fill=PANEL_ALT, title_color=TEXT, sub_color=MUTED,
                 title_size=12.5, sub_size=9.8, zorder=4)
        draw_arrow(ax, 10.64, 2.31, 10.35, 2.31, color=cfg["slot_color"], lw=2.2, zorder=10)

    return fig


# ── SCENE 7: Closing Synthesis — Return to the Basin ──────────────────────────
def render_scene7(beat: int, phase: float = 0.0):
    fig, ax = new_canvas("SCENE 07", "SeisOperatorV3 (v4) — End-to-End Architecture", 7)

    # Top: Compact pipeline flow strip (all stages connected)
    stages = [
        ("S0 Pretrain", "AREALS + GeoPT", C_CYAN),
        ("Invariants", "No x/W, α(x)", C_GREEN),
        ("SeisCNO2Dv4", "Z2 + HFS + SC-NO", C_2D),
        ("5m (x, f) Sheet", "Convs + Axial Attn", C_PURPLE),
        ("Warped Readout", "f/f0 + γ_low", C_2D_LT),
    ]
    sx = 0.55
    bw = 2.68
    gap = 0.37
    for i, (t, s, col) in enumerate(stages):
        draw_box(ax, sx, 6.55, bw, 1.15, title=t, subtitle=s,
                 edge=col, fill=PANEL_ALT, title_color=col, sub_color=TEXT,
                 title_size=11.5, sub_size=9.0, lw=1.8)
        if i < len(stages) - 1:
            draw_arrow(ax, sx + bw + 0.04, 7.12, sx + bw + gap - 0.04, 7.12, color=TEXT, lw=1.8, mutation_scale=12)
        sx += bw + gap

    # Bottom: Return to the 2D spatially variable subsurface, now understood
    draw_box(ax, 0.55, 0.90, 14.90, 5.20, edge=C_CYAN, fill=PANEL)

    # Wide 2D spatially variable profile on left
    draw_2d_variable_profile(ax, 0.95, 1.85, 7.20, 3.65, kind="hetero",
                             show_1d=True, show_2d_waves=True, phase=phase,
                             show_width_bar=True, width_label="Zero-Shot Widths: 500 m → 2500+ m")
    ax.text(4.55, 5.75, "2D Spatially Variable Subsurface", color=TEXT, fontsize=13.0, fontweight="bold", ha="center")

    # Reconstructed spectrum on right
    if beat >= 2:
        eax = fig.add_axes([0.575, 0.175, 0.36, 0.42], facecolor=PANEL_ALT)
        f = np.logspace(-0.8, 1.0, 260)
        tf_1d = 0.25 + 1.10 * np.exp(-((np.log10(f) - np.log10(0.8)) / 0.17) ** 2) \
                + 0.50 * np.exp(-((np.log10(f) - np.log10(2.4)) / 0.15) ** 2)
        tf_2d = tf_1d + 0.55 * np.exp(-((np.log10(f) - np.log10(1.25)) / 0.15) ** 2) \
                + 0.32 * np.sin(3.5 * np.log10(f / 0.6)) * np.clip((f - 0.5) / 2.0, 0, 1)
        eax.semilogx(f, tf_1d, color=C_1D, lw=2.0, ls="--", label="1D Prior")
        eax.semilogx(f, tf_2d, color=C_CYAN, lw=3.2, alpha=0.75, label="2D FE Truth")
        eax.semilogx(f, tf_2d + 0.025 * np.sin(10 * f), color=C_2D, lw=2.0, ls="-", label="SeisOperatorV3 (v4)")
        eax.set_xlim(0.16, 10.0)
        eax.set_ylim(-0.1, 2.2)
        eax.set_xlabel("Frequency f [Hz]", fontsize=9.5, color=MUTED)
        eax.set_ylabel("log |TF(x, f)|", fontsize=9.5, color=MUTED)
        eax.grid(True, which="both", color=BORDER, alpha=0.35)
        eax.tick_params(labelsize=8.5)
        eax.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=BORDER, fontsize=9.0, labelcolor=TEXT)
        eax.set_title("1D Prior + α(x)·g(x, f)", color=C_2D_LT, fontsize=11.5, fontweight="bold", pad=8)

    return fig


# ── Scene Registry ────────────────────────────────────────────────────────────
SCENES = {
    1: ("s01_problem", 4, 12.0, render_scene1),
    2: ("s02_pretrain_s0", 4, 12.0, render_scene2),
    3: ("s03_invariants_gate", 4, 12.0, render_scene3),
    4: ("s04_cno_v4_backbone", 4, 14.0, render_scene4),
    5: ("s05_joint_xf_sheet", 4, 14.0, render_scene5),
    6: ("s06_warped_readout", 4, 12.0, render_scene6),
    7: ("s07_closing", 2, 8.0, render_scene7),
}


def fig_to_pil(fig) -> Image.Image:
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape((h, w, 4))
    img = Image.fromarray(buf).convert("RGB")
    plt.close(fig)
    return img


def render_plates(out_dir: Path, scene_ids: list[int], readout_mode: str) -> list[Path]:
    plates_dir = out_dir / "plates"
    plates_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for sid in scene_ids:
        slug, n_beats, _, fn = SCENES[sid]
        for b in range(1, n_beats + 1):
            if sid == 6:
                fig = fn(b, phase=0.25, readout_mode=readout_mode)
                suffix = "" if readout_mode == "baseline" else f"_{readout_mode}"
                p = plates_dir / f"{slug}{suffix}_b{b:02d}.png"
            else:
                fig = fn(b, phase=0.25)
                p = plates_dir / f"{slug}_b{b:02d}.png"
            fig.savefig(p, dpi=120, facecolor=BG)
            plt.close(fig)
            saved.append(p)
            print(f"[plate] {p.name}")
    return saved


def render_animated_previews(out_dir: Path, scene_ids: list[int], readout_mode: str,
                             fps: int = 8, make_mp4: bool = False) -> None:
    prev_dir = out_dir / "previews"
    prev_dir.mkdir(parents=True, exist_ok=True)
    has_ffmpeg = shutil.which("ffmpeg") is not None

    for sid in scene_ids:
        slug, n_beats, dur_s, fn = SCENES[sid]
        frames_per_beat = max(4, int(round((dur_s / n_beats) * fps)))
        imgs = []
        for b in range(1, n_beats + 1):
            for k in range(frames_per_beat):
                ph = k / float(frames_per_beat)
                fig = fn(b, phase=ph, readout_mode=readout_mode) if sid == 6 else fn(b, phase=ph)
                img = fig_to_pil(fig)
                # Downscale animated webp preview slightly (960x540) to keep size crisp & compact
                imgs.append(img.resize((960, 540), Image.Resampling.LANCZOS) if not make_mp4 else img)

        suffix = "" if (sid != 6 or readout_mode == "baseline") else f"_{readout_mode}"
        webp_path = prev_dir / f"{slug}{suffix}.webp"
        imgs[0].save(
            webp_path,
            save_all=True,
            append_images=imgs[1:],
            duration=int(round(1000 / fps)),
            loop=0,
            quality=85,
        )
        print(f"[webp]  {webp_path.name} ({len(imgs)} frames @ {fps} fps)")

        if make_mp4 and has_ffmpeg:
            tmp_frames = prev_dir / f"_tmp_{slug}"
            tmp_frames.mkdir(exist_ok=True)
            for idx, im in enumerate(imgs):
                im.save(tmp_frames / f"f_{idx:05d}.png")
            mp4_path = prev_dir / f"{slug}{suffix}.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-framerate", str(fps),
                "-i", str(tmp_frames / "f_%05d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                str(mp4_path),
            ], check=True)
            shutil.rmtree(tmp_frames)
            print(f"[mp4]   {mp4_path.name}")


def render_contact_sheet(out_dir: Path, readout_mode: str) -> Path:
    """Render a 7-panel contact sheet showing the final beat of each scene."""
    plates_dir = out_dir / "plates"
    tiles = []
    for sid in range(1, 8):
        slug, n_beats, _, _ = SCENES[sid]
        suffix = "" if (sid != 6 or readout_mode == "baseline") else f"_{readout_mode}"
        p = plates_dir / f"{slug}{suffix}_b{n_beats:02d}.png"
        if p.exists():
            tiles.append(Image.open(p).resize((640, 360), Image.Resampling.LANCZOS))
    if not tiles:
        return out_dir / "storyboard_overview.png"

    cols = 2
    rows = math.ceil(len(tiles) / cols)
    sheet = Image.new("RGB", (cols * 640 + 30, rows * 360 + 20 * (rows + 1)), (11, 17, 32))
    for i, im in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(im, (10 + c * 650, 20 + r * 380))
    out_p = out_dir / "storyboard_overview.png"
    sheet.save(out_p)
    print(f"[sheet] {out_p.name}")
    return out_p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--scenes", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6, 7])
    ap.add_argument("--readout-mode", choices=list(READOUT_MODES.keys()), default="baseline")
    ap.add_argument("--plates", action="store_true", help="Render 1920x1080 beat plates")
    ap.add_argument("--animate", action="store_true", help="Render animated WebP previews")
    ap.add_argument("--mp4", action="store_true", help="Also encode H.264 MP4s (requires ffmpeg)")
    ap.add_argument("--fps", type=int, default=8)
    args = ap.parse_args()

    if not (args.plates or args.animate or args.mp4):
        args.plates = True
        args.animate = True

    if args.plates:
        render_plates(args.out, args.scenes, args.readout_mode)
    if args.animate or args.mp4:
        render_animated_previews(args.out, args.scenes, args.readout_mode, fps=args.fps, make_mp4=args.mp4)
    if args.plates:
        render_contact_sheet(args.out, args.readout_mode)


if __name__ == "__main__":
    main()
