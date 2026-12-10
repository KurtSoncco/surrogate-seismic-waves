#!/usr/bin/env python3
"""Generate publication-grade Soil Dynamics and Earthquake Engineering (SDEE) figures & tables.

Paper Title:
  Physics-Constrained Residual Neural Operators for 2D Site Response in Spatially Variable Soils
Models:
  - GSR-ResNO (base operator, S2)
  - GSR-ResNO-FM (flow-matching refiner, S3)

Notation (see sdee_paper/NOMENCLATURE.md):
  - Co-located 2D-to-1D log-correction at station x:
      Delta_TF(x, f) = ln(|TF_2D(x, f)| / |TF_1D(x, f)|)
      |TF_2D(x, f)| = |TF_1D(x, f)| * exp(Delta_TF(x, f))
  - Prediction log-residual:
      eps_Delta(x, f) = hat(Delta_TF)(x, f) - Delta_TF(x, f) = ln(hat(|TF|)(x, f) / |TF_2D|(x, f))

Color standards:
  - 2D fields (Fabio Crameri, cmcrameri.cm):
      Vs(x, z)       -> cmc.batlow
      |TF(x, f)|     -> cmc.lajolla (LogNorm)
      Delta_TF(x, f) -> cmc.vik (diverging, centered at 0)
      eps_Delta(x,f) -> cmc.broc (diverging, centered at 0)
  - 1D curves / bars: Okabe-Ito colorblind-safe palette + distinct linestyles/markers.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cmcrameri.cm as cmc
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import torch

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
REPO = VARDOMAIN_DIR.parents[1]
CASE7A_DIR = REPO / "experiments" / "case7a"
for _p in (str(VARDOMAIN_DIR), str(CASE7A_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data import Cache  # noqa: E402
from v3.eval_expanded_suite import konno_ohmachi_matrix  # noqa: E402
from v3.eval_v3 import load_v3_checkpoint  # noqa: E402
from v3.plot_v3_diagnostics import _edges, predict_external, predict_manifold_samples  # noqa: E402

MM_TO_IN = 1.0 / 25.4
W_DOUBLE = 190.0 * MM_TO_IN
BOX_SDEE_ROOT = Path("/mnt/box/GIG Lab - UC Berkeley/Projects/Neural Operator/sdee_paper")

# Distinct Fabio Crameri Scientific Colour Maps for 2D fields
CMAP_VS = cmc.batlow
CMAP_TF = cmc.lajolla
CMAP_DELTA = cmc.vik
CMAP_ERR = cmc.broc

# Okabe-Ito colorblind-safe palette for 1D series / bars
C_FE = "#000000"
C_COL = "#7F7F7F"
C_S2 = "#0072B2"
C_S3 = "#D55E00"
C_TORO = "#E69F00"
C_PASS = "#CC79A7"
C_PRET = "#009E73"
C_PRET_LT = "#56B4E9"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.1,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {stem}.png and {stem}.pdf", flush=True)


def despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.14, y: float = 1.04) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=9.0, fontweight="bold", va="bottom", ha="left")


def fig1_problem_and_runtime(out_dir: Path, timing_csv: Path) -> None:
    """Fig. 1: Spatially variable 2D soil problem setup + co-located Delta_TF formulation & runtime."""
    fig = plt.figure(figsize=(W_DOUBLE, 76 * MM_TO_IN))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.28)

    # (a) 2D spatially variable soil schematic (intra-layer heterogeneity + non-horizontal interface)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(0, 1)
    ax0.set_ylim(0, 1)
    ax0.axis("off")

    # Half-space bedrock
    ax0.add_patch(patches.Rectangle((0.04, 0.14), 0.92, 0.72, facecolor="#E2E8F0", edgecolor="#334155", lw=0.9))
    # Non-horizontal / undulating soil-rock interface + intra-layer heterogeneous soil
    bx = np.linspace(0.04, 0.96, 160)
    bz = 0.62 - 0.18 * np.sin(np.pi * (bx - 0.15) / 0.75) * np.exp(-((bx - 0.52) / 0.34) ** 2) - 0.06 * (bx - 0.04)
    bz = np.clip(bz, 0.36, 0.72)
    soil_pts = np.vstack([np.column_stack([bx, bz]), [[0.96, 0.86], [0.04, 0.86]]])
    ax0.add_patch(patches.Polygon(soil_pts, closed=True, facecolor="#F6E2B3", edgecolor="#7C5329", lw=0.9))

    # Subtle intra-layer random-field pockets to illustrate spatial variability
    rng = np.random.default_rng(7)
    for cx, cy, rx_e, ry_e, col in [
        (0.22, 0.74, 0.10, 0.05, "#E9C46A"),
        (0.48, 0.66, 0.13, 0.06, "#F4A261"),
        (0.72, 0.73, 0.11, 0.05, "#E9C46A"),
        (0.35, 0.79, 0.09, 0.04, "#F4A261"),
        (0.60, 0.54, 0.10, 0.05, "#E76F51"),
    ]:
        ax0.add_patch(patches.Ellipse((cx, cy), rx_e, ry_e, angle=rng.uniform(-12, 12),
                                      facecolor=col, edgecolor="none", alpha=0.45))

    # Co-located 1D column highlight at station x
    x_col = 0.50
    ax0.add_patch(patches.Rectangle((x_col - 0.03, 0.14), 0.06, 0.72,
                                    facecolor="none", edgecolor=C_S2, lw=1.2, ls="--"))
    ax0.plot(x_col, 0.875, "v", color=C_S3, markersize=5.0, zorder=5)
    rx = np.linspace(0.08, 0.92, 13)
    ax0.plot(rx, np.full_like(rx, 0.875), "v", color=C_COL, markersize=3.2, alpha=0.75)

    # Incident SH wavefield arrows + 2D lateral scattering arrows
    for wx in (0.20, 0.50, 0.80):
        ax0.annotate("", xy=(wx, 0.28), xytext=(wx, 0.06),
                     arrowprops=dict(arrowstyle="->", color=C_S2, lw=1.1))
    ax0.annotate("", xy=(0.45, 0.79), xytext=(0.27, 0.72),
                 arrowprops=dict(arrowstyle="->", color=C_S3, lw=1.0, ls="--"))
    ax0.annotate("", xy=(0.55, 0.79), xytext=(0.73, 0.72),
                 arrowprops=dict(arrowstyle="->", color=C_S3, lw=1.0, ls="--"))

    ax0.text(0.50, 0.94, "Surface station $x$ (5 m spacing)", ha="center", va="center", fontsize=7.0, color="#1E293B")
    ax0.text(0.19, 0.77, "Intra-layer\n$V_s(x, z),\\,\\zeta(x, z)$", ha="center", va="center", fontsize=6.6, color="#5C3D1E")
    ax0.text(0.79, 0.58, "Non-horizontal\ninterface", ha="center", va="center", fontsize=6.6, color="#5C3D1E")
    ax0.text(0.24, 0.22, "Elastic half-space", ha="center", va="center", fontsize=6.8, color="#334155")
    ax0.text(0.50, 0.01, "Incident SH wavefield", ha="center", va="bottom", fontsize=6.8, color=C_S2)
    ax0.text(0.68, 0.27, "Co-located 1D column\n$|\\mathrm{TF}_{1\\mathrm{D}}(x, f)|$",
             ha="left", va="center", fontsize=6.6, color=C_S2,
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=C_S2, lw=0.6, alpha=0.9))
    ax0.text(0.50, 0.43, "$|\\mathrm{TF}_{2\\mathrm{D}}(x, f)| = |\\mathrm{TF}_{1\\mathrm{D}}(x, f)|\\,\\exp(\\Delta_{\\mathrm{TF}}(x, f))$",
             ha="center", va="center", fontsize=6.8, fontweight="bold", color="#1E293B",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF9C3", edgecolor="#CA8A04", lw=0.7))
    add_panel_label(ax0, "(a)", x=-0.02, y=1.02)

    # (b) Runtime scaling
    ax1 = fig.add_subplot(gs[0, 1])
    widths, col_s, sur_s = [], [], []
    with open(timing_csv) as f:
        for row in csv.DictReader(f):
            widths.append(float(row["width_m"]))
            col_s.append(float(row["column_s"]))
            sur_s.append(float(row["surrogate_s"]))
    ax1.semilogy(widths, col_s, "o--", color=C_COL, label="1D column (24 CPU)")
    ax1.semilogy(widths, sur_s, "s-", color=C_S2, label="GSR-ResNO (GPU)")
    ax1.set_xlabel("Section width (m)")
    ax1.set_ylabel("Wall-clock time (s)")
    ax1.set_xticks(widths)
    ax1.set_ylim(3e-3, 1.2e2)
    ax1.grid(True, which="both", ls=":", lw=0.4, alpha=0.6)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, edgecolor="none",
               loc="center left", bbox_to_anchor=(0.04, 0.45), fontsize=6.8)
    despine(ax1)
    add_panel_label(ax1, "(b)", x=-0.20, y=1.02)
    save_fig(fig, out_dir, "fig01_problem_and_runtime")


def _draw_box(ax: plt.Axes, x: float, y: float, w: float, h: float, title: str, body: str = "",
              fc: str = "#F8FAFC", ec: str = "#334155", title_fs: float = 7.0, body_fs: float = 6.5) -> None:
    ax.add_patch(patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, lw=0.9,
    ))
    if body:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=body_fs, color="#334155")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color="#0F172A")


def _arrow(ax: plt.Axes, p0: tuple[float, float], p1: tuple[float, float], color: str = "#334155", ls: str = "-") -> None:
    ax.annotate("", xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, ls=ls, shrinkA=0, shrinkB=0))


def fig2_architecture(out_dir: Path) -> None:
    """Fig. 2: Dedicated full-width GSR-ResNO + GSR-ResNO-FM architecture diagram."""
    fig, ax = plt.subplots(figsize=(W_DOUBLE, 96 * MM_TO_IN))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.03)
    ax.axis("off")

    # Stage containers
    ax.add_patch(patches.FancyBboxPatch((0.205, 0.34), 0.355, 0.62, boxstyle="round,pad=0.012,rounding_size=0.02",
                                        facecolor="#EFF6FF", edgecolor=C_S2, lw=0.9, ls="--", alpha=0.55))
    ax.text(0.382, 0.995, "2D Backbone ($Z_2$-Equivariant SeisCNO2Dv4)",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_S2)

    ax.add_patch(patches.FancyBboxPatch((0.585, 0.34), 0.215, 0.62, boxstyle="round,pad=0.012,rounding_size=0.02",
                                        facecolor="#F0FDF4", edgecolor=C_PRET, lw=0.9, ls="--", alpha=0.55))
    ax.text(0.692, 0.995, "Dual-Branch Head",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_PRET)

    # Frontend
    _draw_box(ax, 0.01, 0.72, 0.175, 0.20, "2D Soil Input", "$V_s(x,z),\\,\\zeta(x,z)$,\nmask, $(f_1, f_2)$", fc="#F1F5F9")
    _draw_box(ax, 0.01, 0.44, 0.175, 0.22, "TravelTimeCoords", "12 ch physics grid\n($\\log V_s, z/H, \\tau_{\\mathrm{frac}}$)", fc="#E2E8F0")
    _draw_box(ax, 0.01, 0.10, 0.175, 0.24, "Lateral Gate $\\alpha(x)$", "$\\alpha_{\\mathrm{lat}}(x)\\,\\psi_{\\mathrm{soil}}(x)$\n($=0$ on 1D / rock)", fc="#FEF3C7", ec="#B45309")

    # Backbone blocks
    _draw_box(ax, 0.225, 0.72, 0.15, 0.17, "Encoder + HFS", "1 m–16 m U-Net\nHighFreqScale skips", fc="#DBEAFE", ec=C_S2)
    _draw_box(ax, 0.395, 0.72, 0.15, 0.17, "Bottleneck (16 m)", "Dilated CNO +\nScatter ($R=500$ m)", fc="#BFDBFE", ec=C_S2)
    _draw_box(ax, 0.225, 0.49, 0.32, 0.17, "Decoder + Fine Scatter (4 m)", "Anti-aliased up + HFS skips\nScatter ($R=60$ m) + FiLM(cond)", fc="#DBEAFE", ec=C_S2)
    _draw_box(ax, 0.225, 0.36, 0.32, 0.10, "Multi-Scale Surface Readout", "1 m + 2 m + 4 m $\\rightarrow$ 128 ch latent", fc="#EFF6FF", ec=C_S2, body_fs=6.5)

    # Dual-Branch Readout
    _draw_box(ax, 0.60, 0.68, 0.185, 0.21, "Branch A: 1D Warp", "Station warp + Amp\n+ $|\\mathrm{TF}_{1\\mathrm{D}}(x,f)|$", fc="#DCFCE7", ec=C_PRET)
    _draw_box(ax, 0.60, 0.40, 0.185, 0.22, "Branch B: 2D $(x,f)$", "5 m sheet + Axial\nDistance Attention", fc="#DCFCE7", ec=C_PRET)

    # Fusion + GSR-ResNO-FM + Output
    _draw_box(ax, 0.59, 0.10, 0.205, 0.18, "Gated Fusion (GSR-ResNO)", "$\\widehat{\\Delta}_{\\mathrm{TF}}^{\\mathrm{S2}} = \\alpha\\cdot\\mathrm{low\\_gate}\\cdot(\\Delta_A+\\Delta_B)$", fc="#E0F2FE", ec=C_S2)
    _draw_box(ax, 0.825, 0.56, 0.165, 0.32, "GSR-ResNO-FM (S3)", "8-step Heun ODE\n$(x, f)$ ResNet U-Net\npredicts $r_1(x, f)$", fc="#FFEDD5", ec=C_S3)
    _draw_box(ax, 0.825, 0.10, 0.165, 0.32, "2D Output", "$\\widehat{\\Delta}_{\\mathrm{TF}} = \\widehat{\\Delta}_{\\mathrm{TF}}^{\\mathrm{S2}} + r_1$\n$\\widehat{|\\mathrm{TF}|} = |\\mathrm{TF}_{1\\mathrm{D}}|e^{\\widehat{\\Delta}_{\\mathrm{TF}}}$", fc="#FEF9C3", ec="#CA8A04")

    # Arrows
    _arrow(ax, (0.097, 0.72), (0.097, 0.66))
    _arrow(ax, (0.097, 0.44), (0.097, 0.34))
    _arrow(ax, (0.185, 0.55), (0.225, 0.79))
    _arrow(ax, (0.375, 0.805), (0.395, 0.805))
    _arrow(ax, (0.470, 0.72), (0.470, 0.66))
    _arrow(ax, (0.385, 0.49), (0.385, 0.46))
    _arrow(ax, (0.545, 0.41), (0.60, 0.76))
    _arrow(ax, (0.545, 0.41), (0.60, 0.51))
    _arrow(ax, (0.692, 0.68), (0.692, 0.62), ls="none")  # spacing
    _arrow(ax, (0.692, 0.40), (0.692, 0.28))
    _arrow(ax, (0.785, 0.78), (0.810, 0.78), color=C_PRET)
    _arrow(ax, (0.185, 0.19), (0.59, 0.19), color="#B45309")
    _arrow(ax, (0.795, 0.19), (0.825, 0.19), color=C_S2)
    _arrow(ax, (0.795, 0.24), (0.825, 0.64), color=C_S3, ls="--")
    _arrow(ax, (0.907, 0.56), (0.907, 0.42), color=C_S3)

    save_fig(fig, out_dir, "fig02_architecture")


def fig3_tf2d_fields(s2_model, cache_dir: Path, device: torch.device, out_dir: Path) -> list[dict]:
    """Fig. 3: Held-out 2D Vs, |TF|, physical Delta_TF(x, f), and prediction residual eps_Delta(x, f)."""
    cache = Cache(cache_dir)
    packs = predict_manifold_samples(s2_model, cache, device, max_samples=2)
    fig, axes = plt.subplots(5, 2, figsize=(W_DOUBLE, 176 * MM_TO_IN), sharex="col",
                             gridspec_kw={"height_ratios": [0.82, 1.0, 1.0, 0.92, 0.92], "hspace": 0.28, "wspace": 0.26})

    for col_idx, pk in enumerate(packs[:2]):
        x_m, freq, vs = pk["x_m"], pk["freq"], pk["vs"]
        x_grid = np.arange(vs.shape[1], dtype=np.float64)
        z_grid = np.arange(vs.shape[0], dtype=np.float64)

        ax = axes[0, col_idx]
        im_vs = ax.pcolormesh(x_grid, z_grid, vs, cmap=CMAP_VS, shading="auto")
        ax.invert_yaxis()
        ax.set_ylabel("Depth (m)" if col_idx == 0 else "")
        ax.set_title(pk["label"], fontsize=8.0, pad=6)
        cb = fig.colorbar(im_vs, ax=ax, pad=0.02, fraction=0.045)
        cb.set_label("$V_s$ (m/s)", fontsize=6.8)
        cb.ax.tick_params(labelsize=6.5)
        if col_idx == 0:
            add_panel_label(ax, "(a)", x=-0.16, y=1.06)

        xe = _edges(x_m, log=False)
        fe = _edges(freq, log=True)
        norm_tf = LogNorm(vmin=0.25, vmax=12.0)

        for row_i, (arr, tag, plbl) in enumerate([
            (pk["tf_true"], "2D OpenSees FE", "(b)"),
            (pk["tf_v3"], "GSR-ResNO (S2)", "(c)"),
        ], start=1):
            ax = axes[row_i, col_idx]
            im = ax.pcolormesh(xe, fe, arr.T, norm=norm_tf, cmap=CMAP_TF, shading="flat")
            ax.set_yscale("log")
            ax.set_ylabel("Frequency (Hz)" if col_idx == 0 else "")
            if col_idx > 0:
                ax.tick_params(labelleft=False)
            ax.text(0.02, 0.87, tag, transform=ax.transAxes, color="white", fontsize=6.6, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="black", alpha=0.55, edgecolor="none"))
            cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.045)
            cb.set_label("$|\\mathrm{TF}|$", fontsize=6.8)
            cb.ax.tick_params(labelsize=6.5)
            if col_idx == 0:
                add_panel_label(ax, plbl, x=-0.16, y=1.04)

        # Row 3: Physical 2D-to-1D correction Delta_TF(x, f) = ln(|TF_2D| / |TF_1D|)
        ax = axes[3, col_idx]
        delta_tf = np.log(np.maximum(pk["tf_true"], 1e-6) / np.maximum(pk["tf_col"], 1e-6))
        im_d = ax.pcolormesh(xe, fe, delta_tf.T, vmin=-1.0, vmax=1.0, cmap=CMAP_DELTA, shading="flat")
        ax.set_yscale("log")
        ax.set_ylabel("Frequency (Hz)" if col_idx == 0 else "")
        if col_idx > 0:
            ax.tick_params(labelleft=False)
        ax.text(0.02, 0.87, "2D correction $\\Delta_{\\mathrm{TF}}(x, f)$", transform=ax.transAxes, color="black",
                fontsize=6.6, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.88, edgecolor="none"))
        cb = fig.colorbar(im_d, ax=ax, pad=0.02, fraction=0.045)
        cb.set_label("$\\Delta_{\\mathrm{TF}}$", fontsize=6.8)
        cb.ax.tick_params(labelsize=6.5)
        if col_idx == 0:
            add_panel_label(ax, "(d)", x=-0.16, y=1.04)

        # Row 4: Prediction log-residual eps_Delta(x, f) = hat(Delta_TF) - Delta_TF
        ax = axes[4, col_idx]
        eps_delta = np.log(np.maximum(pk["tf_v3"], 1e-6) / np.maximum(pk["tf_true"], 1e-6))
        im_err = ax.pcolormesh(xe, fe, eps_delta.T, vmin=-0.5, vmax=0.5, cmap=CMAP_ERR, shading="flat")
        ax.set_yscale("log")
        ax.set_ylabel("Frequency (Hz)" if col_idx == 0 else "")
        if col_idx > 0:
            ax.tick_params(labelleft=False)
        ax.set_xlabel("Surface position $x$ (m)")
        ax.text(0.02, 0.87, "Residual $\\varepsilon_{\\Delta} = \\widehat{\\Delta}_{\\mathrm{TF}} - \\Delta_{\\mathrm{TF}}$",
                transform=ax.transAxes, color="black", fontsize=6.6, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.88, edgecolor="none"))
        cb = fig.colorbar(im_err, ax=ax, pad=0.02, fraction=0.045)
        cb.set_label("$\\varepsilon_{\\Delta}$", fontsize=6.8)
        cb.ax.tick_params(labelsize=6.5)
        if col_idx == 0:
            add_panel_label(ax, "(e)", x=-0.16, y=1.04)

    save_fig(fig, out_dir, "fig03_tf2d_fields")
    return packs


def fig4_station_spectra_sop(s2_model, sop_dir: Path, device: torch.device, out_dir: Path) -> None:
    """Fig. 4: Station-level raw & KO20 |TF(f)| on Treasure Island vs SoP baselines."""
    ext_root = VARDOMAIN_DIR / "external" / "grids"
    ti_pk = predict_external(
        s2_model, "ti", "Treasure Island",
        ext_root / "ti_center_vs.npz",
        ext_root / "ti_run" / "score.npz",
        ext_root / "ti_run" / "score.json",
        760.0, device,
    )
    sop_ti = np.load(sop_dir / "sop_external_ti.npz")
    freq = ti_pk["freq"]
    x_m = ti_pk["x_m"]
    W_ko = konno_ohmachi_matrix(freq, b=20.0)

    idxs = [int(0.15 * len(x_m)), int(0.50 * len(x_m)), int(0.82 * len(x_m))]
    labels = ["West flank", "Interior", "East transition"]

    fig, axes = plt.subplots(2, 3, figsize=(W_DOUBLE, 102 * MM_TO_IN), sharex=True, sharey="row",
                             gridspec_kw={"hspace": 0.22, "wspace": 0.14})
    curves = [
        ("2D OpenSees FE", ti_pk["tf_true"], C_FE, "-", 1.3, None),
        ("GSR-ResNO (S2)", ti_pk["tf_v3"], C_S2, "-", 1.15, "o"),
        ("1D column ($\\Delta_{\\mathrm{TF}}=0$)", ti_pk["tf_col"], C_COL, "--", 0.85, None),
        ("Toro (full, $N=100$)", sop_ti["toro"], C_TORO, "-.", 0.9, None),
        ("Passeri (TTS, $N=100$)", sop_ti["passeri"], C_PASS, ":", 0.95, None),
        ("Pretell (500 m)", sop_ti["pretell_500m"], C_PRET, "-", 0.85, "^"),
    ]

    for j, (si, lbl) in enumerate(zip(idxs, labels)):
        ax = axes[0, j]
        for name, arr, col, ls, lw, mk in curves:
            mk_kw = {"marker": mk, "markevery": 14, "markersize": 2.4} if mk else {}
            ax.loglog(freq, arr[si], color=col, ls=ls, lw=lw, label=name, **mk_kw)
        ax.set_title(f"{lbl} ($x = {x_m[si]:.0f}$ m)", fontsize=8.0, pad=5)
        ax.grid(True, which="both", ls=":", lw=0.4, alpha=0.6)
        despine(ax)
        if j == 0:
            ax.set_ylabel("Raw $|\\mathrm{TF}(f)|$")
            add_panel_label(ax, "(a)", x=-0.18, y=1.06)

        ax = axes[1, j]
        for name, arr, col, ls, lw, mk in curves:
            ko = np.exp(W_ko @ np.log(np.maximum(arr[si], 1e-6)))
            mk_kw = {"marker": mk, "markevery": 14, "markersize": 2.4} if mk else {}
            ax.loglog(freq, ko, color=col, ls=ls, lw=lw, **mk_kw)
        ax.set_xlabel("Frequency (Hz)")
        ax.grid(True, which="both", ls=":", lw=0.4, alpha=0.6)
        despine(ax)
        if j == 0:
            ax.set_ylabel("$\\mathrm{KO}_{20}$ $|\\mathrm{TF}(f)|$")
            add_panel_label(ax, "(b)", x=-0.18, y=1.06)

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 1.05),
               ncol=3, frameon=False, fontsize=6.8)
    save_fig(fig, out_dir, "fig04_station_spectra_sop")


def fig5_regime_band_skill_sop(eval_root: Path, sop_summary: dict, out_dir: Path) -> None:
    """Fig. 5: Regime & band skill S comparison against State-of-Practice baselines."""
    d_a100 = json.loads((eval_root / "s2_v4_a100_s0" / "eval_expanded.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(W_DOUBLE, 80 * MM_TO_IN), gridspec_kw={"wspace": 0.28})

    ax = axes[0]
    syn_cases = [("iid", "iid:test", "ID"), ("ood_dipping", "ood_dipping:test", "OOD dip")]
    methods = [
        ("Toro ($N=100$)", "toro", C_TORO),
        ("Passeri ($N=100$)", "passeri", C_PASS),
        ("Pretell (500 m)", "pretell_500m", C_PRET),
        ("GSR-ResNO (S2)", "s2", C_S2),
    ]
    x = np.arange(len(syn_cases) * 2)
    w = 0.19
    for mi, (mlbl, mkey, mc) in enumerate(methods):
        vals = []
        for sfam, sp_key, _ in syn_cases:
            for band in ("mid", "high"):
                if mkey == "s2":
                    vals.append(d_a100["run_splits"][sp_key]["mean"]["ko20"][band]["skill"])
                else:
                    vals.append(sop_summary["synthetic"][sfam][mkey]["ko20"][band]["skill"])
        ax.bar(x + (mi - 1.5) * w, vals, width=w, color=mc, label=mlbl)
    ax.axhline(0.0, color="black", lw=0.6, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(["ID\n0.4–2.5 Hz", "ID\n2.5–10 Hz", "OOD dip\n0.4–2.5 Hz", "OOD dip\n2.5–10 Hz"], fontsize=6.8)
    ax.set_ylabel("$\\mathrm{KO}_{20}$ skill $S$")
    ax.set_ylim(-1.12, 0.92)
    ax.grid(axis="y", ls=":", lw=0.4, alpha=0.6)
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2)
    despine(ax)
    add_panel_label(ax, "(a)", x=-0.16, y=1.08)

    ax = axes[1]
    regimes = [
        ("iid:test", "run_splits", "ID"),
        ("ood_dipping:test", "run_splits", "OOD dip"),
        ("manifold:val", "section_splits", "Manifold"),
        ("canon:val", "section_splits", "Canonical"),
    ]
    x2 = np.arange(len(regimes))
    w2 = 0.24
    raw_v = [d_a100[g][k]["mean"]["bands_masked"]["overall"]["skill"] for k, g, _ in regimes]
    k20_v = [d_a100[g][k]["mean"]["ko20"]["overall"]["skill"] for k, g, _ in regimes]
    k40_v = [d_a100[g][k]["mean"]["ko40"]["overall"]["skill"] for k, g, _ in regimes]
    ax.bar(x2 - w2, raw_v, width=w2, color=C_S2, label="Raw $|\\mathrm{TF}|$")
    ax.bar(x2, k20_v, width=w2, color=C_PRET, label="$\\mathrm{KO}_{20}$")
    ax.bar(x2 + w2, k40_v, width=w2, color=C_S3, label="$\\mathrm{KO}_{40}$")
    ax.axhline(0.0, color="black", lw=0.6, ls="--")
    ax.set_xticks(x2)
    ax.set_xticklabels([r[2] for r in regimes], rotation=12, ha="right")
    ax.set_ylabel("Overall skill $S$ ($f \\leq f_{\\mathrm{res}}$)")
    ax.set_ylim(0.0, 0.85)
    ax.grid(axis="y", ls=":", lw=0.4, alpha=0.6)
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3)
    despine(ax)
    add_panel_label(ax, "(b)", x=-0.16, y=1.08)

    save_fig(fig, out_dir, "fig05_regime_band_skill_sop")


def fig6_external_real_sections_sop(s2_model, eval_root: Path, sop_summary: dict, device: torch.device, out_dir: Path) -> None:
    """Fig. 6: Zero-shot validation on Treasure Island, Peyrusse (Nice), and Nice cross-sections."""
    d_a100 = json.loads((eval_root / "s2_v4_a100_s0" / "eval_expanded.json").read_text())
    ext_root = VARDOMAIN_DIR / "external" / "grids"
    specs = [
        ("ti", "Treasure Island", ext_root / "ti_center_vs.npz", ext_root / "ti_run" / "score.npz", ext_root / "ti_run" / "score.json", 760.0),
        ("nice_pey_100s", "Peyrusse (Nice)", ext_root / "nice_pey" / "section_1500.npz", ext_root / "nice_pey" / "run_100s" / "score.npz", ext_root / "nice_pey" / "run_100s" / "score.json", 999.0),
        ("nice", "Nice Section", ext_root / "nice_vs.npz", ext_root / "nice_run" / "nice_score.npz", ext_root / "nice_run" / "nice_score.json", 1399.0),
    ]
    ext_packs = [predict_external(s2_model, n, lbl, gp, sp, jp, cut, device) for n, lbl, gp, sp, jp, cut in specs]

    fig, axes = plt.subplots(4, 3, figsize=(W_DOUBLE, 180 * MM_TO_IN),
                             gridspec_kw={"height_ratios": [0.75, 0.95, 0.95, 0.90], "hspace": 0.44, "wspace": 0.34})

    sop_methods = [
        ("Toro", "toro", C_TORO),
        ("Passeri", "passeri", C_PASS),
        ("Pret. 200 m", "pretell_200m", C_PRET_LT),
        ("Pret. 500 m", "pretell_500m", C_PRET),
        ("Pret. 1000 m", "pretell_1000m", "#00664B"),
        ("GSR-ResNO", "s2", C_S2),
    ]

    row_ims = {0: None, 1: None, 2: None}
    for col_idx, (pk, (ext_key, *_)) in enumerate(zip(ext_packs, specs)):
        x_m, freq, vs = pk["x_m"], pk["freq"], pk["vs"]
        x_grid = np.arange(vs.shape[1], dtype=np.float64)
        z_grid = np.arange(vs.shape[0], dtype=np.float64)

        ax = axes[0, col_idx]
        im_vs = ax.pcolormesh(x_grid, z_grid, vs, cmap=CMAP_VS, vmin=150.0, vmax=2500.0, shading="auto")
        row_ims[0] = im_vs
        ax.invert_yaxis()
        ax.set_title(pk["label"], fontsize=8.0, pad=6)
        if col_idx == 0:
            ax.set_ylabel("Depth (m)")
            add_panel_label(ax, "(a)", x=-0.24, y=1.06)

        xe = _edges(x_m, log=False)
        fe = _edges(freq, log=True)
        norm_tf = LogNorm(vmin=0.25, vmax=10.0)

        for row_i, (arr, tag, plbl) in enumerate([
            (pk["tf_true"], "2D OpenSees FE", "(b)"),
            (pk["tf_v3"], "GSR-ResNO (S2)", "(c)"),
        ], start=1):
            ax = axes[row_i, col_idx]
            im = ax.pcolormesh(xe, fe, arr.T, norm=norm_tf, cmap=CMAP_TF, shading="flat")
            row_ims[row_i] = im
            ax.set_yscale("log")
            ax.text(0.03, 0.87, tag, transform=ax.transAxes, color="white", fontsize=6.5, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="black", alpha=0.55, edgecolor="none"))
            if row_i == 2:
                ax.set_xlabel("Position $x$ (m)")
            if col_idx == 0:
                ax.set_ylabel("Frequency (Hz)")
                add_panel_label(ax, plbl, x=-0.24, y=1.04)
            else:
                ax.tick_params(labelleft=False)

        ax = axes[3, col_idx]
        vals, cols, lbls = [], [], []
        for mlbl, mkey, mc in sop_methods:
            v = d_a100["external"][ext_key]["mean"]["ko20"]["overall"]["skill"] if mkey == "s2" else sop_summary["external"][ext_key][mkey]["ko20"]["overall"]["skill"]
            vals.append(v)
            cols.append(mc)
            lbls.append(mlbl)
        xpos = np.arange(len(vals))
        ax.bar(xpos, vals, width=0.65, color=cols)
        ax.axhline(0.0, color="black", lw=0.6, ls="--")
        ax.set_xticks(xpos)
        ax.set_xticklabels(lbls, rotation=32, ha="right", fontsize=6.5)
        ax.grid(axis="y", ls=":", lw=0.4, alpha=0.6)
        despine(ax)
        if col_idx == 0:
            ax.set_ylabel("$\\mathrm{KO}_{20}$ overall skill $S$")
            add_panel_label(ax, "(d)", x=-0.24, y=1.06)

    for row_i, clbl in ((0, "$V_s$ (m/s)"), (1, "$|\\mathrm{TF}|$"), (2, "$|\\mathrm{TF}|$")):
        cb = fig.colorbar(row_ims[row_i], ax=axes[row_i, :].ravel().tolist(), pad=0.015, fraction=0.016)
        cb.set_label(clbl, fontsize=6.8)
        cb.ax.tick_params(labelsize=6.5)

    save_fig(fig, out_dir, "fig06_external_real_sections_sop")


def fig7_physics_and_ablations(eval_root: Path, out_dir: Path) -> None:
    """Fig. 7: Exact physics-invariance probes and high-frequency KO20 skill ablations."""
    models = [
        ("s2_v4_t2_s0", "GSR-ResNO (base)", C_COL),
        ("s3_v4_fm_t2_s0", "GSR-ResNO-FM (S3)", C_S3),
        ("abl_a0_noray", "Abl A0 (no-Ray)", C_PRET),
        ("s2_v4_a100_s0", "GSR-ResNO (scaled)", C_S2),
    ]
    data = {}
    for k, lbl, c in models:
        p = eval_root / k / "eval_expanded.json"
        if p.is_file() and p.stat().st_size > 0:
            data[k] = json.loads(p.read_text())

    fig, axes = plt.subplots(1, 2, figsize=(W_DOUBLE, 74 * MM_TO_IN), gridspec_kw={"wspace": 0.30})

    ax = axes[0]
    probe_names = [
        "Homogeneous\nhalf-space ($|\\Delta_{\\mathrm{TF}}|$)",
        "Zero lateral\ncontrast ($|\\Delta_{\\mathrm{TF}}|$)",
        "Mirror $Z_2$\nsymmetry ($\\Delta(\\Delta_{\\mathrm{TF}})$)",
    ]
    probe_keys = ["probe_homogeneous_max", "probe_cov0_max", "probe_mirror_max"]
    vals = [max(data["s2_v4_a100_s0"]["physics_probes"][pk], 1e-12) for pk in probe_keys]
    bars = ax.bar(np.arange(len(probe_names)), vals, width=0.5, color=[C_S2, C_PRET, C_S3])
    ax.set_yscale("log")
    ax.set_ylim(1e-13, 1e-1)
    ax.set_xticks(np.arange(len(probe_names)))
    ax.set_xticklabels(probe_names, fontsize=6.8)
    ax.set_ylabel("Max $|\\Delta_{\\mathrm{TF}}|$ deviation")
    ax.grid(axis="y", ls=":", lw=0.4, alpha=0.6)
    for b, v in zip(bars, vals):
        lbl = "0.0 (exact)" if v <= 1e-11 else f"{v:.1e}"
        ax.text(b.get_x() + b.get_width() / 2, v * 2.2, lbl, ha="center", va="bottom", fontsize=6.5)
    despine(ax)
    add_panel_label(ax, "(a)", x=-0.18, y=1.04)

    ax = axes[1]
    splits = [
        ("iid:test", "run_splits", "ID"),
        ("ood_dipping:test", "run_splits", "OOD dip"),
        ("manifold:val", "section_splits", "Manifold"),
        ("ti", "external", "Treasure Isl."),
    ]
    x = np.arange(len(splits))
    avail = [(k, lbl, c) for k, lbl, c in models if k in data]
    w = 0.76 / max(len(avail), 1)
    for mi, (mk, mlbl, mc) in enumerate(avail):
        ys = [data[mk][grp][sk]["mean"]["ko20"]["high"]["skill"] for sk, grp, _ in splits]
        offset = (mi - 0.5 * (len(avail) - 1)) * w
        ax.bar(x + offset, ys, width=w, color=mc, label=mlbl)
    ax.axhline(0.0, color="black", lw=0.6, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([s[2] for s in splits])
    ax.set_ylabel("High-$f$ (2.5–10 Hz) $\\mathrm{KO}_{20}$ skill $S$")
    ax.set_ylim(-0.22, 0.80)
    ax.grid(axis="y", ls=":", lw=0.4, alpha=0.6)
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2)
    despine(ax)
    add_panel_label(ax, "(b)", x=-0.18, y=1.08)

    save_fig(fig, out_dir, "fig07_physics_and_ablations")


def write_tables(eval_root: Path, sop_summary: dict, out_dir: Path) -> None:
    tdir = out_dir / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    d_a100 = json.loads((eval_root / "s2_v4_a100_s0" / "eval_expanded.json").read_text())

    rows1 = []
    for sfam, sp_key, label in [("iid", "iid:test", "ID"), ("ood_dipping", "ood_dipping:test", "OOD Dipping")]:
        for mname, mkey in [("Toro (full, N=100)", "toro"), ("Passeri (TTS, N=100)", "passeri"),
                            ("Pretell (500 m)", "pretell_500m"), ("GSR-ResNO (S2)", "s2")]:
            src = d_a100["run_splits"][sp_key]["mean"] if mkey == "s2" else sop_summary["synthetic"][sfam][mkey]
            b = src["bands_masked"] if mkey == "s2" else src["bands"]
            ko = src["ko20"]
            rows1.append({
                "Regime": label,
                "Method": mname,
                "Raw_L1": round(b["overall"]["pred_l1"], 4),
                "Raw_Skill": round(b["overall"]["skill"], 3),
                "KO20_Mid_Skill": round(ko["mid"]["skill"], 3),
                "KO20_High_Skill": round(ko["high"]["skill"], 3),
                "KO20_Overall_Skill": round(ko["overall"]["skill"], 3),
            })
    _save_csv_tex(rows1, tdir / "table1_synthetic_sop")

    rows2 = []
    for ext_key, label in [("ti", "Treasure Island"), ("nice_pey_100s", "Peyrusse (Nice)"), ("nice", "Nice Section")]:
        for mname, mkey in [("Toro (full, N=100)", "toro"), ("Passeri (TTS, N=100)", "passeri"),
                            ("Pretell (200 m)", "pretell_200m"), ("Pretell (500 m)", "pretell_500m"),
                            ("Pretell (1000 m)", "pretell_1000m"), ("GSR-ResNO (S2)", "s2")]:
            src = d_a100["external"][ext_key]["mean"] if mkey == "s2" else sop_summary["external"][ext_key][mkey]
            b = src["bands"]
            ko = src["ko20"]
            rows2.append({
                "Site": label,
                "Method": mname,
                "Raw_L1": round(b["overall"]["pred_l1"], 4),
                "Raw_Skill": round(b["overall"]["skill"], 3),
                "Pearson_r": round(b["overall"].get("pearson", 0.0), 3),
                "KO20_High_Skill": round(ko["high"]["skill"], 3),
                "KO20_Overall_Skill": round(ko["overall"]["skill"], 3),
            })
    _save_csv_tex(rows2, tdir / "table2_external_real_basins")


def _save_csv_tex(rows: list[dict], stem: Path) -> None:
    if not rows:
        return
    cols = list(rows[0].keys())
    with open(stem.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    lines = ["\\begin{tabular}{" + "l" * 2 + "r" * (len(cols) - 2) + "}", "\\hline"]
    lines.append(" & ".join(c.replace("_", "\\_") for c in cols) + " \\\\")
    lines.append("\\hline")
    for r in rows:
        lines.append(" & ".join(str(r[c]) for c in cols) + " \\\\")
    lines.extend(["\\hline", "\\end{tabular}"])
    stem.with_suffix(".tex").write_text("\n".join(lines) + "\n")
    print(f"Saved {stem.name}.csv and {stem.name}.tex", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=BOX_SDEE_ROOT)
    ap.add_argument("--eval-root", type=Path, required=True)
    ap.add_argument("--sop-dir", type=Path, required=True)
    ap.add_argument("--s2-ckpt", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=REPO / "data" / "vardomain" / "cache_t2")
    ap.add_argument("--timing-csv", type=Path, default=BOX_SDEE_ROOT / "tables" / "timing.csv")
    args = ap.parse_args()

    sop_summary = json.loads((args.sop_dir / "sop_sdee_summary.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s2_model, _ = load_v3_checkpoint(args.s2_ckpt, device)

    fig_dir = args.out_dir / "figures"
    fig1_problem_and_runtime(fig_dir, args.timing_csv)
    fig2_architecture(fig_dir)
    fig3_tf2d_fields(s2_model, args.cache, device, fig_dir)
    fig4_station_spectra_sop(s2_model, args.sop_dir, device, fig_dir)
    fig5_regime_band_skill_sop(args.eval_root, sop_summary, fig_dir)
    fig6_external_real_sections_sop(s2_model, args.eval_root, sop_summary, device, fig_dir)
    fig7_physics_and_ablations(args.eval_root, fig_dir)
    write_tables(args.eval_root, sop_summary, args.out_dir)
    print("All SDEE figures and tables generated successfully.", flush=True)


if __name__ == "__main__":
    main()
