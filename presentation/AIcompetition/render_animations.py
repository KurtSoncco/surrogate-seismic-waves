#!/usr/bin/env python3
"""Render 6 dynamic 1920x1080 30fps H.264 animated MP4 clips for the ASCE 2027 AI Competition video.

Uses the latest Dec 1 AI model (checkpoints/vardomain/v3_operator/tier1_v3_1_clean_s0) and
official Google DeepMind AlphaFold 3 & AlphaEarth visuals (credited).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_aicompetition_anim")

import cmcrameri.cm as cmc
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm, TwoSlopeNorm
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = HERE / "out" / "clips"
OUT.mkdir(parents=True, exist_ok=True)

SCRATCH = Path("/home/kurt-/.gemini/antigravity/brain/28be8d20-ea36-4f68-b8da-0efbe938afa3/scratch")
FFMPEG = "/home/kurt-/.cache/uv/archive-v0/R2MwAF8o8ZBKXi5w/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2"

VARDOMAIN_DIR = REPO / "experiments" / "GIFNO-VARDOMAIN"
CASE7A_DIR = REPO / "experiments" / "case7a"
for p in (str(VARDOMAIN_DIR), str(CASE7A_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from data import Cache  # noqa: E402
from v3.eval_v3 import load_v3_checkpoint  # noqa: E402
from v3.plot_v3_diagnostics import _edges, predict_external, predict_manifold_samples  # noqa: E402

CKPT = REPO / "checkpoints" / "vardomain" / "v3_operator" / "tier1_v3_1_clean_s0" / "best_model.pt"
EVAL_JSON = CKPT.parent / "eval_v3.json"
CACHE_DIR = REPO / "data" / "vardomain" / "cache"

NAVY = "#003262"
AI = "#2E7D5B"
AI_LIGHT = "#D8EFE4"
ONED = "#C84B31"
TRUTH = "#141414"
AMBER = "#C4820E"
GOLD = "#F5B700"
MUTED = "#5A6470"
PANEL = "#F2F5F8"
BORDER = "#D4DCE4"
CMAP_VS = cmc.navia

W, H, FPS = 1920, 1080, 30
DPI = 120  # 16.0 x 9.0 in * 120 dpi = 1920 x 1080 exact!
FIG_W, FIG_H = W / DPI, H / DPI
BOT_SAFE = 0.175


def ease(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def ease_out(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return 1.0 - (1.0 - u) ** 3


def ramp(t: float, t0: float, t1: float) -> float:
    if t1 <= t0:
        return 1.0 if t >= t0 else 0.0
    return float(np.clip((t - t0) / (t1 - t0), 0.0, 1.0))


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans"],
        "font.size": 15,
        "axes.titlesize": 18,
        "axes.titleweight": "bold",
        "axes.labelsize": 15,
        "xtick.labelsize": 13.5,
        "ytick.labelsize": 13.5,
        "legend.fontsize": 14,
        "legend.frameon": False,
        "axes.linewidth": 1.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": TRUTH,
        "text.color": TRUTH,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


class MP4Writer:
    def __init__(self, path: Path, fps: int = FPS):
        self.path = path
        cmd = [
            FFMPEG, "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-preset", "fast", "-movflags", "+faststart",
            str(path),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def write_fig(self, fig: plt.Figure) -> None:
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].tobytes()
        self.proc.stdin.write(buf)

    def write_rgb(self, arr: np.ndarray) -> None:
        self.proc.stdin.write(np.ascontiguousarray(arr, dtype=np.uint8).tobytes())

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait()
        print(f"wrote {self.path.name} ({self.path.stat().st_size / 1e6:.2f} MB)", flush=True)


def render_clip_02_1d_vs_2d(sec_pack: dict) -> None:
    """8.50 s: Animated 1D wave pulse -> 2D basin wave trapping -> 1000s of realizations grid."""
    dur = 8.50
    n_frames = int(round(dur * FPS))
    vs = sec_pack["vs"]
    nz, nx = vs.shape
    col = np.repeat(vs[:, nx // 4 : nx // 4 + 1], 40, axis=1)

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor="white")
    fig.text(0.05, 0.935, "Why 1D site response falls short", fontsize=27, fontweight="bold", color=NAVY, va="top")
    fig.text(0.05, 0.880, "Spatially variable soils and dipping bedrock trap and focus 2D seismic waves", fontsize=16, color=MUTED, va="top")

    ax1 = fig.add_axes([0.07, BOT_SAFE + 0.08, 0.21, 0.52])
    ax1.imshow(col, aspect="auto", origin="upper", cmap=CMAP_VS, norm=LogNorm(150, 2400), extent=[0, 1, nz, 0])
    ax1.set_xticks([])
    ax1.set_ylabel("Depth (m)")
    ax1.set_title("1D: single soil column", color=ONED, fontsize=17, pad=10)
    ax1.text(0.5, nz + 14, "Vertical waves only", ha="center", va="top", fontsize=14, color=MUTED)
    for sp in ax1.spines.values():
        sp.set_visible(True)
        sp.set_color(ONED)
        sp.set_linewidth(2.2)

    # Dynamic 1D wave pulse marker
    wave1d_line, = ax1.plot([], [], color="white", lw=4.0, solid_capstyle="round")
    wave1d_dot, = ax1.plot([], [], "o", color=GOLD, ms=12)

    ax2 = fig.add_axes([0.42, BOT_SAFE + 0.08, 0.48, 0.52])
    im2 = ax2.imshow(vs, aspect="auto", origin="upper", cmap=CMAP_VS, norm=LogNorm(150, 2400), extent=[0, nx, nz, 0], alpha=0.0)
    ax2.set_xlabel("Horizontal distance (m)")
    ax2.set_ylabel("Depth (m)")
    t2_title = ax2.set_title("2D: spatially variable soil + dipping bedrock", color=AI, fontsize=17, pad=10, alpha=0.0)
    for sp in ax2.spines.values():
        sp.set_visible(True)
        sp.set_color(AI)
        sp.set_linewidth(2.2)

    # Animated 2D wavefront arcs + reflected rays
    ray1, = ax2.plot([], [], color="white", lw=3.0)
    ray2, = ax2.plot([], [], color=GOLD, lw=3.0)
    ray3, = ax2.plot([], [], color="#56B4E9", lw=3.0)
    surf_wave, = ax2.plot([], [], color=GOLD, lw=3.5)

    vs_txt = fig.text(0.34, BOT_SAFE + 0.34, "vs.", fontsize=26, fontweight="bold", color=NAVY, ha="center", va="center", alpha=0.0)

    # Overlay badge for "thousands of realizations: out of reach"
    ax_ov = fig.add_axes([0.44, BOT_SAFE + 0.14, 0.44, 0.36])
    ax_ov.set_xlim(0, 10)
    ax_ov.set_ylim(0, 6)
    ax_ov.axis("off")
    ov_bg = mpatches.FancyBboxPatch((0.2, 0.2), 9.6, 5.6, boxstyle="round,pad=0.1,rounding_size=0.4", facecolor="#002244", edgecolor=GOLD, lw=2.5, alpha=0.0)
    ax_ov.add_patch(ov_bg)
    ov_num = ax_ov.text(5.0, 3.9, "", ha="center", va="center", fontsize=34, fontweight="bold", color=GOLD, alpha=0.0)
    ov_sub = ax_ov.text(5.0, 1.8, "2D runs for uncertainty: out of reach", ha="center", va="center", fontsize=17, fontweight="bold", color="white", alpha=0.0)

    wr = MP4Writer(OUT / "clip_02_1d_vs_2d.mp4")
    for fi in range(n_frames):
        t = fi / FPS
        # 1D vertical wave pulse cycling smoothly
        cyc = (t * 0.85) % 1.0
        z_head = nz * (1.0 - cyc)
        z_tail = min(nz, z_head + 38)
        wave1d_line.set_data([0.5, 0.5], [z_tail, z_head])
        wave1d_dot.set_data([0.5], [z_head])

        # 2D basin fades in 1.2..2.4s
        a2 = ease(ramp(t, 1.0, 2.2))
        im2.set_alpha(a2)
        t2_title.set_alpha(a2)
        vs_txt.set_alpha(a2)

        # Animated 2D rays & trapped surface wave (2.0..6.0s)
        if t >= 1.8:
            u = ease(ramp(t, 1.8, 3.8))
            ray1.set_data([150, 150 + 100 * u], [92, 92 - 80 * u])
            u2 = ease(ramp(t, 2.2, 4.2))
            ray2.set_data([560, 560 - 280 * u2], [65, 65 - 53 * u2])
            u3 = ease(ramp(t, 2.6, 4.6))
            ray3.set_data([390, 390 - 130 * u3], [82, 82 - 70 * u3])
            # Pulsing trapped wave along surface
            wx = np.linspace(60, 680, 160)
            wy = 10 + 7.0 * np.sin((wx - 250) * 0.04 - t * 9.0) * np.exp(-((wx - 260) / 170) ** 2) * ease(ramp(t, 2.8, 3.8))
            surf_wave.set_data(wx, wy)

        # Uncertainty bottleneck overlay (5.3..8.5s)
        if t >= 5.3:
            ao = ease(ramp(t, 5.3, 6.2))
            ov_bg.set_alpha(0.90 * ao)
            cnt = int(ease_out(ramp(t, 5.4, 7.2)) * 5000)
            ov_num.set_text(f"× {cnt:,} simulations")
            ov_num.set_alpha(ao)
            ov_sub.set_alpha(ao)

        wr.write_fig(fig)
    wr.close()
    plt.close(fig)


def render_clip_03_why_ai(sec_pack: dict) -> None:
    """8.10 s: Official Google DeepMind AlphaFold 3 -> AlphaEarth -> 2D Seismic AI question."""
    dur = 8.10
    n_frames = int(round(dur * FPS))
    af_img = np.asarray(Image.open(SCRATCH / "alphafold3_official.jpg").convert("RGB"))
    ae_full = np.asarray(Image.open(SCRATCH / "alphaearth_official.png").convert("RGB"))
    # Crop vibrant right-hand satellite embedding mosaic from AlphaEarth
    ae_img = ae_full[:, 575:, :]

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor="#0B132B")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    vs = sec_pack["vs"]
    nz, nx = vs.shape

    def crop_zoom(img: np.ndarray, zoom: float, pan_x: float = 0.0) -> np.ndarray:
        ih, iw = img.shape[:2]
        target_ar = W / H
        # Base crop to 16:9
        if iw / ih > target_ar:
            ch = ih
            cw = int(ih * target_ar)
        else:
            cw = iw
            ch = int(iw / target_ar)
        cw_z = max(16, int(cw / zoom))
        ch_z = max(16, int(ch / zoom))
        cx = int(iw * 0.5 + pan_x * (iw - cw_z) * 0.5)
        cy = ih // 2
        x0 = max(0, min(iw - cw_z, cx - cw_z // 2))
        y0 = max(0, min(ih - ch_z, cy - ch_z // 2))
        sub = img[y0 : y0 + ch_z, x0 : x0 + cw_z]
        return np.asarray(Image.fromarray(sub).resize((W, H), Image.BILINEAR))

    wr = MP4Writer(OUT / "clip_03_why_ai.mp4")
    for fi in range(n_frames):
        t = fi / FPS
        ax.clear()
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis("off")

        if t < 3.1:
            # Official AlphaFold 3 with smooth Ken Burns zoom
            u = ease(ramp(t, 0.0, 3.1))
            frame = crop_zoom(af_img, 1.02 + 0.10 * u)
            ax.imshow(frame, extent=[0, W, H, 0])
            # Clean top-left title pill
            ax.add_patch(mpatches.FancyBboxPatch((70, 58), 760, 118, boxstyle="round,pad=10,rounding_size=22", facecolor="#002244", alpha=0.88))
            ax.text(105, 102, "AlphaFold 3", fontsize=30, fontweight="bold", color="white", va="center")
            ax.text(105, 148, "Predicting 3D molecular structures in seconds", fontsize=17, color="#A8E6CF", va="center")
            ax.text(W - 60, H - 195, "Source: Google DeepMind", fontsize=14, color="#002244", ha="right", fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.75, ec="none"))
        elif t < 5.8:
            # Official AlphaEarth Foundations with smooth Ken Burns zoom
            u = ease(ramp(t, 3.1, 5.8))
            frame = crop_zoom(ae_img, 1.03 + 0.12 * u)
            ax.imshow(frame, extent=[0, W, H, 0])
            ax.add_patch(mpatches.FancyBboxPatch((70, 58), 860, 118, boxstyle="round,pad=10,rounding_size=22", facecolor="#002244", alpha=0.90))
            ax.text(105, 102, "AlphaEarth Foundations", fontsize=30, fontweight="bold", color="white", va="center")
            ax.text(105, 148, "Mapping planetary-scale geospatial fields with AI", fontsize=17, color="#FFD166", va="center")
            ax.text(W - 60, H - 195, "Source: Google DeepMind", fontsize=14, color="white", ha="right", fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="#002244", alpha=0.8, ec="none"))
        else:
            # Seismic AI question reveal with live pulsing wave over real 2D basin
            u = ease(ramp(t, 5.8, 7.2))
            ax.set_facecolor("white")
            ax.add_patch(mpatches.Rectangle((0, 0), W, H, facecolor="white"))
            ax.text(W / 2, 165, "Can AI do the same for", fontsize=34, fontweight="bold", color=NAVY, ha="center", alpha=u)
            ax.text(W / 2, 245, "2D seismic site response?", fontsize=44, fontweight="bold", color=AI, ha="center", alpha=ease(ramp(t, 6.1, 7.0)))
            # Draw real 2D Vs basin cleanly in center with animated seismic wave on surface
            bx0, bx1, by0, by1 = 360, 1560, 340, 820
            ax.imshow(vs, aspect="auto", origin="upper", cmap=CMAP_VS, norm=LogNorm(150, 2400), extent=[bx0, bx1, by1, by0], alpha=u)
            wx = np.linspace(bx0 + 40, bx1 - 40, 240)
            wy = by0 - 25 - 32 * np.sin((wx - 700) * 0.025 - t * 12.0) * np.exp(-((wx - 720) / 260) ** 2)
            ax.plot(wx, wy, color=AI, lw=5.0, alpha=u)

        wr.write_fig(fig)
    wr.close()
    plt.close(fig)


def render_clip_04_neural_operator(sec_pack: dict, cache: Cache) -> None:
    """13.80 s: Kinetic AI Neural Operator showcase!
    0.0-4.8s: Live scanning beam through animated Neural Operator painting |TF(x, f)| column by column.
    4.8-8.1s: Animated 8,941 OpenSees dataset cards with ticking counters.
    8.1-13.8s: Physics-guided dual-path animation (Exact 1D + AI 2D Scattering -> Single Forward Pass).
    """
    dur = 13.80
    n_frames = int(round(dur * FPS))
    vs = sec_pack["vs"]
    nz, nx = vs.shape
    x = sec_pack["x_m"]
    freq = sec_pack["freq"]
    tf_v3 = sec_pack["tf_v3"]

    vs_h = np.load(CACHE_DIR / "iid" / "vs.npy", mmap_mode="r")[810]
    vs_d = np.load(CACHE_DIR / "ood_dipping" / "vs.npy", mmap_mode="r")[300]
    vs_v = np.load(CACHE_DIR / "sections" / "manifold__man_0266.npz")["vs"]

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor="white")
    wr = MP4Writer(OUT / "clip_04_neural_operator.mp4")

    for fi in range(n_frames):
        t = fi / FPS
        fig.clf()

        if t < 4.8:
            # --- Part A: Live Neural Operator field-to-field scanning animation ---
            fig.text(0.05, 0.935, "AI Neural Operator: field-to-field seismic prediction", fontsize=26, fontweight="bold", color=NAVY, va="top")
            fig.text(0.05, 0.880, "Reads the full 2D soil profile and predicts surface amplification across all stations & frequencies", fontsize=15, color=MUTED, va="top")

            scan = ease(ramp(t, 0.3, 4.1))
            scan_x = scan * nx

            ax1 = fig.add_axes([0.055, BOT_SAFE + 0.11, 0.31, 0.48])
            ax1.imshow(vs, aspect="auto", origin="upper", cmap=CMAP_VS, norm=LogNorm(150, 2400), extent=[0, nx, nz, 0])
            ax1.axvline(scan_x, color=GOLD, lw=3.5)
            ax1.axvspan(max(0, scan_x - 70), scan_x, color=GOLD, alpha=0.22)
            ax1.set_title(r"Input: 2D site $V_s(x, z)$", color=NAVY, fontsize=16, pad=10)
            ax1.set_xlabel("Distance (m)")
            ax1.set_ylabel("Depth (m)")

            # Animated Neural Operator network in middle!
            axm = fig.add_axes([0.39, BOT_SAFE + 0.11, 0.21, 0.48])
            axm.set_xlim(0, 10)
            axm.set_ylim(0, 10)
            axm.axis("off")
            axm.add_patch(mpatches.FancyBboxPatch((0.4, 0.6), 9.2, 8.8, boxstyle="round,pad=0.2,rounding_size=0.6", facecolor="#0B1F3A", edgecolor=AI, lw=2.8))
            axm.text(5.0, 8.6, "Neural Operator", ha="center", va="center", fontsize=16, fontweight="bold", color="white")
            axm.text(5.0, 7.6, "Global Spectral + Local Conv", ha="center", va="center", fontsize=11.5, color="#8CE0B8")

            # Draw 4 animated network layers with pulsing signal wave
            layer_x = [1.8, 3.9, 6.1, 8.2]
            layer_y = [2.2, 3.7, 5.2, 6.5]
            pulse_pos = (t * 2.2) % 3.5
            for li in range(len(layer_x) - 1):
                a_edge = 0.22 + 0.55 * np.exp(-((pulse_pos - li) ** 2) / 0.35)
                c_edge = GOLD if abs(pulse_pos - li) < 0.6 else "#56B4E9"
                for y1 in layer_y:
                    for y2 in layer_y:
                        axm.plot([layer_x[li], layer_x[li + 1]], [y1, y2], color=c_edge, lw=1.2, alpha=a_edge)
            for li, lx in enumerate(layer_x):
                active = np.exp(-((pulse_pos - li) ** 2) / 0.3)
                col_n = GOLD if active > 0.45 else "#2E7D5B"
                axm.scatter([lx] * 4, layer_y, s=90 + 90 * active, color=col_n, edgecolor="white", lw=1.2, zorder=5)
            axm.text(5.0, 1.25, "Single forward pass", ha="center", va="center", fontsize=12.5, fontweight="bold", color=GOLD)

            # Right: Output |TF(x, f)| painting progressively column by column!
            ax2 = fig.add_axes([0.645, BOT_SAFE + 0.11, 0.295, 0.48])
            tf_show = tf_v3.copy()
            k_vis = max(2, int(scan * len(x)))
            tf_masked = np.where(np.arange(len(x))[:, None] < k_vis, tf_show, np.nan)
            ax2.pcolormesh(_edges(x), _edges(freq, log=True), tf_masked.T, cmap="magma", norm=LogNorm(0.25, 8.0), shading="flat")
            if k_vis < len(x):
                ax2.axvline(x[k_vis - 1], color=GOLD, lw=3.0)
            ax2.set_yscale("log")
            ax2.set_ylim(0.15, 10.0)
            ax2.set_yticks([0.2, 0.5, 1, 2, 5, 10], ["0.2", "0.5", "1", "2", "5", "10"])
            ax2.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax2.set_xlim(x[0], x[-1])
            ax2.set_title(r"AI Output: $|TF(x, f)|$", color=AI, fontsize=16, pad=10)
            ax2.set_xlabel("Station position (m)")
            ax2.set_ylabel("Frequency (Hz)")

        elif t < 8.1:
            # --- Part B: Animated 8,941 OpenSees training simulations ---
            tl = t - 4.8
            fig.text(0.05, 0.935, "Trained on nearly 9,000 2D OpenSees simulations", fontsize=26, fontweight="bold", color=NAVY, va="top")
            fig.text(0.05, 0.880, "Three 2D finite-element campaigns covering flat, dipping, and variable-width basins", fontsize=15, color=MUTED, va="top")

            cards = [
                (7680, "Horizontal bedrock", "256 sites × 30 random soil fields", vs_h, "1,500 m", 0.0),
                (960,  "Dipping bedrock", "32 sites × 30 seeds, dip ±3°", vs_d, "1,500 m", 0.6),
                (301,  "Variable-width 2D", "500–2,000 m sections & basins", vs_v, "2,000 m", 1.2),
            ]
            for i, (target_n, title, desc, img_vs, wlbl, t_start) in enumerate(cards):
                u = ease_out(ramp(tl, t_start, t_start + 1.1))
                if u <= 0.01:
                    continue
                x0 = 0.05 + i * 0.312
                w = 0.285
                cax = fig.add_axes([x0, BOT_SAFE + 0.03, w, 0.60])
                cax.axis("off")
                cax.add_patch(mpatches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.04", facecolor=PANEL, edgecolor=BORDER, lw=1.6, alpha=u))
                cax.text(0.06, 0.93, f"{int(target_n * u):,}", fontsize=38, fontweight="bold", color=NAVY, va="top", alpha=u)
                cax.text(0.06, 0.76, title, fontsize=17, fontweight="bold", color=TRUTH, va="top", alpha=u)
                cax.text(0.06, 0.67, desc, fontsize=12.5, color=MUTED, va="top", alpha=u)
                iax = fig.add_axes([x0 + 0.018, BOT_SAFE + 0.10, w - 0.036, 0.29])
                iax.imshow(img_vs, aspect="auto", origin="upper", cmap=CMAP_VS, norm=LogNorm(150, 2400), alpha=u)
                iax.set_xticks([0, img_vs.shape[1] - 1], ["0", wlbl])
                iax.set_yticks([])

        else:
            # --- Part C: Physics-guided dual-path AI animation ---
            tl = t - 8.1
            fig.text(0.05, 0.935, "Physics-guided AI model: exact 1D + learned 2D scattering", fontsize=26, fontweight="bold", color=NAVY, va="top")
            fig.text(0.05, 0.880, "Combines analytical 1D wave physics with a 2D neural scattering operator in one forward pass", fontsize=15, color=MUTED, va="top")

            ax = fig.add_axes([0.04, BOT_SAFE + 0.04, 0.92, 0.62])
            ax.set_xlim(0, 100)
            ax.set_ylim(0, 60)
            ax.axis("off")

            def box(x0, y0, bw, bh, title, body, fc, ec, tc, al=1.0, lw=2.5):
                ax.add_patch(mpatches.FancyBboxPatch((x0, y0), bw, bh, boxstyle="round,pad=0.6,rounding_size=2.0", facecolor=fc, edgecolor=ec, lw=lw, alpha=al))
                ax.text(x0 + bw / 2, y0 + bh * 0.68, title, ha="center", va="center", fontsize=16, fontweight="bold", color=tc, alpha=al)
                ax.text(x0 + bw / 2, y0 + bh * 0.30, body, ha="center", va="center", fontsize=13, color=MUTED, alpha=al)

            def draw_flow_arrow(p0, p1, color, prog, phase):
                if prog <= 0.02:
                    return
                x0, y0 = p0
                x1, y1 = p1
                xe = x0 + (x1 - x0) * prog
                ye = y0 + (y1 - y0) * prog
                ax.annotate("", xy=(xe, ye), xytext=(x0, y0), arrowprops=dict(arrowstyle="->,head_width=0.45,head_length=0.55", color=color, lw=3.2, alpha=min(1.0, prog * 1.4)))
                # Animated directional chevrons gliding along the arrow once drawn
                if prog >= 0.95:
                    for k in range(2):
                        u = (phase + k * 0.5) % 1.0
                        if 0.12 < u < 0.85:
                            mx = x0 + (x1 - x0) * u
                            my = y0 + (y1 - y0) * u
                            ax.annotate("", xy=(mx + (x1 - x0) * 0.08, my + (y1 - y0) * 0.08), xytext=(mx - (x1 - x0) * 0.06, my - (y1 - y0) * 0.06),
                                        arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.4", color="white", lw=2.0, alpha=0.85))

            a1 = ease(ramp(tl, 0.0, 0.65))
            dx1 = -2.5 * (1.0 - a1)
            arr1 = ease(ramp(tl, 0.55, 1.35))
            a2 = ease(ramp(tl, 0.95, 1.65))
            arr2 = ease(ramp(tl, 1.70, 2.45))
            a3 = ease(ramp(tl, 2.15, 2.85))
            dx3 = 2.5 * (1.0 - a3)
            phase = (tl * 0.75) % 1.0

            lw_out = 2.5 + 1.8 * np.exp(-((tl - 2.7) ** 2) / 0.35) if tl > 2.1 else 2.5

            box(1.5 + dx1, 20, 22, 24, "2D Soil Profile", "Shear-wave velocity\nVs(x, z) & damping", PANEL, NAVY, NAVY, a1)
            box(30.5, 37, 32, 18, "Exact 1D Physics", "Analytical 1D transfer\nfunction |TF_1D(x, f)|", "#FFF7ED", AMBER, AMBER, a2)
            box(30.5, 10, 32, 21, "AI 2D Scattering Operator", "Learns lateral wave trapping\n& 2D factor g(x, f)", AI_LIGHT, AI, AI, a2)
            box(70.5 + dx3, 20, 27.5, 24, "Full 2D Surface Response", "|TF_2D| = |TF_1D| · exp(g)\nSingle forward pass", PANEL, AI, AI, a3, lw=lw_out)

            # Progressive animated flow arrows (no yellow ball!)
            draw_flow_arrow((24.3, 35.0), (29.8, 45.0), AMBER, arr1, phase)
            draw_flow_arrow((24.3, 29.0), (29.8, 20.0), AI, arr1, phase)
            draw_flow_arrow((63.3, 45.0), (69.8, 36.0), AMBER, arr2, phase)
            draw_flow_arrow((63.3, 20.0), (69.8, 28.0), AI, arr2, phase)

            badges = ["Exact 1D limit (0.000 error)", "Mirror-symmetric physics", "Resolution-free (500–2,000 m)"]
            for i, btxt in enumerate(badges):
                ab = ease(ramp(tl, 2.8 + i * 0.35, 3.5 + i * 0.35))
                dyb = -1.8 * (1.0 - ab)
                bx = 2.0 + i * 32.5
                ax.add_patch(mpatches.FancyBboxPatch((bx, 0.8 + dyb), 30.5, 5.2, boxstyle="round,pad=0.3,rounding_size=1.2", facecolor="#EAF2F8", edgecolor=NAVY, lw=1.2, alpha=ab))
                ax.text(bx + 15.25, 3.4 + dyb, btxt, ha="center", va="center", fontsize=12, fontweight="bold", color=NAVY, alpha=ab)

        wr.write_fig(fig)
    wr.close()
    plt.close(fig)


def render_clip_05_results_synth(sec_pack: dict, ev: dict) -> None:
    """9.60 s: Animated benchmark bars (0-3.2s) -> Animated 2D basin curve draw-on (3.2-7.2s) -> 30-seed spread reveal (7.2-9.6s)."""
    dur = 9.60
    n_frames = int(round(dur * FPS))

    m_val = ev["splits_masked_fres"]["manifold:val"]["bands"]["overall"]
    d_hi = ev["splits_masked_fres"]["ood_dipping:test"]["bands"]["high"]
    ti_mid = ev["external"]["ti"]["bands"]["mid"]
    ti_hi = ev["external"]["ti"]["bands"]["high"]
    labels = ["Variable-width 2D\n(35 held-out)", "Dipping bedrock\n(90 held-out, >2.5 Hz)", "Treasure Island\n(0.4–2.5 Hz)", "Treasure Island\n(>2.5 Hz)"]
    col_vals = [m_val["col_log_l1"], d_hi["col_log_l1"], ti_mid["col_log_l1"], ti_hi["col_log_l1"]]
    v3_vals = [m_val["v3_log_l1"], d_hi["v3_log_l1"], ti_mid["v3_log_l1"], ti_hi["v3_log_l1"]]
    pct_drop = [(1.0 - v / c) * 100.0 for v, c in zip(v3_vals, col_vals)]

    vs = sec_pack["vs"]
    nz, nx = vs.shape
    x = sec_pack["x_m"]
    freq = sec_pack["freq"]
    mid = (freq >= 0.4) & (freq <= 2.5)
    st = int(np.argmax(np.mean(np.abs(sec_pack["g_true"][:, mid]), axis=1)))
    x_st = float(x[st])
    mask_f = freq >= 0.2
    f_plot = freq[mask_f]
    tf_t = sec_pack["tf_true"][st][mask_f]
    tf_c = sec_pack["tf_col"][st][mask_f]
    tf_a = sec_pack["tf_v3"][st][mask_f]
    ymax = max(float(np.max(tf_t)), float(np.max(tf_a))) * 1.15

    spread_img = np.asarray(Image.open(REPO / "presentation" / "geosym2026" / "out" / "fig12_seed_spread.png").convert("RGB"))

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor="white")
    wr = MP4Writer(OUT / "clip_05_results_synth.mp4")

    for fi in range(n_frames):
        t = fi / FPS
        fig.clf()

        if t < 3.2:
            # --- Part A: Animated growing bars ---
            fig.text(0.05, 0.935, "AI model reduces 1D error across every benchmark", fontsize=26, fontweight="bold", color=NAVY, va="top")
            fig.text(0.05, 0.880, "Mean |log| error of surface |TF| vs 2D OpenSees (lower is better)", fontsize=15.5, color=MUTED, va="top")
            ax = fig.add_axes([0.08, BOT_SAFE + 0.09, 0.86, 0.51])
            xi = np.arange(len(labels))
            w = 0.34
            g1 = ease_out(ramp(t, 0.1, 1.1))
            g2 = ease_out(ramp(t, 0.9, 2.0))
            ap = ease(ramp(t, 1.8, 2.4))

            b1 = ax.bar(xi - w / 2, [v * g1 for v in col_vals], width=w, color=ONED, alpha=0.88, label="1D column baseline")
            b2 = ax.bar(xi + w / 2, [v * g2 for v in v3_vals], width=w, color=AI, label="AI model")
            if g1 > 0.85:
                for rect, val in zip(b1, col_vals):
                    ax.text(rect.get_x() + rect.get_width() / 2, val + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=14, fontweight="bold", color=ONED)
            if g2 > 0.85:
                for rect, val, pct in zip(b2, v3_vals, pct_drop):
                    ax.text(rect.get_x() + rect.get_width() / 2, val + 0.004, f"{val:.3f}", ha="center", va="bottom", fontsize=14, fontweight="bold", color=AI)
                    ax.text(rect.get_x() + rect.get_width() / 2, val / 2, f"−{pct:.0f}%", ha="center", va="center", fontsize=15, fontweight="bold", color="white", alpha=ap)
            ax.set_xticks(xi, labels, fontsize=14)
            ax.set_ylabel("Mean |log| error vs OpenSees")
            ax.set_ylim(0, max(col_vals) * 1.24)
            ax.grid(axis="y", alpha=0.25)
            ax.legend(loc="upper right", fontsize=15, ncol=2)

        elif t < 7.2:
            # --- Part B: Animated curve draw-on on held-out 2D basin ---
            tl = t - 3.2
            fig.text(0.05, 0.935, "Held-out 2D basin: AI model matches shifted peak", fontsize=26, fontweight="bold", color=NAVY, va="top")
            fig.text(0.05, 0.880, "1D misses both resonance frequency and peak amplification; AI model tracks 2D OpenSees", fontsize=15, color=MUTED, va="top")

            ax1 = fig.add_axes([0.065, BOT_SAFE + 0.11, 0.39, 0.48])
            ax1.imshow(vs, aspect="auto", origin="upper", cmap=CMAP_VS, norm=LogNorm(150, 2400), extent=[0, nx, nz, 0])
            ax1.axvline(x_st, color=GOLD, lw=2.8, ls="--")
            ms_pulse = 110 + 45 * np.sin(tl * 7.0)
            ax1.scatter([x_st], [5], marker="v", s=ms_pulse, color=GOLD, edgecolor="black", zorder=5)
            ax1.text(x_st + 25, 22, f"Station x = {x_st:.0f} m", color=GOLD, fontsize=14, fontweight="bold")
            ax1.set_title(r"Held-out 2D soil profile $V_s(x, z)$", color=NAVY, fontsize=16, pad=10)
            ax1.set_xlabel("Horizontal distance (m)")
            ax1.set_ylabel("Depth (m)")

            ax2 = fig.add_axes([0.53, BOT_SAFE + 0.11, 0.42, 0.48])
            ax2.axvspan(0.4, 2.5, color="#56B4E9", alpha=0.12, zorder=0)
            n = len(f_plot)
            k_t = max(2, int(ease(ramp(tl, 0.0, 1.3)) * n))
            k_c = max(0, int(ease(ramp(tl, 0.9, 2.1)) * n))
            k_a = max(0, int(ease(ramp(tl, 1.7, 3.0)) * n))
            ax2.semilogx(f_plot[:k_t], tf_t[:k_t], color=TRUTH, lw=3.2, label="2D OpenSees truth", zorder=4)
            if k_c >= 2:
                ax2.semilogx(f_plot[:k_c], tf_c[:k_c], color=ONED, lw=2.6, ls="--", label="1D column baseline", zorder=2)
            if k_a >= 2:
                ax2.semilogx(f_plot[:k_a], tf_a[:k_a], color=AI, lw=3.2, label="AI model", zorder=3)
            ax2.set_xlim(0.2, 10.0)
            ax2.set_xticks([0.2, 0.5, 1, 2, 5, 10], ["0.2", "0.5", "1", "2", "5", "10"])
            ax2.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax2.set_ylim(0, ymax)
            ax2.set_xlabel("Frequency (Hz)")
            ax2.set_ylabel(r"Surface amplification $|TF(f)|$")
            ax2.set_title(f"Surface transfer function at x = {x_st:.0f} m", color=NAVY, fontsize=16, pad=10)
            ax2.grid(alpha=0.25)
            ax2.legend(loc="upper right", fontsize=13.5)

        else:
            # --- Part C: Progressive left-to-right reveal of 30-seed uncertainty spread ---
            tl = t - 7.2
            fig.text(0.05, 0.935, "Captures the full uncertainty spread across soil realizations", fontsize=26, fontweight="bold", color=NAVY, va="top")
            fig.text(0.05, 0.880, "Matches both median response and inter-seed variability across 30 random 2D soil fields", fontsize=15, color=MUTED, va="top")
            ax = fig.add_axes([0.04, BOT_SAFE + 0.05, 0.92, 0.58])
            sh, sw = spread_img.shape[:2]
            reveal = ease_out(ramp(tl, 0.0, 1.4))
            vis = np.full_like(spread_img, 255)
            cw = max(1, int(sw * reveal))
            vis[:, :cw] = spread_img[:, :cw]
            ax.imshow(vis)
            ax.axis("off")

        wr.write_fig(fig)
    wr.close()
    plt.close(fig)


def render_clip_06_treasure_island(ti_pack: dict, ev: dict) -> None:
    """6.80 s: Animated station-by-station sweep across 2,000 m Treasure Island section."""
    dur = 6.80
    n_frames = int(round(dur * FPS))
    vs = ti_pack["vs"]
    nz, nx = vs.shape
    x = ti_pack["x_m"]
    freq = ti_pack["freq"]
    mid = (freq >= 0.4) & (freq <= 2.5)
    err_col = np.mean(np.abs(np.log(np.maximum(ti_pack["tf_col"][:, mid], 1e-6)) - np.log(np.maximum(ti_pack["tf_true"][:, mid], 1e-6))), axis=1)
    err_v3 = np.mean(np.abs(np.log(np.maximum(ti_pack["tf_v3"][:, mid], 1e-6)) - np.log(np.maximum(ti_pack["tf_true"][:, mid], 1e-6))), axis=1)
    ti_mid = ev["external"]["ti"]["bands"]["mid"]

    st = int(np.argmin(np.abs(x - 420.0)))
    mask_f = freq >= 0.4
    fp = freq[mask_f]
    tft, tfc, tfa = ti_pack["tf_true"][st][mask_f], ti_pack["tf_col"][st][mask_f], ti_pack["tf_v3"][st][mask_f]

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor="white")
    wr = MP4Writer(OUT / "clip_06_treasure_island.mp4")

    for fi in range(n_frames):
        t = fi / FPS
        fig.clf()
        fig.text(0.05, 0.935, "Real site (zero-shot): Treasure Island, California", fontsize=26, fontweight="bold", color=NAVY, va="top")
        fig.text(0.05, 0.880, "AI model beats 1D across the entire 2,000 m section — cutting high-frequency error by 50%", fontsize=15, color=MUTED, va="top")

        sweep = ease(ramp(t, 0.2, 4.6))
        k_st = max(2, int(sweep * len(x)))
        x_cur = x[k_st - 1]

        # Top: Vs section with live vertical scan beam
        ax_top = fig.add_axes([0.075, 0.56, 0.82, 0.25])
        ax_top.imshow(vs, aspect="auto", origin="upper", cmap=CMAP_VS, norm=LogNorm(150, 2400), extent=[0, nx, nz, 0])
        ax_top.axvline(x_cur, color=GOLD, lw=3.2)
        ax_top.axvspan(max(0, x_cur - 90), x_cur, color=GOLD, alpha=0.20)
        ax_top.set_ylabel("Depth (m)", fontsize=14)
        ax_top.set_xticks([])
        ax_top.text(120, 32, r"Soft Bay Mud ($V_s \approx 140$ m/s)", color="white", fontsize=14, fontweight="bold")
        ax_top.text(1360, 48, "Bedrock Incline", color=GOLD, fontsize=14, fontweight="bold")
        ax_top.annotate("", xy=(1800, 68), xytext=(1200, 88), arrowprops=dict(arrowstyle="->,head_width=0.4", color=GOLD, lw=2.8))

        # Bottom-left: Live-tracing spatial error profile!
        ax_bl = fig.add_axes([0.088, BOT_SAFE + 0.05, 0.422, 0.27])
        ax_bl.plot(x[:k_st], err_col[:k_st], color=ONED, lw=2.5, ls="--", label=f"1D column ({ti_mid['col_log_l1']:.3f})")
        ax_bl.plot(x[:k_st], err_v3[:k_st], color=AI, lw=3.0, label=f"AI model ({ti_mid['v3_log_l1']:.3f})")
        ax_bl.fill_between(x[:k_st], err_v3[:k_st], err_col[:k_st], where=(err_v3[:k_st] < err_col[:k_st]), color=AI, alpha=0.18)
        ax_bl.scatter([x_cur], [err_v3[k_st - 1]], color=GOLD, edgecolor=AI, s=70, zorder=6)
        ax_bl.set_xlim(0, nx)
        ax_bl.set_ylim(0, 0.165)
        ax_bl.set_xlabel("Station position x (m)", fontsize=14)
        ax_bl.set_ylabel("Mean |log| error\n(0.4–2.5 Hz)", fontsize=13)
        ax_bl.grid(alpha=0.25)
        ax_bl.legend(loc="upper left", fontsize=12.5)

        # Bottom-right: Station spectrum draw-on + −50% badge pop
        ax_br = fig.add_axes([0.58, BOT_SAFE + 0.05, 0.34, 0.27])
        kf = max(2, int(ease(ramp(t, 1.4, 4.2)) * len(fp)))
        ax_br.semilogx(fp[:kf], tft[:kf], color=TRUTH, lw=2.8, label="OpenSees truth")
        ax_br.semilogx(fp[:kf], tfc[:kf], color=ONED, lw=2.2, ls="--", label="1D column")
        ax_br.semilogx(fp[:kf], tfa[:kf], color=AI, lw=2.8, label="AI model")
        ab = ease(ramp(t, 3.8, 4.8))
        ax_br.axvspan(2.5, 10.0, color="#56B4E9", alpha=0.18 * ab, zorder=0)
        ax_br.text(5.2, 3.6, "> 2.5 Hz\n−50% error", ha="center", va="center", fontsize=13, fontweight="bold", color=NAVY, alpha=ab)
        ax_br.set_xlim(0.4, 10.0)
        ax_br.set_xticks([0.4, 1, 2.5, 5, 10], ["0.4", "1", "2.5", "5", "10"])
        ax_br.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax_br.set_ylim(0, 8.6)
        ax_br.set_xlabel("Frequency (Hz)", fontsize=14)
        ax_br.set_ylabel(r"$|TF(f)|$", fontsize=14)
        ax_br.set_title("Station x = 420 m", fontsize=14.5, color=NAVY, pad=4)
        ax_br.grid(alpha=0.25)
        ax_br.legend(loc="upper right", fontsize=11.5)

        wr.write_fig(fig)
    wr.close()
    plt.close(fig)


def render_clip_07_nice_and_close(nice_pack: dict) -> None:
    """16.80 s: Animated Nice Basin zero-shot reveal (0-4.2s) -> Kinetic Closing sequence (4.2-16.8s)."""
    dur = 16.80
    n_frames = int(round(dur * FPS))
    vs = nice_pack["vs"]
    nz, nx = vs.shape
    x = nice_pack["x_m"]
    freq = nice_pack["freq"]
    norm_g = TwoSlopeNorm(vmin=-0.75, vcenter=0.0, vmax=0.75)

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor="white")
    wr = MP4Writer(OUT / "clip_07_nice_and_close.mp4")

    for fi in range(n_frames):
        t = fi / FPS
        fig.clf()

        if t < 4.2:
            # --- Part A: Animated Semblat Nice Basin zero-shot reveal ---
            fig.text(0.05, 0.935, "Real steep basin (zero-shot): Nice, France", fontsize=26, fontweight="bold", color=NAVY, va="top")
            fig.text(0.05, 0.880, "AI model captures coherent 2D basin wave-interference arcs — beating 1D across all bands", fontsize=15, color=MUTED, va="top")

            s1 = ease(ramp(t, 0.1, 1.8))
            s2 = ease(ramp(t, 0.8, 2.8))
            k1 = max(2, int(s1 * len(x)))
            k2 = max(2, int(s2 * len(x)))

            ax1 = fig.add_axes([0.07, 0.44, 0.39, 0.37])
            g1 = np.where(np.arange(len(x))[:, None] < k1, nice_pack["g_true"], np.nan)
            ax1.pcolormesh(_edges(x), _edges(freq, log=True), g1.T, cmap="RdBu_r", norm=norm_g, shading="flat")
            ax1.set_yscale("log")
            ax1.set_ylim(0.3, 10.0)
            ax1.set_xlim(x[0], x[-1])
            ax1.set_yticks([0.4, 1, 2.5, 5, 10], ["0.4", "1", "2.5", "5", "10"])
            ax1.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax1.set_ylabel("Frequency (Hz)")
            ax1.set_xticks([])
            ax1.set_title("OpenSees Truth: 2D amplification g(x, f)", color=TRUTH, fontsize=15.5, pad=8)

            ax2 = fig.add_axes([0.50, 0.44, 0.39, 0.37])
            g2 = np.where(np.arange(len(x))[:, None] < k2, nice_pack["g_v3"], np.nan)
            im2 = ax2.pcolormesh(_edges(x), _edges(freq, log=True), g2.T, cmap="RdBu_r", norm=norm_g, shading="flat")
            if k2 < len(x):
                ax2.axvline(x[k2 - 1], color=GOLD, lw=2.8)
            ax2.set_yscale("log")
            ax2.set_ylim(0.3, 10.0)
            ax2.set_xlim(x[0], x[-1])
            ax2.set_yticks([])
            ax2.set_xticks([])
            ax2.set_title("AI model: predicted g(x, f)", color=AI, fontsize=15.5, pad=8)

            cax = fig.add_axes([0.905, 0.44, 0.016, 0.37])
            cb = fig.colorbar(im2, cax=cax)
            cb.set_label(r"$g = \log|TF_{2D}| - \log|TF_{1D}|$", fontsize=12.5)

            ax_bot = fig.add_axes([0.07, BOT_SAFE + 0.04, 0.82, 0.18])
            ax_bot.imshow(vs, aspect="auto", origin="upper", cmap=CMAP_VS, norm=LogNorm(250, 2000), extent=[0, nx, nz, 0])
            ax_bot.set_xlabel("Horizontal distance x (m)")
            ax_bot.set_ylabel("Depth (m)")
            ax_bot.text(500, 34, "West basin (deep)", color="white", ha="center", va="center", fontsize=14, fontweight="bold")
            ax_bot.text(1500, 22, "East basin", color="white", ha="center", va="center", fontsize=14, fontweight="bold")

        else:
            # --- Part B: Kinetic Closing Sequence (4.2..16.8s) ---
            tl = t - 4.2
            ax_bar = fig.add_axes([0, 0.96, 1, 0.04])
            ax_bar.set_facecolor(NAVY)
            ax_bar.set_xticks([])
            ax_bar.set_yticks([])
            for sp in ax_bar.spines.values():
                sp.set_visible(False)

            # Animated subtle seismic wave line across background
            ax_w = fig.add_axes([0.08, 0.18, 0.84, 0.12])
            ax_w.axis("off")
            wx = np.linspace(0, 10, 400)
            wy = np.sin(wx * 4.0 - tl * 4.5) * np.exp(-((wx - 5.0) / 2.2) ** 2)
            ax_w.plot(wx, wy, color=AI, lw=2.5, alpha=0.22)
            ax_w.set_ylim(-1.4, 1.4)

            if tl < 5.8:
                # 1:13.4 - 1:19.2: "This is a step toward 2D site response in everyday design..."
                a1 = ease(ramp(tl, 0.0, 0.9))
                dy = 0.025 * (1.0 - a1)
                fig.text(0.5, 0.62 - dy, "Toward 2D site response", fontsize=42, fontweight="bold", color=NAVY, ha="center", alpha=a1)
                a2 = ease(ramp(tl, 0.7, 1.6))
                fig.text(0.5, 0.51, "in everyday geotechnical design", fontsize=34, fontweight="bold", color=AI, ha="center", alpha=a2)
                a3 = ease(ramp(tl, 2.8, 3.8))
                fig.text(0.5, 0.39, "Fast  ·  Physics-guided  ·  Built for earthquake-prone regions", fontsize=18, color=MUTED, ha="center", alpha=a3)
            else:
                # 1:19.2 - 1:26.0: "So next time, we won't be surprised. I'm Kurt Soncco, UC Berkeley."
                tc = tl - 5.8
                a1 = ease(ramp(tc, 0.0, 0.8))
                a2 = ease(ramp(tc, 1.4, 2.3))
                a3 = ease(ramp(tc, 2.0, 2.9))
                fig.text(0.5, 0.68, "So next time, we won't be surprised.", fontsize=38, fontweight="bold", color=NAVY, ha="center", alpha=a1)
                fig.text(0.5, 0.52, "Kurt Walter Soncco Sinchi", fontsize=30, fontweight="bold", color=TRUTH, ha="center", alpha=a2)
                fig.text(0.5, 0.43, "UC Berkeley  ·  Geo-Institute", fontsize=21, fontweight="bold", color=AI, ha="center", alpha=a3)
                fig.text(0.5, 0.35, "Advisor: Prof. Mohamad Mahdi Hallal", fontsize=17, color=MUTED, ha="center", alpha=a3)
                fig.text(0.5, 0.27, "ASCE 2027 AI in Civil Engineering Student Competition", fontsize=15, color=MUTED, ha="center", alpha=a3)

        wr.write_fig(fig)
    wr.close()
    plt.close(fig)


def main() -> None:
    apply_style()
    ev = json.loads(EVAL_JSON.read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading latest AI model {CKPT.parent.name} on {device}...", flush=True)
    model, _ = load_v3_checkpoint(CKPT, device)
    cache = Cache(CACHE_DIR, include_troughs=True)

    ext_root = VARDOMAIN_DIR / "external" / "grids"
    ti_pack = predict_external(
        model, "ti", "Treasure Island",
        ext_root / "ti_center_vs.npz", ext_root / "ti_run" / "score.npz", ext_root / "ti_run" / "score.json",
        760.0, device,
    )
    nice_pack = predict_external(
        model, "nice", "Semblat Nice Basin",
        ext_root / "nice_vs.npz", ext_root / "nice_run" / "nice_score.npz", ext_root / "nice_run" / "nice_score.json",
        1399.0, device,
    )
    sec_pack = predict_manifold_samples(model, cache, device, max_samples=1)[0]

    render_clip_02_1d_vs_2d(sec_pack)
    render_clip_03_why_ai(sec_pack)
    render_clip_04_neural_operator(sec_pack, cache)
    render_clip_05_results_synth(sec_pack, ev)
    render_clip_06_treasure_island(ti_pack, ev)
    render_clip_07_nice_and_close(nice_pack)
    print("ALL 6 ANIMATED CLIPS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
