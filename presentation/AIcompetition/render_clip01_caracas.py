#!/usr/bin/env python3
"""Render voice-synced 15.60s (468 frames, 1920x1080, 30fps) opening animation for Los Palos Grandes, Caracas.

Synced to Kurt's narration_trimmed.wav:
  0.20 - 3.70s: "June 2026. An earthquake doublet strikes Venezuela."
  3.94 - 6.72s: "In Caracas, Los Palos Grandes is damaged again—"
  7.00 - 8.95s: "just like in July 1967." -> 1967 M6.6 card pops & highlights!
  9.18 - 12.74s: "Soft basin soils amplified the shaking up to five times." -> waves + 1x -> 2.5x -> 5x glow!
  12.98 - 15.60s: "We knew this. So why does it keep happening?" -> clean question card.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_clip01")

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("/home/kurt-/surrogate-seismic-waves/presentation/AIcompetition/out/clips/clip_01_caracas.mp4")
OUT.parent.mkdir(parents=True, exist_ok=True)
FFMPEG = "/home/kurt-/.cache/uv/archive-v0/R2MwAF8o8ZBKXi5w/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2"

W, H, FPS = 1920, 1080, 30
DPI = 120
FIG_W, FIG_H = W / DPI, H / DPI
DUR = 15.60
N_FRAMES = int(round(DUR * FPS))

NAVY = "#003262"
BASIN = "#0E4D7A"
ROCK = "#F4E8C8"
AMBER = "#C4820E"
GOLD = "#F5B700"
RED = "#C84B31"
MUTED = "#5A6470"
TRUTH = "#141414"
GRAY_BLDG = "#8A8D91"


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


def main() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans"],
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })

    # Basin geometry (x in 0..100, y=0 is surface, negative is depth, positive is elevation/buildings)
    bx = np.array([4, 15, 32, 50, 63, 72, 82, 86])
    by = np.array([0, -4.5, -12.0, -21.0, -28.0, -28.0, -10.0, 0.0])

    # El Avila mountain on north (right) side
    mx = np.array([86, 91, 96, 100])
    my = np.array([0, 7, 16, 16])

    # Buildings along surface: (x_center, width, height, is_lpg)
    buildings = [
        (11, 2.5, 1.8, False),
        (16, 2.5, 3.0, False),
        (22, 2.5, 2.8, False),
        (28, 2.5, 4.0, False),
        (34, 2.5, 4.6, False),
        (40, 2.5, 5.4, False),
        (45, 2.5, 6.2, False),
        (51, 2.6, 8.2, False),
        (58, 2.8, 10.5, True),
        (63, 2.8, 12.2, True),
        (67, 2.8, 11.4, True),
        (72, 2.8, 9.8, True),
        (77, 2.5, 5.8, False),
        (82, 2.5, 3.2, False),
    ]

    # Amplification bars: (x_pos, height_target, label, t_start)
    amp_bars = [
        (19.0, 3.5, "≈ 1×",   9.25),
        (42.5, 6.8, "≈ 2.5×", 9.95),
        (69.5, 11.2, "≈ 5×",  10.75),
    ]

    cmd = [
        FFMPEG, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        "-preset", "fast", "-movflags", "+faststart",
        str(OUT),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor="white")

    # Precompute doublet seismogram waveform for opening 0..3.8s
    st = np.linspace(0, 10, 600)
    seis = (
        0.75 * np.sin(st * 22.0) * np.exp(-((st - 2.6) / 0.55) ** 2)
        + 1.00 * np.sin(st * 19.0) * np.exp(-((st - 6.4) / 0.70) ** 2)
    )

    for fi in range(N_FRAMES):
        t = fi / FPS
        fig.clf()

        if t < 3.80:
            # --- ACT 1A (0.00 - 3.80s): June 2026 Earthquake Doublet in Venezuela ---
            a_date = ease(ramp(t, 0.15, 0.75))
            a_sub = ease(ramp(t, 1.55, 2.30))
            fig.text(0.5, 0.72, "JUNE 24, 2026", fontsize=44, fontweight="bold", color=NAVY, ha="center", alpha=a_date)
            fig.text(0.5, 0.61, "M7.2 & M7.5 Earthquake Doublet  ·  Venezuela", fontsize=26, fontweight="bold", color=RED, ha="center", alpha=a_sub)
            fig.text(0.5, 0.535, "San Felipe & Catia La Mar — shaking strikes Caracas", fontsize=18, color=MUTED, ha="center", alpha=a_sub)

            # Animated dual-shock seismogram tracing across screen
            ax_s = fig.add_axes([0.12, 0.24, 0.76, 0.24])
            ax_s.set_xlim(0, 10)
            ax_s.set_ylim(-1.35, 1.35)
            ax_s.axis("off")
            k = max(2, int(ease(ramp(t, 0.2, 3.4)) * len(st)))
            ax_s.axhline(0, color="#D4DCE4", lw=1.2)
            ax_s.plot(st[:k], seis[:k], color=NAVY, lw=2.8)
            if k > int(0.28 * len(st)):
                ax_s.text(2.6, 1.05, "M7.2  San Felipe", ha="center", fontsize=14, fontweight="bold", color=AMBER)
            if k > int(0.66 * len(st)):
                ax_s.text(6.4, 1.12, "M7.5  Catia La Mar", ha="center", fontsize=15, fontweight="bold", color=RED)

        else:
            # --- ACT 1B (3.80 - 15.60s): Los Palos Grandes Basin Cross-Section ---
            # Reserve bottom 18% for burned-in captions!
            ax = fig.add_axes([0.04, 0.19, 0.92, 0.56])
            ax.set_xlim(0, 100)
            ax.set_ylim(-33, 21)
            ax.axis("off")

            a_basin = ease(ramp(t, 3.80, 4.65))

            # Rock background below surface + El Avila slope
            rock_x = [0, 86, 91, 96, 100, 100, 0]
            rock_y = [0, 0, 7, 16, 16, -33, -33]
            ax.fill(rock_x, rock_y, color=ROCK, alpha=a_basin, zorder=1)
            ax.plot([0, 86], [0, 0], color=NAVY, lw=2.2, alpha=a_basin, zorder=3)
            ax.plot(mx, my, color=NAVY, lw=2.2, alpha=a_basin, zorder=3)
            ax.text(95.5, 18.0, "El Ávila", fontsize=14, fontweight="bold", color=TRUTH, ha="center", alpha=a_basin)
            ax.text(90, -28.5, "Rock (Vs ≈ 2,500 m/s)", fontsize=12.5, color=MUTED, ha="center", alpha=a_basin)
            ax.text(2, -2.5, "S", fontsize=13, fontweight="bold", color=MUTED, alpha=a_basin)
            ax.text(93, -2.5, "N", fontsize=13, fontweight="bold", color=MUTED, alpha=a_basin)

            # Soft sediment basin polygon
            ax.fill(bx, by, color=BASIN, alpha=0.92 * a_basin, zorder=2)
            ax.plot(bx, by, color=NAVY, lw=1.8, alpha=a_basin, zorder=3)
            ax.text(44, -13.5, "Soft sediment basin\n(> 300 m deep)", fontsize=14, fontweight="bold", color="white", ha="center", va="center", alpha=a_basin, zorder=4)

            # Buildings rising smoothly at 4.1..5.1s
            b_grow = ease_out(ramp(t, 4.10, 5.10))
            for xc, bw, bh, is_lpg in buildings:
                col = AMBER if is_lpg else GRAY_BLDG
                ax.add_patch(mpatches.Rectangle((xc - bw / 2, 0), bw, bh * b_grow, facecolor=col, edgecolor="none", alpha=a_basin, zorder=4))

            # Los Palos Grandes highlight oval & label (4.4s+)
            a_lpg = ease(ramp(t, 4.35, 5.10))
            ax.add_patch(mpatches.Ellipse((65.0, 5.0), 21.0, 12.0, facecolor=GOLD, alpha=0.18 * a_lpg, zorder=3))
            ax.text(65.0, 18.5, "Los Palos Grandes", fontsize=17, fontweight="bold", color=AMBER, ha="center", alpha=a_lpg, zorder=6)

            # Top-right card: 2026 M7.5 (always visible from 3.9s+)
            a_2026 = ease(ramp(t, 3.90, 4.60))
            fig.text(0.54, 0.935, "2026  M7.5", fontsize=28, fontweight="bold", color=NAVY, va="top", alpha=a_2026)
            fig.text(0.54, 0.875, "San Felipe & Catia La Mar earthquakes", fontsize=14.5, fontweight="bold", color=TRUTH, va="top", alpha=a_2026)
            fig.text(0.54, 0.835, "Los Palos Grandes again among the worst-hit districts", fontsize=12.5, color=MUTED, va="top", alpha=a_2026)

            # Top-left card: 1967 M6.6 — POPS IN RIGHT AT 6.95s ("just like in July 1967")!
            if t >= 6.85:
                a_1967 = ease_out(ramp(t, 6.85, 7.55))
                pulse_67 = 1.0 + 0.08 * np.sin((t - 6.85) * 6.0) * np.exp(-(t - 6.85) * 0.9)
                # Subtle highlight box behind 1967 M6.6
                ax_h = fig.add_axes([0.045, 0.79, 0.44, 0.16])
                ax_h.axis("off")
                ax_h.add_patch(mpatches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor="#FFF6E5", edgecolor=AMBER, lw=2.4, alpha=0.95 * a_1967))
                fig.text(0.065, 0.935, "JULY 1967  ·  M6.6", fontsize=28 * pulse_67, fontweight="bold", color=RED, va="top", alpha=a_1967)
                fig.text(0.065, 0.875, "Caracas earthquake", fontsize=14.5, fontweight="bold", color=TRUTH, va="top", alpha=a_1967)
                fig.text(0.065, 0.835, "Damage concentrated in 10–14-story buildings above deepest soil", fontsize=12.5, color=MUTED, va="top", alpha=a_1967)

            # Animated seismic waves in basin + 1x -> 2.5x -> 5x amplification (9.15s+)
            if t >= 9.10:
                aw = ease(ramp(t, 9.10, 9.70))
                # Rising shear wave inside basin toward Los Palos Grandes
                zy = np.linspace(-27.0, -0.5, 160)
                zx = 65.0 + 2.2 * np.sin(zy * 0.75 - t * 14.0) * (1.0 + 0.8 * (zy + 27.0) / 27.0)
                ax.plot(zx, zy, color=GOLD, lw=3.2, alpha=0.90 * aw, zorder=5)
                # Reflected edge wave from steep north edge
                ry = np.linspace(-13.0, -0.5, 90)
                rx = 81.0 - (ry + 13.0) * 1.1 + 1.0 * np.sin(ry * 0.9 - t * 12.0)
                ax.plot(rx, ry, color="#56B4E9", lw=2.4, alpha=0.80 * aw, zorder=5)

                # Grow amplification bars: 1x -> 2.5x -> 5x
                for bx_pos, bh_max, blbl, t_st in amp_bars:
                    if t >= t_st:
                        g = ease_out(ramp(t, t_st, t_st + 0.65))
                        is_5x = (blbl == "≈ 5×")
                        bar_c = RED if is_5x else NAVY
                        bar_w = 2.6 if is_5x else 1.8
                        ax.add_patch(mpatches.Rectangle((bx_pos - bar_w / 2, 0), bar_w, bh_max * g, facecolor=bar_c, edgecolor="white" if is_5x else "none", lw=1.5, zorder=7))
                        if g > 0.6:
                            if is_5x:
                                # BOLD PULSING 5x HIGHLIGHT CALLOUT!
                                p5 = 1.0 + 0.12 * np.sin((t - t_st) * 9.0) * np.exp(-(t - t_st) * 0.5)
                                ax.text(
                                    bx_pos, bh_max * g + 2.0, "≈ 5× AMPLIFICATION",
                                    ha="center", va="bottom", fontsize=17.5 * p5, fontweight="bold", color="white",
                                    bbox=dict(boxstyle="round,pad=0.38", facecolor=RED, edgecolor=GOLD, lw=2.4),
                                    zorder=9,
                                )
                            else:
                                ax.text(bx_pos, bh_max * g + 1.1, blbl, ha="center", va="bottom", fontsize=14, fontweight="bold", color=NAVY, zorder=8)

            # Final beat (13.0 - 15.6s): subtle dim + crisp centered question
            if t >= 13.10:
                aq = ease(ramp(t, 13.10, 14.10))
                ax_ov = fig.add_axes([0, 0.17, 1, 0.83])
                ax_ov.axis("off")
                ax_ov.add_patch(mpatches.Rectangle((0, 0), 1, 1, facecolor="white", alpha=0.78 * aq))
                fig.text(0.5, 0.61, "We knew this.", fontsize=30, fontweight="bold", color=MUTED, ha="center", alpha=aq)
                aq2 = ease(ramp(t, 13.95, 14.65))
                fig.text(0.5, 0.49, "So why does it keep happening?", fontsize=42, fontweight="bold", color=NAVY, ha="center", alpha=aq2)

            # Subtle source credit above caption band
            if t < 13.5:
                fig.text(0.05, 0.195, "Schematic N–S section through Los Palos Grandes (after Seed et al. 1972; Semblat et al. 2009; 2026 reports).", fontsize=10.5, color=MUTED, alpha=a_basin)

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].tobytes()
        proc.stdin.write(buf)

    proc.stdin.close()
    proc.wait()
    plt.close(fig)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
