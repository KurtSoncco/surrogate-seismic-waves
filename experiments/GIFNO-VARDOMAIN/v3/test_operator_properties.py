#!/usr/bin/env python3
"""Part 1 Operator Theory, Function-Space Certification, Super-Resolution & Higher-Modes Suite.

Strictly scoped to 2-layer horizontal variable-soil domains (iid:test):
  1. Mesh-Free & Cross-Resolution Check (off-grid continuous x+delta, and CNO bandlimited
     reference projection vs. raw input coarsening across dx_in in {1, 2, 4, 8} m).
  2. Zero-Shot Spatial (15 m -> 5 m -> 1 m) & Spectral (1x -> 2x -> 4x) Super-Resolution.
  3. Function-Space Certification Probes (inspired by Hsiang, George, & Anandkumar 2026,
     arXiv:2611.09038v1): continuous off-grid 1D identity (CoV=0) & Z2 mirror certificates,
     input velocity perturbation-tube bounds Vs * exp(+-eps), spatial/spectral derivative
     bounds, and W < 500 m (100 m, 250 m) variable-zone crop stability.
  4. Higher-Modes Quantification (f / f0 harmonics: f0, 3*f0, 5*f0+ and H1_f derivative
     skill in 2.5-10 Hz): direct head-to-head of frozen LOGLO-POD (P128n128) vs. GSR-ResNO
     and 1D SoP baselines.

Follows NOMENCLATURE.md (Delta_TF, Crameri/Okabe-Ito palettes, 190 mm, 600 DPI PNG + PDF).
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import tempfile
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
REPO = VARDOMAIN_DIR.parents[1]
CASE7A_DIR = REPO / "experiments" / "case7a"
for _p in (str(VARDOMAIN_DIR), str(CASE7A_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data import Cache, IID_STRIP0, eval_records, resample_columns  # noqa: E402
from v3.eval_expanded_suite import CENTER_STATION  # noqa: E402
from v3.eval_v3 import load_v3_checkpoint  # noqa: E402
from v3.physics_invariants import VS_REF_MPS, ZETA_REF, resolved_frequency_mask  # noqa: E402
from v3.train_v3 import FastV3Dataset, collate_v3  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

BOX_PART1_ROOT = Path("/mnt/box/GIG Lab - UC Berkeley/Projects/Neural Operator/sdee_paper/part_1")
SCRATCH_PART1_OUT = VARDOMAIN_DIR / "analysis" / "part1_scratch"
MM_TO_IN = 1.0 / 25.4
W_DOUBLE = 190.0 * MM_TO_IN

STYLE_1D: dict[str, tuple[str, str, str | None, float]] = {
    "2D OpenSees FE": ("#000000", "-", None, 1.3),
    "1D Elastic Col": ("#7F7F7F", "--", None, 0.9),
    "LOGLO-POD (P128n128)": ("#E69F00", "-.", "s", 1.1),
    "pretell_500m": ("#009E73", "-", "^", 0.9),
    "dmult_3x": ("#882255", (0, (3, 1, 1, 1)), "D", 0.9),
    "GSR-ResNO (IID-500m)": ("#332288", "--", "v", 1.05),
    "GSR-ResNO (IID-500+pads)": ("#44AA99", "--", "P", 1.15),
    "GSR-ResNO (IID-LocalScale)": ("#0072B2", "-", "o", 1.25),
    "GSR-ResNO (S0+IID-500m)": ("#D55E00", "-", "s", 1.2),
    "GSR-ResNO (S0+IID-500m lowLR)": ("#CC79A7", "-.", "D", 1.05),
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.2,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.7,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        for ext in ("png", "pdf"):
            tmp_p = Path(td) / f"{stem}.{ext}"
            fig.savefig(tmp_p, dpi=600, bbox_inches="tight", pad_inches=0.04)
            shutil.copyfile(tmp_p, fig_dir / f"{stem}.{ext}")
    plt.close(fig)
    print(f"Saved {stem}.png and {stem}.pdf", flush=True)


def _despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _add_panel_label(ax: plt.Axes, label: str, x: float = -0.14, y: float = 1.05) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=9.0, fontweight="bold", va="bottom", ha="left")


def _tex_escape(val: object) -> str:
    s = str(val).replace("\\_", "_").replace("\\%", "%")
    return s.replace("_", "\\_").replace("%", "\\%")


def _save_csv_tex(rows: list[dict], stem: Path) -> None:
    if not rows:
        return
    stem.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with open(stem.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    lines = ["\\begin{tabular}{" + "l" * 2 + "r" * max(0, len(cols) - 2) + "}", "\\hline"]
    lines.append(" & ".join(_tex_escape(c) for c in cols) + " \\\\")
    lines.append("\\hline")
    for r in rows:
        lines.append(" & ".join(_tex_escape(r[c]) for c in cols) + " \\\\")
    lines.extend(["\\hline", "\\end{tabular}"])
    stem.with_suffix(".tex").write_text("\n".join(lines) + "\n")


def _load_clean_width_gen_p1(width_gen_dir: Path | None = None) -> dict[int, list[Path]]:
    """Return f2 == 10.0 Hz 2-layer horizontal variable-soil FE .npz paths by active width W (50..1500 m)."""
    wdir = (REPO / "data" / "vardomain" / "width_gen_p1") if width_gen_dir is None else Path(width_gen_dir)
    by_w: dict[int, list[Path]] = {}
    if not wdir.is_dir():
        return by_w
    for p in sorted(wdir.glob("*.npz")):
        if "cov0" in p.stem:
            continue
        d = np.load(p)
        f2_hz = float(d["f2_hz"])
        if abs(f2_hz - 10.0) > 1e-2:
            raise ValueError(f"Refusing f2 != 10.0 Hz file in Part 1 width certification: {p} (f2={f2_hz})")
        by_w.setdefault(int(d["vs"].shape[1]), []).append(p)
    return by_w


def _pack_width_gen_npz(npz_path: Path, device: torch.device, *, pad_m: int = 384) -> dict[str, torch.Tensor]:
    """Pack a clean f2 == 10.0 Hz 2-layer horizontal variable-soil FE section (buffers already stripped)."""
    d = np.load(npz_path)
    f1_hz = float(d["f1_hz"])
    f2_hz = float(d["f2_hz"])
    if abs(f2_hz - 10.0) > 1e-2:
        raise ValueError(f"Expected f2 == 10.0 Hz in {npz_path}, got {f2_hz}")
    vs = np.asarray(d["vs"], dtype=np.float64)
    zeta = np.asarray(d["zeta"], dtype=np.float64)
    lv = np.log(np.maximum(vs, 1.0) / VS_REF_MPS).astype(np.float32)
    lz = np.log(np.maximum(zeta, 1e-6) / ZETA_REF).astype(np.float32)
    lv_p = np.pad(lv, ((0, 0), (pad_m, pad_m)), mode="edge")
    lz_p = np.pad(lz, ((0, 0), (pad_m, pad_m)), mode="edge")
    rm_p = np.ones_like(lv_p, dtype=np.float32)
    return {
        "log_vs": torch.as_tensor(lv_p[None], device=device),
        "log_zeta": torch.as_tensor(lz_p[None], device=device),
        "row_mask": torch.as_tensor(rm_p[None], device=device),
        "log_f1": torch.tensor([float(np.log(max(f1_hz, 1e-3)))], dtype=torch.float32, device=device),
        "log_f2": torch.tensor([float(np.log(max(f2_hz, 1e-3)))], dtype=torch.float32, device=device),
        "pad_m": pad_m,
        "width": int(vs.shape[1]),
        "x_m": np.asarray(d["x_m"], dtype=np.float64),
        "log_tf_true": np.asarray(d["log_tf"], dtype=np.float32),
        "log_tf_1d": np.asarray(d["log_tf1d"], dtype=np.float32),
        "vs_raw": vs,
    }


def _pack_iid_crop(
    cache: Cache,
    run_idx: int,
    width: int,
    start: int,
    device: torch.device,
    *,
    pad_m: int = 384,
) -> dict[str, torch.Tensor]:
    """Pack a 2-layer horizontal IID variable-zone crop of arbitrary width (e.g. 100..1500 m)."""
    camp, j = cache.campaign(int(run_idx))
    n_act = int(camp.n_active[j])
    src = np.arange(width, dtype=np.float64) + (start - IID_STRIP0)
    vs = resample_columns(np.asarray(camp.vs[j, :n_act], dtype=np.float64), src)
    zeta = resample_columns(np.asarray(camp.zeta[j, :n_act], dtype=np.float64), src)
    lv = np.log(np.maximum(vs, 1.0) / VS_REF_MPS).astype(np.float32)
    lz = np.log(np.maximum(zeta, 1e-6) / ZETA_REF).astype(np.float32)
    lv_p = np.pad(lv, ((0, 0), (pad_m, pad_m)), mode="edge")
    lz_p = np.pad(lz, ((0, 0), (pad_m, pad_m)), mode="edge")
    rm_p = np.ones_like(lv_p, dtype=np.float32)
    lf1 = float(np.log(max(float(camp.f1[j]), 1e-3)))
    lf2 = float(np.log(max(float(camp.f2[j]), 1e-3)))
    rec_x_local = (IID_STRIP0 + np.asarray(camp.rec_x, dtype=np.float64) - start)
    return {
        "log_vs": torch.as_tensor(lv_p[None], device=device),
        "log_zeta": torch.as_tensor(lz_p[None], device=device),
        "row_mask": torch.as_tensor(rm_p[None], device=device),
        "log_f1": torch.tensor([lf1], dtype=torch.float32, device=device),
        "log_f2": torch.tensor([lf2], dtype=torch.float32, device=device),
        "pad_m": pad_m,
        "width": width,
        "rec_x_local": rec_x_local,
        "log_tf_true": np.asarray(camp.log_tf[j], dtype=np.float32),
        "log_tf_1d": np.asarray(camp.log_tf1d[j], dtype=np.float32),
    }


@torch.no_grad()
def run_meshfree_superres_and_cert(
    models: list[tuple[str, torch.nn.Module]],
    cache: Cache,
    device: torch.device,
    out_dir: Path,
    *,
    n_probe: int = 32,
    ci_width_rows: list[dict] | None = None,
) -> list[dict]:
    """Tests 1-3: Mesh-free, Spatial/Spectral SR, Function-Space Certification & W<500m crops."""
    recs_500 = [r for r in eval_records(cache, "test", families=("iid",), widths=(500,), positions=1) if r["kind"] == "run" and r["width"] == 500][:n_probe]
    freq_1x = np.asarray(cache.freq, dtype=np.float64)
    freq_2x = np.geomspace(freq_1x[0], freq_1x[-1], freq_1x.size * 2 - 1)
    freq_4x = np.geomspace(freq_1x[0], freq_1x[-1], freq_1x.size * 4 - 3)
    f1_t = torch.as_tensor(freq_1x, dtype=torch.float32, device=device)
    f2_t = torch.as_tensor(freq_2x, dtype=torch.float32, device=device)
    f4_t = torch.as_tensor(freq_4x, dtype=torch.float32, device=device)

    cert_rows: list[dict] = []
    dx_list = (1, 2, 4, 8)
    dx_plot_data: dict[str, tuple[list[float], list[float]]] = {}
    tube_plot_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    sr_plot_data: dict[str, dict[str, np.ndarray]] = {}
    width_plot_data: dict[str, list[float]] = {}

    for lbl, model in models:
        model.eval()
        # 1A. Off-grid continuous query smoothness (delta in {0.25, 0.50, 0.75} m)
        offgrid_l1, offgrid_linf = [], []
        for delta in (0.25, 0.50, 0.75):
            d_l1, d_inf = [], []
            for rec in recs_500[:16]:
                pk = _pack_iid_crop(cache, rec["index"], 500, int(rec["start"]), device)
                q0 = torch.as_tensor((pk["rec_x_local"] + pk["pad_m"])[None], dtype=torch.float32, device=device)
                qd = q0 + float(delta)
                pr = torch.zeros((1, q0.shape[1], f1_t.numel()), dtype=torch.float32, device=device)
                g0 = model.forward_fields(pk["log_vs"], pk["log_zeta"], pk["row_mask"], pk["log_f1"], pk["log_f2"], q0, pr, f1_t)["g_pred"].float()
                gd = model.forward_fields(pk["log_vs"], pk["log_zeta"], pk["row_mask"], pk["log_f1"], pk["log_f2"], qd, pr, f1_t)["g_pred"].float()
                diff = (gd - g0).abs()
                d_l1.append(float(diff.mean().item()))
                d_inf.append(float(diff.max().item()))
            offgrid_l1.append(np.mean(d_l1))
            offgrid_linf.append(np.mean(d_inf))
            cert_rows.append({
                "model": lbl, "check": f"offgrid_dx_{delta:.2f}m",
                "mean_l1": round(float(np.mean(d_l1)), 6),
                "max_linf": round(float(np.max(d_inf)), 6),
            })

        # 1B. Input grid discretization: CNO bandlimited projection vs raw unprojected coarsening
        cno_drifts, raw_drifts = [], []
        for dx_in in dx_list:
            c_err, r_err = [], []
            for rec in recs_500[:16]:
                pk = _pack_iid_crop(cache, rec["index"], 500, int(rec["start"]), device)
                q0 = torch.as_tensor((pk["rec_x_local"] + pk["pad_m"])[None], dtype=torch.float32, device=device)
                pr = torch.zeros((1, q0.shape[1], f1_t.numel()), dtype=torch.float32, device=device)
                g_ref = model.forward_fields(pk["log_vs"], pk["log_zeta"], pk["row_mask"], pk["log_f1"], pk["log_f2"], q0, pr, f1_t)["g_pred"].float()
                if dx_in == 1:
                    c_err.append(0.0)
                    r_err.append(0.0)
                    continue
                # Coarsen along x by avg_pool2d((1, dx_in)) on 4D (B, 1, Z, X)
                w_tot = pk["log_vs"].shape[-1]
                h_tot = pk["log_vs"].shape[-2]
                lv_c = F.interpolate(pk["log_vs"].unsqueeze(1), size=(h_tot, w_tot // dx_in), mode="area").squeeze(1)
                lz_c = F.interpolate(pk["log_zeta"].unsqueeze(1), size=(h_tot, w_tot // dx_in), mode="area").squeeze(1)
                rm_c = torch.ones_like(lv_c)
                # (a) CNO bandlimited projection back to reference 1 m bandlimit
                lv_proj = F.interpolate(lv_c.unsqueeze(1), size=(h_tot, w_tot), mode="bilinear", align_corners=False).squeeze(1)
                lz_proj = F.interpolate(lz_c.unsqueeze(1), size=(h_tot, w_tot), mode="bilinear", align_corners=False).squeeze(1)
                g_cno = model.forward_fields(lv_proj, lz_proj, pk["row_mask"], pk["log_f1"], pk["log_f2"], q0, pr, f1_t)["g_pred"].float()
                c_err.append(float((g_cno - g_ref).abs().mean().item()))
                # (b) Raw unprojected tensor fed at dx_m=dx_in without reference projection
                q_raw = q0 / float(dx_in)
                g_raw = model.forward_fields(lv_c, lz_c, rm_c, pk["log_f1"], pk["log_f2"], q_raw, pr, f1_t, dx_m=float(dx_in))["g_pred"].float()
                r_err.append(float((g_raw - g_ref).abs().mean().item()))
            cno_drifts.append(float(np.mean(c_err)))
            raw_drifts.append(float(np.mean(r_err)))
            cert_rows.append({
                "model": lbl, "check": f"input_dx_{dx_in}m_cno_proj",
                "mean_l1": round(float(np.mean(c_err)), 5),
                "max_linf": round(float(np.mean(r_err)), 5),
            })
        dx_plot_data[lbl] = (cno_drifts, raw_drifts)

        # 2. Zero-shot Spatial (15m -> 5m -> 1m) & Spectral (1x -> 2x -> 4x) Super-Resolution
        pk_ex = _pack_iid_crop(cache, recs_500[8]["index"], 500, int(recs_500[8]["start"]), device)
        x_15m = pk_ex["rec_x_local"]  # 21 stations at 15 m spacing in [100, 400]
        x_5m = np.arange(100.0, 400.1, 5.0)
        x_1m = np.arange(100.0, 400.1, 1.0)
        outs_sr = {}
        for tag, x_arr in [("15m", x_15m), ("5m", x_5m), ("1m", x_1m)]:
            qt = torch.as_tensor((x_arr + pk_ex["pad_m"])[None], dtype=torch.float32, device=device)
            pr = torch.zeros((1, qt.shape[1], f1_t.numel()), dtype=torch.float32, device=device)
            g_out = model.forward_fields(pk_ex["log_vs"], pk_ex["log_zeta"], pk_ex["row_mask"], pk_ex["log_f1"], pk_ex["log_f2"], qt, pr, f1_t)["g_pred"][0].float().cpu().numpy()
            outs_sr[tag] = (x_arr, g_out)
        # Spatial derivative bound ||d_x Delta_TF|| on 1 m dense grid
        dx_grad = np.abs(np.diff(outs_sr["1m"][1], axis=0))  # per 1 m
        cert_rows.append({
            "model": lbl, "check": "spatial_sr_1m_dx_grad",
            "mean_l1": round(float(np.mean(dx_grad)), 5),
            "max_linf": round(float(np.percentile(dx_grad, 99)), 5),
        })
        # Spectral SR 1x -> 4x at center station
        qc = torch.tensor([[250.0 + pk_ex["pad_m"]]], dtype=torch.float32, device=device)
        g_f1 = model.forward_fields(pk_ex["log_vs"], pk_ex["log_zeta"], pk_ex["row_mask"], pk_ex["log_f1"], pk_ex["log_f2"], qc, torch.zeros((1, 1, f1_t.numel()), device=device), f1_t)["g_pred"][0, 0].float().cpu().numpy()
        g_f2 = model.forward_fields(pk_ex["log_vs"], pk_ex["log_zeta"], pk_ex["row_mask"], pk_ex["log_f1"], pk_ex["log_f2"], qc, torch.zeros((1, 1, f2_t.numel()), device=device), f2_t)["g_pred"][0, 0].float().cpu().numpy()
        g_f4 = model.forward_fields(pk_ex["log_vs"], pk_ex["log_zeta"], pk_ex["row_mask"], pk_ex["log_f1"], pk_ex["log_f2"], qc, torch.zeros((1, 1, f4_t.numel()), device=device), f4_t)["g_pred"][0, 0].float().cpu().numpy()
        sr_shared_err = float(np.max(np.abs(g_f4[::4] - g_f1[: g_f4[::4].size])))
        df_grad = np.abs(np.diff(g_f4) / np.diff(np.log(freq_4x)))
        cert_rows.append({
            "model": lbl, "check": "spectral_sr_4x_consistency",
            "mean_l1": round(sr_shared_err, 6),
            "max_linf": round(float(np.percentile(df_grad, 99)), 4),
        })
        sr_plot_data[lbl] = {
            "x_15m": x_15m, "g_15m": outs_sr["15m"][1],
            "x_1m": x_1m, "g_1m": outs_sr["1m"][1],
            "g_true_15m": pk_ex["log_tf_true"] - pk_ex["log_tf_1d"],
        }

        # 3A. Analytical Function-Space Certificates on dense 1m x 2x-f grid (CoV=0 & Z2 Mirror)
        lv_cov0 = pk_ex["log_vs"][:, :, pk_ex["pad_m"] : pk_ex["pad_m"] + 1].expand_as(pk_ex["log_vs"]).contiguous()
        lz_cov0 = pk_ex["log_zeta"][:, :, pk_ex["pad_m"] : pk_ex["pad_m"] + 1].expand_as(pk_ex["log_zeta"]).contiguous()
        q_dense = torch.as_tensor((x_1m + pk_ex["pad_m"])[None], dtype=torch.float32, device=device)
        pr_d2 = torch.zeros((1, q_dense.shape[1], f2_t.numel()), dtype=torch.float32, device=device)
        g_cov0 = model.forward_fields(lv_cov0, lz_cov0, pk_ex["row_mask"], pk_ex["log_f1"], pk_ex["log_f2"], q_dense, pr_d2, f2_t)["g_pred"].float()

        w_tot = pk_ex["log_vs"].shape[-1]
        q_off = q_dense + 0.37  # non-integer off-grid points!
        q_mir = (float(w_tot - 1) - q_off).flip(dims=[1])
        g_fwd = model.forward_fields(pk_ex["log_vs"], pk_ex["log_zeta"], pk_ex["row_mask"], pk_ex["log_f1"], pk_ex["log_f2"], q_off, pr_d2, f2_t)["g_pred"].float()
        g_mir = model.forward_fields(pk_ex["log_vs"].flip(-1), pk_ex["log_zeta"].flip(-1), pk_ex["row_mask"].flip(-1), pk_ex["log_f1"], pk_ex["log_f2"], q_mir, pr_d2, f2_t)["g_pred"].float().flip(dims=[1])
        mir_err = float((g_fwd - g_mir).abs().max().item())
        cert_rows.append({
            "model": lbl, "check": "cert_cov0_and_z2_mirror_dense",
            "mean_l1": round(float(g_cov0.abs().max().item()), 8),
            "max_linf": round(mir_err, 6),
        })

        # 3B. Input Velocity Perturbation-Tube Bounds Vs * exp(+-eps) across continuous 1m grid
        q_1m = torch.as_tensor((x_1m + pk_ex["pad_m"])[None], dtype=torch.float32, device=device)
        pr_1m = torch.zeros((1, q_1m.shape[1], f1_t.numel()), dtype=torch.float32, device=device)
        g_base = model.forward_fields(pk_ex["log_vs"], pk_ex["log_zeta"], pk_ex["row_mask"], pk_ex["log_f1"], pk_ex["log_f2"], q_1m, pr_1m, f1_t)["g_pred"][0].float().cpu().numpy()
        for eps in (0.01, 0.02, 0.05):
            g_up = model.forward_fields(pk_ex["log_vs"] + eps, pk_ex["log_zeta"], pk_ex["row_mask"], pk_ex["log_f1"], pk_ex["log_f2"], q_1m, pr_1m, f1_t)["g_pred"][0].float().cpu().numpy()
            g_dn = model.forward_fields(pk_ex["log_vs"] - eps, pk_ex["log_zeta"], pk_ex["row_mask"], pk_ex["log_f1"], pk_ex["log_f2"], q_1m, pr_1m, f1_t)["g_pred"][0].float().cpu().numpy()
            half_w = 0.5 * (np.abs(g_up - g_base) + np.abs(g_dn - g_base))
            cert_rows.append({
                "model": lbl, "check": f"cert_tube_eps_{int(eps*100)}pct",
                "mean_l1": round(float(np.mean(half_w)), 5),
                "max_linf": round(float(np.max(half_w)), 5),
            })
            if eps == 0.05:
                c_idx = len(x_1m) // 2
                tube_plot_data[lbl] = (freq_1x, g_base[c_idx], np.minimum(g_dn[c_idx], g_up[c_idx]), np.maximum(g_dn[c_idx], g_up[c_idx]))

        # 4. Active variable-soil domain width probe (strictly f2 == 10.0 Hz, 2-layer uniform-trend IID physics!):
        #    - W in {50, 100, 250, 1000, 1500} m: clean 2D OpenSees FE ground truth from data/vardomain/width_gen_p1
        #    - W == 500 m: iid:test 2D OpenSees FE ground truth (f2 == 10.0 Hz)
        #    Uses pooled ratio-of-means skill S = 1 - sum(E_model) / sum(E_1D) matching analysis/metrics.py.
        clean_wg_by_w = _load_clean_width_gen_p1()
        widths_eval = (50, 100, 250, 500, 1000, 1500)
        w_means = []
        for w_test in widths_eval:
            sum_abs_delta = 0.0
            sum_ep = 0.0
            sum_ec = 0.0
            sum_cnt = 0.0
            if w_test == 500:
                for rec in recs_500[:24]:
                    camp_r, jr = cache.campaign(int(rec["index"]))
                    assert abs(float(camp_r.f2[jr]) - 10.0) < 1e-2, f"Expected f2==10Hz in iid:test, got {camp_r.f2[jr]}"
                    pk_w = _pack_iid_crop(cache, rec["index"], 500, IID_STRIP0, device)
                    q_fe = torch.as_tensor((pk_w["rec_x_local"] + pk_w["pad_m"])[None], dtype=torch.float32, device=device)
                    pr_fe = torch.as_tensor(pk_w["log_tf_1d"][None], dtype=torch.float32, device=device)
                    out_w = model.forward_fields(pk_w["log_vs"], pk_w["log_zeta"], pk_w["row_mask"], pk_w["log_f1"], pk_w["log_f2"], q_fe, pr_fe, f1_t)
                    gw = out_w["g_pred"][0].float().cpu().numpy()
                    lp_fe = out_w["log_tf_pred"][0].float().cpu().numpy()
                    f_res_500 = resolved_frequency_mask(out_w["f_res_hz"], f1_t)[0].cpu().numpy()
                    assert np.all(np.isfinite(gw)), f"Non-finite output at W={w_test}m"
                    sum_abs_delta += float(np.sum(np.abs(gw[f_res_500])))
                    sum_ep += float(np.sum(np.abs((lp_fe - pk_w["log_tf_true"])[f_res_500])))
                    sum_ec += float(np.sum(np.abs((pk_w["log_tf_1d"] - pk_w["log_tf_true"])[f_res_500])))
                    sum_cnt += float(np.sum(f_res_500))
            else:
                for npz_p in clean_wg_by_w.get(w_test, []):
                    pk_s = _pack_width_gen_npz(npz_p, device)
                    keep_s = (pk_s["x_m"] >= 5.0) & (pk_s["x_m"] <= w_test - 5.0)
                    q_fe = torch.as_tensor((pk_s["x_m"][keep_s] + pk_s["pad_m"])[None], dtype=torch.float32, device=device)
                    pr_fe = torch.as_tensor(pk_s["log_tf_1d"][keep_s][None], dtype=torch.float32, device=device)
                    out_s = model.forward_fields(pk_s["log_vs"], pk_s["log_zeta"], pk_s["row_mask"], pk_s["log_f1"], pk_s["log_f2"], q_fe, pr_fe, f1_t)
                    gs = out_s["g_pred"][0].float().cpu().numpy()
                    lp_s = out_s["log_tf_pred"][0].float().cpu().numpy()
                    f_res_s = resolved_frequency_mask(out_s["f_res_hz"], f1_t)[0].cpu().numpy()
                    assert np.all(np.isfinite(gs)), f"Non-finite output at W={w_test}m"
                    lt_s = pk_s["log_tf_true"][keep_s]
                    lc_s = pk_s["log_tf_1d"][keep_s]
                    sum_abs_delta += float(np.sum(np.abs(gs[f_res_s])))
                    sum_ep += float(np.sum(np.abs((lp_s - lt_s)[f_res_s])))
                    sum_ec += float(np.sum(np.abs((lc_s - lt_s)[f_res_s])))
                    sum_cnt += float(np.sum(f_res_s))
            pooled_skill = (1.0 - sum_ep / max(sum_ec, 1e-12)) if sum_cnt > 0.0 else 0.0
            mean_abs_delta = (sum_abs_delta / max(sum_cnt, 1.0)) if sum_cnt > 0.0 else 0.0
            w_means.append(float(pooled_skill))
            cert_rows.append({
                "model": lbl, "check": f"width_varsoil_{w_test}m_absdelta_and_skill",
                "mean_l1": round(float(mean_abs_delta), 5),
                "max_linf": round(float(pooled_skill), 4),
            })
        width_plot_data[lbl] = w_means

    _save_csv_tex(cert_rows, out_dir / "tables" / "operator_certification_metrics")

    # Plot 2x2 SDEE Figure: fig_p1_10_operator_meshfree_superres_cert
    fig, axes = plt.subplots(2, 2, figsize=(W_DOUBLE, 128 * MM_TO_IN))
    fig.subplots_adjust(hspace=0.38, wspace=0.28)

    # (a) Input grid invariance: CNO bandlimited projection vs raw unprojected coarsening
    ax0 = axes[0, 0]
    for lbl in dx_plot_data:
        col, _ls, mk, lw = STYLE_1D.get(lbl, ("#0072B2", "-", "o", 1.1))
        cno_d, raw_d = dx_plot_data[lbl]
        short = (
            lbl.replace("GSR-ResNO ", "")
            .replace("(", "")
            .replace(")", "")
            .replace("IID-LocalScale", "IID-LS")
            .replace("IID-500+pads", "IID+pads")
            .replace("S0+IID-500m lowLR", "S0+IID lowLR")
            .replace("S0+IID-500m", "S0+IID")
        )
        ax0.plot(dx_list, cno_d, color=col, ls="-", marker=mk or "o", markersize=3.5, lw=lw, label=f"{short} (CNO)")
        ax0.plot(dx_list, raw_d, color=col, ls=":", marker="x", markersize=3.5, lw=0.9, alpha=0.75, label=f"{short} (raw)")
    ax0.set_xlim(0.7, 8.3)
    ax0.set_ylim(-0.008, 0.205)
    ax0.set_xlabel("Input mesh spacing $\\Delta x_{\\mathrm{in}}$ (m)")
    ax0.set_ylabel("Drift $|\\widehat{\\Delta}_{\\mathrm{TF}}(\\Delta x_{\\mathrm{in}})-\\widehat{\\Delta}_{\\mathrm{TF}}(1\\,\\mathrm{m})|$")
    ax0.set_title("Discretization invariance (CNO vs. raw)")
    ax0.legend(frameon=False, fontsize=6.5, ncol=2, loc="lower right", bbox_to_anchor=(1.02, 0.12), columnspacing=0.6, handletextpad=0.3, handlelength=1.4)
    _despine(ax0)
    _add_panel_label(ax0, "(a)")

    # (b) Zero-shot spatial super-resolution (15 m training receivers -> 1 m continuous surface readout)
    ax1 = axes[0, 1]
    f_slice_idx = int(np.argmin(np.abs(freq_1x - 2.0)))  # 2.0 Hz spatial profile
    ref_sr = next(iter(sr_plot_data.values()))
    ax1.plot(ref_sr["x_15m"], ref_sr["g_true_15m"][:, f_slice_idx], "ko", markersize=3.2, label="2D FE (15 m)")
    for lbl, d_sr in sr_plot_data.items():
        col, ls, _mk, lw = STYLE_1D.get(lbl, ("#0072B2", "-", None, 1.1))
        short_sr = (
            lbl.replace("GSR-ResNO ", "")
            .replace("(", "")
            .replace(")", "")
            .replace("IID-LocalScale", "IID-LS")
            .replace("IID-500+pads", "IID+pads")
            .replace("S0+IID-500m lowLR", "S0+IID lowLR")
            .replace("S0+IID-500m", "S0+IID")
        )
        ax1.plot(d_sr["x_1m"], d_sr["g_1m"][:, f_slice_idx], color=col, ls=ls, lw=lw, label=f"{short_sr} (1 m)")
    ax1.set_ylim(-0.21, 0.39)
    ax1.set_xlabel("Surface position $x$ (m)")
    ax1.set_ylabel("$\\Delta_{\\mathrm{TF}}(x, f=2\\,\\mathrm{Hz})$")
    ax1.set_title("Zero-shot spatial super-resolution ($15\\to 1$ m)")
    ax1.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper center", columnspacing=0.6, handletextpad=0.3, handlelength=1.4)
    _despine(ax1)
    _add_panel_label(ax1, "(b)", x=-0.18)

    # (c) Function-space perturbation tube Vs * exp(+-5%)
    ax2 = axes[1, 0]
    for lbl, (f_arr, g_b, g_lo, g_hi) in tube_plot_data.items():
        col, ls, _mk, lw = STYLE_1D.get(lbl, ("#0072B2", "-", None, 1.1))
        ax2.semilogx(f_arr, g_b, color=col, ls=ls, lw=lw, label=f"{lbl.replace('GSR-ResNO ', '')} ($\\pm 5\\%$)")
        ax2.fill_between(f_arr, g_lo, g_hi, color=col, alpha=0.20, lw=0)
    ax2.axhline(0.0, color="#7F7F7F", ls="--", lw=0.7)
    ax2.set_xlim(0.1, 10.0)
    ax2.set_xlabel("Frequency $f$ (Hz)")
    ax2.set_ylabel("$\\widehat{\\Delta}_{\\mathrm{TF}}(x_c, f)$")
    ax2.set_title("Function-space perturbation tube ($V_s e^{\\pm 0.05}$)")
    ax2.legend(frameon=False, fontsize=6.5)
    _despine(ax2)
    _add_panel_label(ax2, "(c)")

    # (d) Variable-soil domain width FE skill from 50 m (<500 m) to 1500 m (>500 m, pure f2=10 Hz 2-layer horizontal FE)
    ax3 = axes[1, 1]
    widths_all = [50, 100, 250, 500, 1000, 1500]
    ci_w_map: dict[tuple[int, str], tuple[float, float]] = {}
    if ci_width_rows:
        for cr in ci_width_rows:
            if (
                cr.get("dataset") == "width_gen_p1"
                and cr.get("unit") == "domain_record"
                and cr.get("band") == "overall"
                and cr.get("metric") == "skill"
                and str(cr.get("width_m")).isdigit()
            ):
                ci_w_map[(int(cr["width_m"]), str(cr["method"]))] = (float(cr["ci_low"]), float(cr["ci_high"]))
    jitter_w = {
        "GSR-ResNO (IID-500m)": 0.96,
        "GSR-ResNO (IID-500+pads)": 0.99,
        "GSR-ResNO (IID-LocalScale)": 1.02,
        "GSR-ResNO (S0+IID-500m)": 1.05,
        "GSR-ResNO (S0+IID-500m lowLR)": 1.08,
    }
    for lbl, wm in width_plot_data.items():
        col, ls, mk, lw = STYLE_1D.get(lbl, ("#0072B2", "-", "o", 1.1))
        xs_w = [float(w) * (jitter_w.get(lbl, 1.0) if ci_w_map else 1.0) for w in widths_all]
        if ci_w_map and lbl in ("GSR-ResNO (IID-LocalScale)", "GSR-ResNO (IID-500m)"):
            y_lo = [max(0.0, wm[i] - ci_w_map[(w, lbl)][0]) if (w, lbl) in ci_w_map else 0.0 for i, w in enumerate(widths_all)]
            y_hi = [max(0.0, ci_w_map[(w, lbl)][1] - wm[i]) if (w, lbl) in ci_w_map else 0.0 for i, w in enumerate(widths_all)]
            ax3.errorbar(xs_w, wm, yerr=[y_lo, y_hi], color=col, ls=ls, marker=mk or "o", markersize=3.5, lw=lw, capsize=2.0, elinewidth=0.8, label=lbl.replace("GSR-ResNO ", ""))
        else:
            ax3.plot(xs_w, wm, color=col, ls=ls, marker=mk or "o", markersize=3.5, lw=lw, label=lbl.replace("GSR-ResNO ", ""))
    ax3.axhline(0.0, color="#000000", ls=":", lw=0.7)
    ax3.axvline(500, color="#7F7F7F", ls="--", lw=0.7, label="$W_{\\mathrm{train}}=500$ m")
    ax3.set_xscale("log")
    ax3.set_xticks(widths_all)
    ax3.set_xticklabels([f"{w/1000:g}k" if w >= 1000 else str(w) for w in widths_all], fontsize=6.5)
    ax3.xaxis.set_minor_formatter(plt.NullFormatter())
    ax3.set_xlabel("Active variable-soil domain width $W$ (m)")
    ax3.set_ylabel("2D FE Skill $S$ vs. 1D col ($f_2=10$ Hz)")
    ax3.set_title("Horizontal width generalization (50\u20131500 m)")
    ax3.legend(frameon=False, fontsize=6.5, ncol=2)
    _despine(ax3)
    _add_panel_label(ax3, "(d)")

    _save_fig(fig, out_dir / "figures", "fig_p1_10_operator_meshfree_superres_cert")
    return cert_rows


@torch.no_grad()
def run_higher_modes_head_to_head(
    models: list[tuple[str, torch.nn.Module]],
    cache: Cache,
    h5_dir: Path,
    sop_dir: Path,
    frozen_p128_npz: Path,
    device: torch.device,
    out_dir: Path,
    *,
    batch_size: int = 16,
    ci_hm_rows: list[dict] | None = None,
) -> list[dict]:
    """Test 4: Higher-modes (f/f0 harmonics: f0, 3*f0, 5*f0+ & H1_f derivative skill): LOGLO-POD vs GSR-ResNO."""
    recs = [r for r in eval_records(cache, "test", families=("iid",), widths=(500,), positions=1) if r["kind"] == "run" and r["width"] == 500]
    runs_arr = np.array([int(r["index"]) for r in recs], dtype=np.int64)
    freq = np.asarray(cache.freq, dtype=np.float64)
    dlnf = np.diff(np.log(freq))

    # Load exact site f0 = Vs1 / (4*H)
    f0_site = np.empty(runs_arr.size, dtype=np.float64)
    for i, rid in enumerate(runs_arr):
        with h5py.File(h5_dir / f"run_{int(rid)}.h5", "r") as h:
            pa = h["params"].attrs
            H = float(pa["H_discretized"] if "H_discretized" in pa else pa["H"])
            f0_site[i] = float(pa["Vs1"]) / max(4.0 * H, 1.0)

    sop = np.load(sop_dir / "sop_synthetic_iid.npz")
    lt = np.log(np.clip(sop["tf_true"], 1e-6, None))
    lc = np.log(np.clip(sop["tf_col"], 1e-6, None))
    fm = np.asarray(sop["f_mask"], dtype=bool)

    preds_center: dict[str, np.ndarray] = {
        "pretell_500m": np.log(np.clip(sop["pretell_500m"], 1e-6, None)),
        "dmult_3x": np.log(np.clip(sop["dmult_3x"], 1e-6, None)),
    }

    # Align frozen P128n128 (LOGLO-POD) center-station curves by run index!
    if frozen_p128_npz.is_file():
        p128 = np.load(frozen_p128_npz)
        run_to_row = {int(r): k for k, r in enumerate(p128["run"])}
        idx_map = [run_to_row[int(r)] for r in runs_arr]
        preds_center["LOGLO-POD (P128n128)"] = np.asarray(p128["log_pred"][idx_map], dtype=np.float64)

    # Evaluate GSR-ResNO checkpoints on all 720 horizontal IID test records
    ds = FastV3Dataset(cache, recs, seed=0, jitter=False, return_complex=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_v3, num_workers=0)
    f_t = torch.as_tensor(freq, dtype=torch.float32, device=device)
    for lbl, model in models:
        model.eval()
        chunks = []
        for batch in loader:
            out = model.forward_fields(
                batch["log_vs"].to(device), batch["log_zeta"].to(device), batch["row_mask"].to(device),
                batch["log_f1"].to(device), batch["log_f2"].to(device),
                batch["query"].to(device), batch["prior"].to(device), f_t,
            )
            chunks.append(out["log_tf_pred"][:, CENTER_STATION, :].float().cpu().numpy())
        preds_center[lbl] = np.concatenate(chunks, axis=0)

    # Dimensionless frequency matrix f / f0: shape (N, F)
    f_over_f0 = freq[None, :] / f0_site[:, None]
    harmonic_windows = [
        ("Mode 0 (f0: 0.7-1.4)", 0.7, 1.4),
        ("Mode 1 (3f0: 2.2-3.8)", 2.2, 3.8),
        ("Mode 2+ (5f0+: 4.0-10)", 4.0, 10.0),
    ]
    hi_mask_f = (freq >= 2.5) & (freq <= 10.0)
    hi_edge_mask = hi_mask_f[:-1] & hi_mask_f[1:]

    gt_delta = lt - lc
    gt_d_df = np.diff(gt_delta, axis=1) / dlnf[None, :]  # d(Delta_TF)/d(ln f)
    zero_d_df = np.zeros_like(gt_d_df)

    hm_rows: list[dict] = []
    # Continuous f/f0 skill curves across 18 log-spaced bins in [0.5, 10.0]
    ratio_edges = np.geomspace(0.5, 10.0, 19)
    ratio_centers = np.sqrt(ratio_edges[:-1] * ratio_edges[1:])
    ratio_curves: dict[str, np.ndarray] = {}

    for mname, lp in preds_center.items():
        row_d: dict[str, str | float] = {"method": mname}
        err_p = np.abs(lp - lt)
        err_c = np.abs(lc - lt)
        for h_lbl, r_lo, r_hi in harmonic_windows:
            hm = fm & (f_over_f0 >= r_lo) & (f_over_f0 <= r_hi)
            ep = float(np.mean(err_p[hm]))
            ec = float(np.mean(err_c[hm]))
            sk = 1.0 - ep / max(ec, 1e-12)
            key_s = h_lbl.split("(")[0].strip().lower().replace(" ", "_").replace("+", "p")
            row_d[f"{key_s}_el1"] = round(ep, 4)
            row_d[f"{key_s}_skill"] = round(sk, 4)

        # High-frequency (2.5-10 Hz) spectral derivative H1_f skill
        pred_delta = lp - lc
        pred_d_df = np.diff(pred_delta, axis=1) / dlnf[None, :]
        fm_edges = fm[:, :-1] & fm[:, 1:] & hi_edge_mask[None, :]
        h1_err = float(np.mean(np.abs(pred_d_df[fm_edges] - gt_d_df[fm_edges])))
        h1_col = float(np.mean(np.abs(zero_d_df[fm_edges] - gt_d_df[fm_edges])))
        row_d["h1f_high_err"] = round(h1_err, 4)
        row_d["h1f_high_skill"] = round(1.0 - h1_err / max(h1_col, 1e-12), 4)
        hm_rows.append(row_d)

        c_vals = []
        for bi in range(len(ratio_centers)):
            bm = fm & (f_over_f0 >= ratio_edges[bi]) & (f_over_f0 < ratio_edges[bi + 1])
            if np.sum(bm) < 50:
                c_vals.append(np.nan)
            else:
                c_vals.append(1.0 - float(np.mean(err_p[bm])) / max(float(np.mean(err_c[bm])), 1e-12))
        ratio_curves[mname] = np.array(c_vals)

    _save_csv_tex(hm_rows, out_dir / "tables" / "higher_modes_metrics")

    # Plot 1x3 SDEE Figure: fig_p1_09_higher_modes_analysis
    ci_hm_map: dict[tuple[str, str], tuple[float, float]] = {}
    if ci_hm_rows:
        for cr in ci_hm_rows:
            if cr.get("unit") == "record" and cr.get("metric") == "skill":
                ci_hm_map[(str(cr["method"]), str(cr["mode"]))] = (float(cr["ci_low"]), float(cr["ci_high"]))

    fig = plt.figure(figsize=(W_DOUBLE, 92 * MM_TO_IN))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.14, 1.18, 0.98], wspace=0.68)

    # (a) Continuous Skill S(f / f0) across harmonic orders
    ax0 = fig.add_subplot(gs[0, 0])
    for h_mult, h_tag in [(1.0, "$f_0$"), (3.0, "$3f_0$"), (5.0, "$5f_0$"), (7.0, "$7f_0$")]:
        ax0.axvline(h_mult, color="#CBD5E1", ls=":", lw=0.8, zorder=1)
        ax0.text(h_mult, 0.96, h_tag, fontsize=6.5, ha="center", va="top", color="#475569")
    for mname, c_arr in ratio_curves.items():
        if mname == "dmult_3x":
            continue  # off-chart negative (-1.8), kept in table
        col, ls, mk, lw = STYLE_1D.get(mname, ("#555555", "-", None, 1.0))
        ax0.semilogx(ratio_centers, c_arr, color=col, ls=ls, lw=lw, marker=mk, markersize=2.6, label=mname)
    ax0.axhline(0.0, color="#7F7F7F", ls="--", lw=0.7)
    ax0.set_xlim(0.5, 10.0)
    ax0.set_ylim(-0.45, 1.0)
    ax0.set_xlabel("Dimensionless harmonic order $f / f_0$")
    ax0.set_ylabel("Skill $S(f / f_0)$ vs. 1D col")
    ax0.set_title("Skill across soil harmonics")
    _despine(ax0)
    _add_panel_label(ax0, "(a)")

    def _concise_method(name: str) -> str:
        return (
            name.replace("GSR-ResNO (S0+IID-500m lowLR)", "S0+IID-500m (low)")
            .replace("GSR-ResNO (S0+IID-500m)", "S0+IID-500m")
            .replace("GSR-ResNO (IID-LocalScale)", "IID-LocalScale")
            .replace("GSR-ResNO (IID-500+pads)", "IID-500+pads")
            .replace("GSR-ResNO (IID-500m)", "IID-500m")
            .replace("LOGLO-POD (P128n128)", "LOGLO-POD")
            .replace("pretell_500m", "Pretell 500m")
        )

    # (b) Grouped bars: Mode 0 (f0) vs Mode 1 (3f0) vs Mode 2+ (5f0+) with 95% bootstrap CIs
    ax1 = fig.add_subplot(gs[0, 1])
    plot_methods = [r for r in hm_rows if r["method"] != "dmult_3x"]
    x_pos = np.arange(len(plot_methods))
    bw = 0.25
    for offset, col_key, mode_key, color, alpha_v, lbl_m in [
        (-bw, "mode_0_skill", "mode_0_f0", "#0072B2", 0.95, "$f_0$ (0.7\u20131.4)"),
        (0.0, "mode_1_skill", "mode_1_3f0", "#009E73", 0.85, "$3f_0$ (2.2\u20133.8)"),
        (+bw, "mode_2p_skill", "mode_2p_5f0p", "#D55E00", 0.85, "$5f_0+$ (4\u201310)"),
    ]:
        vals_m = [float(r[col_key]) for r in plot_methods]
        yerr_lo, yerr_hi = [], []
        for r, v in zip(plot_methods, vals_m):
            ci_t = ci_hm_map.get((str(r["method"]), mode_key))
            yerr_lo.append(max(0.0, v - ci_t[0]) if ci_t else 0.0)
            yerr_hi.append(max(0.0, ci_t[1] - v) if ci_t else 0.0)
        yerr_arg = [yerr_lo, yerr_hi] if ci_hm_map else None
        ax1.bar(
            x_pos + offset, vals_m, yerr=yerr_arg, width=bw, color=color, alpha=alpha_v,
            capsize=1.8, error_kw={"elinewidth": 0.7, "ecolor": "#1E293B"}, label=lbl_m,
        )
    ax1.axhline(0.0, color="#000000", lw=0.7)
    short_lbls = [_concise_method(str(r["method"])) for r in plot_methods]
    ax1.set_xticks(x_pos, short_lbls, rotation=32, ha="right", fontsize=6.5)
    ax1.set_ylabel("Harmonic Skill $S$")
    ax1.set_title("Higher-mode win vs. LOGLO-POD", pad=6)
    ax1.legend(frameon=False, fontsize=6.5, loc="lower right")
    _despine(ax1)
    _add_panel_label(ax1, "(b)", x=-0.22, y=1.08)

    # (c) Spectral derivative H1_f skill in 2.5-10 Hz with 95% bootstrap CIs
    ax2 = fig.add_subplot(gs[0, 2])
    y_pos = np.arange(len(plot_methods))
    for yi, r in enumerate(plot_methods):
        mname = str(r["method"])
        col = STYLE_1D.get(mname, ("#555555", "-", None, 1.0))[0]
        v = float(r["h1f_high_skill"])
        ci_t = ci_hm_map.get((mname, "h1f_high"))
        if ci_t:
            xerr = [[max(0.0, v - ci_t[0])], [max(0.0, ci_t[1] - v)]]
            ax2.barh(yi, v, xerr=xerr, height=0.55, color=col, alpha=0.88, capsize=2.0, error_kw={"elinewidth": 0.7, "ecolor": "#1E293B"})
            tx = max(v, ci_t[1], 0.0) + 0.02
        else:
            ax2.barh(yi, v, height=0.55, color=col, alpha=0.88)
            tx = max(v, 0.0) + 0.02
        ax2.text(tx, yi, f"{v:+.2f}", va="center", ha="left", fontsize=6.5)
    ax2.axvline(0.0, color="#000000", lw=0.7)
    ax2.set_yticks(y_pos, short_lbls, fontsize=6.5)
    ax2.set_xlim(-0.08, 0.65)
    ax2.set_xlabel("$H^1_f$ skill (2.5\u201310 Hz)")
    ax2.set_title("Spectral sharpness")
    _despine(ax2)
    _add_panel_label(ax2, "(c)")

    handles, leg_lbls = ax0.get_legend_handles_labels()
    fig.legend(handles, leg_lbls, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=False, fontsize=6.5)
    _save_fig(fig, out_dir / "figures", "fig_p1_09_higher_modes_analysis")
    return hm_rows


def parse_models(items: list[str]) -> list[tuple[str, Path]]:
    out = []
    for it in items:
        lbl, p = it.split("=", 1)
        out.append((lbl.strip(), Path(p.strip())))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", required=True, help="label=/path/to/best_model.pt")
    ap.add_argument("--cache", type=Path, default=REPO / "data" / "vardomain" / "cache_t2")
    ap.add_argument("--h5-dir", type=Path, default=REPO / "data" / "gifno_h5")
    ap.add_argument("--sop-dir", type=Path, default=REPO / "checkpoints" / "vardomain" / "v3_operator" / "sop_sdee_n100_dmult_v2")
    ap.add_argument("--frozen-p128", type=Path, default=REPO / "experiments" / "GIFNO-VARDOMAIN" / "analysis" / "frozen" / "center_iid.npz")
    ap.add_argument("--out-dir", type=Path, default=SCRATCH_PART1_OUT)
    ap.add_argument("--allow-direct-box-write", action="store_true", help="Allow direct write into canonical sdee_paper/part_1 (reserved for build_part1_sdee_assets.py)")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    if args.out_dir.resolve() == BOX_PART1_ROOT.resolve() and not args.allow_direct_box_write:
        raise SystemExit(
            f"Refusing direct overwrite of canonical {BOX_PART1_ROOT}; "
            "run v3/build_part1_sdee_assets.py or pass --out-dir <scratch>."
        )

    (args.out_dir / "tables").mkdir(parents=True, exist_ok=True)
    (args.out_dir / "figures").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = Cache(args.cache, include_troughs=True)
    loaded = [(lbl, load_v3_checkpoint(ckpt, device)[0]) for lbl, ckpt in parse_models(args.models)]

    # Run mesh-free, super-res, certification & width probes on all loaded pure-IID models
    run_meshfree_superres_and_cert(loaded, cache, device, args.out_dir)

    # Run higher-modes head-to-head against frozen LOGLO-POD (P128n128) and SoP
    run_higher_modes_head_to_head(
        loaded, cache, args.h5_dir, args.sop_dir, args.frozen_p128, device, args.out_dir, batch_size=args.batch,
    )
    print(f"Completed operator properties & higher-modes suite -> {args.out_dir}", flush=True)


# ---------------------------------------------------------------------------
# Pytest Automated Operator Invariance & Rayleigh-f2 Hygiene Verification
# ---------------------------------------------------------------------------
def test_width_gen_p1_f2_10hz_and_cov0_control() -> None:
    """Verify every Part 1 width_gen_p1 file has exact f2 == 10.0 Hz and 100m CoV=0 control has ~0 residual."""
    wdir = REPO / "data" / "vardomain" / "width_gen_p1"
    assert wdir.is_dir(), f"Missing {wdir}"
    by_w = _load_clean_width_gen_p1(wdir)
    assert set(by_w.keys()) == {50, 100, 250, 1000, 1500}
    for w_m, paths in by_w.items():
        assert len(paths) == 6, f"Expected 6 realizations at W={w_m}m, got {len(paths)}"
    ctrl = np.load(wdir / "canon__wg_ctrl_cov0_w0100m.npz")
    assert abs(float(ctrl["f2_hz"]) - 10.0) < 1e-3
    freq = np.asarray(np.load(REPO / "data" / "vardomain" / "cache_t2" / "freq.npy"), dtype=np.float64)
    mid_m = (freq >= 0.4) & (freq <= 2.5)
    diff_ctrl = np.abs(ctrl["log_tf"] - ctrl["log_tf1d"])
    assert float(np.mean(diff_ctrl[:, mid_m])) < 0.01
    assert float(np.mean(diff_ctrl)) < 0.04


def test_local_scale_cno_exact_1d_parity_and_pad_invariance() -> None:
    """Verify width-invariant local-scale CNO preserves exact 1D (CoV=0), Z2 mirror symmetry, and pad stability."""
    from v3.operator_v3 import SeisOperatorV3

    torch.manual_seed(0)
    net = SeisOperatorV3(
        readout="warped",
        arch_version="v4",
        base_channels=16,
        head_hidden=48,
        xf_hidden=32,
        f_coarse=64,
        n_scatter_steps=2,
        use_rayleigh_anchors=False,
        gate_radii_m=(15, 50, 125, 250),
        coarse_contrast_radius_m=250.0,
        alpha_mask_attn=True,
        min_decay_per_cell=0.025,
    ).eval()
    freq = torch.logspace(-1, 1, 128)
    lf1 = torch.zeros(1)
    lf2 = torch.tensor([float(np.log(10.0))])

    # 1. Exact CoV=0 1D identity (Delta_TF == 0.0 bit-exact)
    lv_1d = torch.zeros(1, 48, 160)
    lv_1d[:, :36, :] = float(np.log(200.0 / 400.0))
    lv_1d[:, 36:, :] = float(np.log(1100.0 / 400.0))
    lz_1d = torch.zeros_like(lv_1d)
    rm_1d = torch.ones_like(lv_1d)
    q = torch.linspace(20.0, 140.0, 9).unsqueeze(0)
    pr = torch.zeros(1, 9, 128)
    with torch.no_grad():
        g_1d = net.forward_fields(lv_1d, lz_1d, rm_1d, lf1, lf2, q, pr, freq)["g_pred"]
    assert float(g_1d.abs().max()) == 0.0

    # 2. Exact Z2 horizontal reflection symmetry on heterogeneous 2-layer field
    rng = np.random.default_rng(7)
    het = rng.normal(0.0, 0.22, size=(36, 80)).astype(np.float32)
    lv_2d = np.full((48, 80), np.log(1100.0 / 400.0), dtype=np.float32)
    lv_2d[:36, :] = np.log(200.0 / 400.0) + het
    lz_2d = np.zeros_like(lv_2d)
    q_loc = np.array([15.0, 30.0, 40.0, 62.0], dtype=np.float32)

    def _eval_with_pad(lv_arr: np.ndarray, q_arr: np.ndarray, pad_m: int) -> np.ndarray:
        lv_p = torch.from_numpy(np.pad(lv_arr, ((0, 0), (pad_m, pad_m)), mode="edge"))[None]
        lz_p = torch.from_numpy(np.pad(lz_2d, ((0, 0), (pad_m, pad_m)), mode="edge"))[None]
        rm_p = torch.ones_like(lv_p)
        qt = torch.from_numpy(q_arr + float(pad_m))[None]
        prt = torch.zeros(1, len(q_arr), 128)
        with torch.no_grad():
            return net.forward_fields(lv_p, lz_p, rm_p, lf1, lf2, qt, prt, freq)["g_pred"][0].numpy()

    g_fwd = _eval_with_pad(lv_2d, q_loc, pad_m=128)
    g_mir = _eval_with_pad(lv_2d[:, ::-1].copy(), (79.0 - q_loc), pad_m=128)
    assert float(np.max(np.abs(g_fwd - g_mir))) < 1e-5

    # 3. Pad-width stability across 96 m vs 512 m flat replicate flanks on an 80 m active strip
    g_p96 = _eval_with_pad(lv_2d, q_loc, pad_m=96)
    g_p512 = _eval_with_pad(lv_2d, q_loc, pad_m=512)
    assert np.all(np.isfinite(g_p96)) and np.all(np.isfinite(g_p512))
    assert float(np.max(np.abs(g_p96 - g_p512))) < 1e-2


def test_legacy_iid_checkpoints_load_strict() -> None:
    """Verify existing h1/h2/h3 checkpoints load cleanly with strict=True via load_v3_checkpoint."""
    device = torch.device("cpu")
    for name in ("h1_iid_500m", "h2_iid_500_1000_1500m", "h3_s0_iid_500m"):
        ckpt = REPO / "checkpoints" / "vardomain" / "v3_operator" / name / "best_model.pt"
        if ckpt.is_file():
            model, cfg = load_v3_checkpoint(ckpt, device)
            assert cfg["no_rayleigh_anchors"] is True
            assert not model.use_rayleigh_anchors


def test_ablation_groups_and_channel_importance() -> None:
    """Verify channel-group ablations mask only expected encoder channels, keep Z2/1D invariants, and importance runs."""
    from v3.channel_importance_v3 import compute_channel_importance
    from v3.operator_v3 import SeisOperatorV3
    from v3.physics_invariants import (
        CH_COL_LOG_F0,
        CH_COL_LOG_IMP,
        CH_DX_LOG_VS,
        CH_DZ_LOG_VS,
        CH_LOG_VS,
        CH_LOG_ZETA,
        CH_RAY_LOG_F1,
        CH_RAY_LOG_F2,
        CH_ROW_MASK,
        CH_TTS_FRAC,
        CH_TTS_NORM,
        CH_TAU_FRAC,
        CH_TAU_NORM,
        CH_Z_NORM,
        PHYS_CHANNELS,
        resolve_ablation_channels,
    )

    assert resolve_ablation_channels("tts") == (CH_TTS_NORM, CH_TTS_FRAC)
    assert resolve_ablation_channels("tau") == (CH_TAU_NORM, CH_TAU_FRAC) == (CH_TTS_NORM, CH_TTS_FRAC)
    assert resolve_ablation_channels("z_tts_norm") == (CH_Z_NORM, CH_TTS_NORM)
    assert resolve_ablation_channels("z_tau_norm") == (CH_Z_NORM, CH_TAU_NORM) == (CH_Z_NORM, CH_TTS_NORM)
    assert resolve_ablation_channels("grad") == (CH_DZ_LOG_VS, CH_DX_LOG_VS)
    assert resolve_ablation_channels("col_stats") == (CH_COL_LOG_F0, CH_COL_LOG_IMP)
    minimal = resolve_ablation_channels("minimal")
    assert minimal == (CH_TAU_NORM, CH_TAU_FRAC, CH_DZ_LOG_VS, CH_DX_LOG_VS, CH_COL_LOG_F0, CH_COL_LOG_IMP)
    for untouched in (CH_LOG_VS, CH_LOG_ZETA, CH_ROW_MASK, CH_Z_NORM, CH_RAY_LOG_F1, CH_RAY_LOG_F2):
        assert untouched not in minimal

    torch.manual_seed(0)
    net = SeisOperatorV3(
        arch_version="v4",
        readout="warped",
        base_channels=8,
        head_hidden=16,
        xf_hidden=16,
        f_coarse=32,
        n_scatter_steps=1,
        ablate_channels=minimal,
    ).eval()

    seen_feats: list[torch.Tensor] = []

    def _capture(_mod, args):
        seen_feats.append(args[0].detach().clone())

    h = net.encoder.register_forward_pre_hook(_capture)
    try:
        lv = torch.full((2, 32, 64), float(np.log(1000.0 / 400.0)))
        lv[:, :20, :] = float(np.log(220.0 / 400.0))
        lz = torch.zeros_like(lv)
        rm = torch.ones_like(lv)
        lf1 = torch.zeros(2)
        lf2 = torch.full((2,), float(np.log(10.0)))
        q = torch.linspace(10.0, 50.0, 5).unsqueeze(0).expand(2, -1)
        pr = torch.zeros(2, 5, 32)
        freq = torch.tensor(np.geomspace(0.1, 10.0, 32), dtype=torch.float32)

        # 1. 1D limit still exact under ablation
        with torch.no_grad():
            out_1d = net.forward_fields(lv, lz, rm, lf1, lf2, q, pr, freq)
        assert float(out_1d["g_pred"].abs().max()) == 0.0
        assert len(seen_feats) > 0
        for ch in minimal:
            assert float(seen_feats[0][:, ch].abs().max()) == 0.0
        for ch in (CH_LOG_VS, CH_ROW_MASK, CH_Z_NORM, CH_RAY_LOG_F2):
            assert float(seen_feats[0][:, ch].abs().max()) > 0.0
    finally:
        h.remove()

    # 2. Z2 mirror symmetry on 2D field under ablation
    rng = np.random.default_rng(11)
    het = rng.normal(0.0, 0.18, size=(20, 64)).astype(np.float32)
    lv_2d = np.full((32, 64), np.log(1000.0 / 400.0), dtype=np.float32)
    lv_2d[:20, :] = np.log(220.0 / 400.0) + het
    lv_t = torch.from_numpy(lv_2d)[None]
    lv_m = torch.from_numpy(lv_2d[:, ::-1].copy())[None]
    lz_t = torch.zeros_like(lv_t)
    rm_t = torch.ones_like(lv_t)
    q_fwd = torch.tensor([[12.0, 25.0, 48.0]])
    q_mir = torch.tensor([[63.0 - 12.0, 63.0 - 25.0, 63.0 - 48.0]])
    with torch.no_grad():
        g_fwd = net.forward_fields(lv_t, lz_t, rm_t, lf1[:1], lf2[:1], q_fwd, pr[:1, :3], freq)["g_pred"]
        g_mir = net.forward_fields(lv_m, lz_t, rm_t, lf1[:1], lf2[:1], q_mir, pr[:1, :3], freq)["g_pred"]
    assert float((g_fwd - g_mir).abs().max()) < 1e-5

    # 3. Post-hoc per-channel importance on synthetic 2-sample batch
    net_full = SeisOperatorV3(
        arch_version="v4",
        readout="warped",
        base_channels=8,
        head_hidden=16,
        xf_hidden=16,
        f_coarse=32,
        n_scatter_steps=1,
    ).eval()
    batch = {
        "log_vs": torch.cat([lv_t, lv_m], dim=0),
        "log_zeta": torch.zeros(2, 32, 64),
        "row_mask": torch.ones(2, 32, 64),
        "log_f1": lf1,
        "log_f2": lf2,
        "query": torch.cat([q_fwd, q_mir], dim=0),
        "target": torch.randn(2, 3, 32),
        "prior": torch.zeros(2, 3, 32),
        "valid": torch.ones(2, 3, dtype=torch.bool),
        "prior_c": None,
    }
    imp = compute_channel_importance(net_full, [batch], freq, perm_seeds=(0,), mask_fres=False)
    assert len(imp["channels"]) == PHYS_CHANNELS
    for row in imp["channels"]:
        assert np.isfinite(row["zero_delta_mae"])
        assert np.isfinite(row["perm_delta_mae"])
        assert np.isfinite(row["input_x_grad"]) and row["input_x_grad"] >= 0.0
        assert np.isfinite(row["grad_rms"]) and row["grad_rms"] >= 0.0


if __name__ == "__main__":
    main()
