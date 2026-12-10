#!/usr/bin/env python3
"""Same-seed, same-width (W = 500 m) sub-meter r_V vertical discretization evaluation
for SDEE Part 1 (undiscretized dz = 0.05 m vs. 1.0 m naive, log-mean, and Backus
effective-modulus <Vs^-2>^(-1/2) CNO reference-space homogenization).

Exports publication-grade 600 DPI PNG + vector PDF (fonttype=42) and CSV + LaTeX tables:
  * sdee_paper/part_1/tables/sub1m_rv_backus_metrics.{csv,tex}
  * sdee_paper/part_1/figures/fig_p1_12_sub1m_rv_backus.{png,pdf}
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
import torch

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
REPO = VARDOMAIN_DIR.parents[1]
CASE7A_DIR = REPO / "experiments" / "case7a"
for _p in (str(VARDOMAIN_DIR), str(CASE7A_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from case7_crops import qvs_xi  # noqa: E402
from section_1d import RHO, rayleigh_coefficients  # noqa: E402
from v3.eval_v3 import load_v3_checkpoint  # noqa: E402
from v3.physics_invariants import VS_REF_MPS, ZETA_REF  # noqa: E402

BOX_PART1_ROOT = Path("/mnt/box/GIG Lab - UC Berkeley/Projects/Neural Operator/sdee_paper/part_1")
SCRATCH_PART1_OUT = VARDOMAIN_DIR / "analysis" / "part1_scratch"
MM_TO_IN = 1.0 / 25.4
W_DOUBLE = 190.0 * MM_TO_IN

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.2,
    "axes.labelsize": 7.6,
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


def _save_csv_tex(rows: list[dict], stem: Path) -> None:
    if not rows:
        return
    stem.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with open(stem.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    lines = ["\\begin{tabular}{" + "r" * len(cols) + "}", "\\hline"]
    lines.append(" & ".join(c.replace("_", "\\_") for c in cols) + " \\\\")
    lines.append("\\hline")
    for r in rows:
        lines.append(" & ".join(str(r[c]) for c in cols) + " \\\\")
    lines.extend(["\\hline", "\\end{tabular}"])
    stem.with_suffix(".tex").write_text("\n".join(lines) + "\n")


def generate_fine_2d_vs(
    *,
    vs1: float,
    vs2: float,
    h_soil_m: int,
    bedrock_m: int,
    width_m: int,
    cov: float,
    r_h: float,
    r_v: float,
    seed: int,
    dz_fine: float = 0.05,
    dx_m: float = 1.0,
) -> np.ndarray:
    sub = int(round(1.0 / dz_fine))
    nz_soil = h_soil_m * sub
    nz_bed = bedrock_m * sub
    nz = nz_soil + nz_bed
    nx = int(round(width_m / dx_m))
    rng = np.random.default_rng(int(seed))
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx_m)
    kz = 2.0 * np.pi * np.fft.fftfreq(nz, d=dz_fine)
    kx_g, kz_g = np.meshgrid(kx, kz)
    psd = (2.0 * np.pi * r_h * r_v) / (1.0 + (r_h * kx_g) ** 2 + (r_v * kz_g) ** 2) ** 1.5
    noise = rng.standard_normal((nz, nx)) + 1j * rng.standard_normal((nz, nx))
    g = np.fft.ifft2(np.sqrt(psd / (dx_m * dz_fine)) * noise).real
    g = (g - g.mean()) / max(g.std(), 1e-12)
    s = np.sqrt(np.log1p(cov ** 2))
    factor = np.exp(-0.5 * s ** 2 + s * np.clip(g, -2.0, 2.0))
    vs = np.empty((nz, nx), dtype=np.float64)
    vs[:nz_soil, :] = vs1 * factor[:nz_soil, :]
    vs[nz_soil:, :] = vs2
    return vs


def outcrop_tf_rayleigh_batch(freq: np.ndarray, vs_cols: np.ndarray, a0: float, a1: float, *, dz: float, rho: float = RHO) -> np.ndarray:
    f = np.asarray(freq, dtype=np.float64)[None, :]
    omega = 2.0 * np.pi * np.maximum(f, 1e-12)
    rho_c = rho * (1.0 - 1j * a0 / omega)
    nz, k_st = vs_cols.shape
    u = np.ones((k_st, f.shape[1]), dtype=np.complex128)
    tau = np.zeros((k_st, f.shape[1]), dtype=np.complex128)
    fac_a1 = 1.0 + 1j * omega * a1
    for i in range(nz):
        v_i = vs_cols[i, :, None]
        g_c = rho * (v_i * v_i) * fac_a1
        z_imp = np.sqrt(g_c * rho_c)
        k_wav = omega * np.sqrt(rho_c / g_c)
        c = np.cos(k_wav * dz)
        s = np.sin(k_wav * dz)
        oz = omega * z_imp
        u, tau = u * c + tau * (s / oz), -u * oz * s + tau * c
    v_hs = vs_cols[-1, :, None]
    g_hs = rho * (v_hs * v_hs) * fac_a1
    z_hs = np.sqrt(g_hs * rho_c)
    tf_c = 1.0 / (u - 1j * tau / (omega * z_hs))
    return np.log(np.maximum(np.abs(tf_c), 1e-8)).astype(np.float32)


def pack_for_model(vs: np.ndarray, zeta_val: float, f1: float, f2: float, rec_x: np.ndarray, prior_log_tf: np.ndarray, device: torch.device, pad_m: int = 384) -> dict[str, torch.Tensor]:
    lv = np.log(np.maximum(vs, 1.0) / VS_REF_MPS).astype(np.float32)
    lz = np.full_like(lv, np.log(max(zeta_val, 1e-6) / ZETA_REF), dtype=np.float32)
    lv_p = np.pad(lv, ((0, 0), (pad_m, pad_m)), mode="edge")
    lz_p = np.pad(lz, ((0, 0), (pad_m, pad_m)), mode="edge")
    rm_p = np.ones_like(lv_p, dtype=np.float32)
    return {
        "log_vs": torch.as_tensor(lv_p[None], device=device),
        "log_zeta": torch.as_tensor(lz_p[None], device=device),
        "row_mask": torch.as_tensor(rm_p[None], device=device),
        "log_f1": torch.tensor([float(np.log(max(f1, 1e-3)))], dtype=torch.float32, device=device),
        "log_f2": torch.tensor([float(np.log(max(f2, 1e-3)))], dtype=torch.float32, device=device),
        "query": torch.as_tensor((rec_x + pad_m)[None], dtype=torch.float32, device=device),
        "prior": torch.as_tensor(prior_log_tf[None], dtype=torch.float32, device=device),
    }


def plot_sub1m_sdee(rows_out: list[dict], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(W_DOUBLE, 76 * MM_TO_IN))
    fig.subplots_adjust(wspace=0.44)
    rvs = [float(r["rV_m"]) for r in rows_out]

    ax0 = axes[0]
    ax0.semilogx(rvs, [float(r["1d_pt1m_err_hi"]) for r in rows_out], "o-", color="#D55E00", lw=1.2, markersize=3.8, label="Naive 1 m point sample")
    ax0.semilogx(rvs, [float(r["1d_log1m_err_hi"]) for r in rows_out], "s--", color="#E69F00", lw=1.05, markersize=3.5, label="1 m log-mean $\\exp\\langle\\ln V_s\\rangle$")
    ax0.semilogx(rvs, [float(r["1d_backus1m_err_hi"]) for r in rows_out], "^-", color="#009E73", lw=1.25, markersize=3.8, label="1 m Backus $\\langle V_s^{-2}\\rangle^{-1/2}$")
    ax0.axvline(1.0, color="#7F7F7F", ls=":", lw=0.8, label="$\\Delta z = 1.0$ m")
    ax0.set_ylim(0.0, 0.265)
    ax0.set_ylabel("1D $\\mathcal{E}_{L_1}$ vs. 0.05 m truth (2.5\u201310 Hz)")
    ax0.set_title("1D physics vs. 0.05 m truth")
    ax0.legend(frameon=False, loc="upper right")
    ax0.text(-0.20, 1.05, "(a)", transform=ax0.transAxes, fontsize=9.0, fontweight="bold", va="bottom")

    ax1 = axes[1]
    ax1.semilogx(rvs, [float(r["iid500_raw005_vs_bk1m_delta_hi"]) for r in rows_out], "x:", color="#882255", lw=1.1, markersize=4.0, label="IID-500m raw 0.05 m")
    ax1.semilogx(rvs, [float(r["iidls_pt1m_vs_bk1m_delta_hi"]) for r in rows_out], "o-", color="#0072B2", lw=1.15, markersize=3.6, label="IID-LS naive 1 m")
    ax1.semilogx(rvs, [float(r["iid500_pt1m_vs_bk1m_delta_hi"]) for r in rows_out], "s--", color="#332288", lw=1.1, markersize=3.6, label="IID-500m naive 1 m")
    ax1.semilogx(rvs, [float(r["iidls_lg1m_vs_bk1m_delta_hi"]) for r in rows_out], "v-.", color="#009E73", lw=1.15, markersize=3.5, label="IID-LS log-mean 1 m")
    ax1.axvline(1.0, color="#7F7F7F", ls=":", lw=0.8)
    ax1.set_ylim(0.0, 0.36)
    ax1.set_ylabel("$|\\widehat{\\Delta}_{\\mathrm{TF}} - \\widehat{\\Delta}_{\\mathrm{TF}}^{\\mathrm{Backus\\,1m}}|$ (2.5\u201310 Hz)")
    ax1.set_title("2D residual $\\widehat{\\Delta}_{\\mathrm{TF}}$ drift")
    ax1.legend(frameon=False, loc="upper left")
    ax1.text(-0.20, 1.05, "(b)", transform=ax1.transAxes, fontsize=9.0, fontweight="bold", va="bottom")

    ax2 = axes[2]
    ax2.semilogx(rvs, [float(r["iidls_pt1m_vs_bk1m_tot_hi"]) for r in rows_out], "o-", color="#0072B2", lw=1.25, markersize=3.8, label="IID-LS total (naive 1 m)")
    ax2.semilogx(rvs, [float(r["iid500_pt1m_vs_bk1m_tot_hi"]) for r in rows_out], "s--", color="#332288", lw=1.15, markersize=3.6, label="IID-500m total (naive 1 m)")
    ax2.semilogx(rvs, [float(r["1d_pt1m_err_hi"]) for r in rows_out], "k:", lw=1.0, label="1D aliasing alone")
    ax2.axvline(1.0, color="#7F7F7F", ls=":", lw=0.8)
    ax2.set_ylabel("Total $\\ln|\\widehat{\\mathrm{TF}}_{2\\mathrm{D}}|$ drift (2.5\u201310 Hz)")
    ax2.set_title("Total 2D $\\ln|\\widehat{\\mathrm{TF}}|$ aliasing")
    ax2.legend(frameon=False, loc="lower left")
    ax2.text(-0.20, 1.05, "(c)", transform=ax2.transAxes, fontsize=9.0, fontweight="bold", va="bottom")

    for ax in axes:
        ax.set_xlabel("Vertical correlation length $r_V$ (m)")
        ax.set_xticks([0.15, 0.25, 0.5, 1.0, 2.5])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.minorticks_off()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    _save_fig(fig, out_dir / "figures", "fig_p1_12_sub1m_rv_backus")


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=SCRATCH_PART1_OUT)
    ap.add_argument("--allow-direct-box-write", action="store_true", help="Allow direct write into canonical sdee_paper/part_1 (reserved for build_part1_sdee_assets.py)")
    ap.add_argument("--from-csv", type=Path, default=None, help="Optional precomputed metrics CSV to re-export tables/figures")
    args = ap.parse_args()

    if args.out_dir.resolve() == BOX_PART1_ROOT.resolve() and not args.allow_direct_box_write:
        raise SystemExit(
            f"Refusing direct overwrite of canonical {BOX_PART1_ROOT}; "
            "run v3/build_part1_sdee_assets.py or pass --out-dir <scratch>."
        )

    if args.from_csv is not None and args.from_csv.is_file():
        rows_out = list(csv.DictReader(args.from_csv.open()))
        _save_csv_tex(rows_out, args.out_dir / "tables" / "sub1m_rv_backus_metrics")
        plot_sub1m_sdee(rows_out, args.out_dir)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    freq = np.asarray(np.load(REPO / "data/vardomain/cache_t2/freq.npy"), dtype=np.float64)
    f_t = torch.as_tensor(freq, dtype=torch.float32, device=device)
    mid_m = (freq >= 0.4) & (freq <= 2.5)
    hi_m = (freq >= 2.5) & (freq <= 10.0)

    h5_files = sorted((REPO / "data/gifno_h5").glob("run_*.h5"))[-240::20][:12]
    sites = []
    for hf in h5_files:
        with h5py.File(hf, "r") as h:
            pa = h["params"].attrs
            zeta_soil = float(qvs_xi(np.array([float(pa["Vs1"]), float(pa["Vs2"])]), np.array([False, True]))[0])
            f1 = float(pa["damping_freq_first"])
            sites.append({
                "vs1": float(pa["Vs1"]),
                "vs2": float(pa["Vs2"]),
                "H": int(round(float(pa["H_discretized"] if "H_discretized" in pa else pa["H"]))),
                "bed": int(pa.get("bedrock_layer_count", 10)),
                "zeta": zeta_soil,
                "f1": f1,
                "f2": 10.0,
                "seed": int(pa["rf_seed"]),
            })

    models = {
        "IID-LocalScale": load_v3_checkpoint(REPO / "checkpoints/vardomain/v3_operator/h4_iid_local_scale_r6k/best_model.pt", device)[0].eval(),
        "IID-500m": load_v3_checkpoint(REPO / "checkpoints/vardomain/v3_operator/h1_iid_500m/best_model.pt", device)[0].eval(),
    }

    dz_fine = 0.05
    sub = int(round(1.0 / dz_fine))
    width_m = 500
    rec_x = np.arange(100.0, 400.1, 15.0)
    rec_idx = rec_x.astype(np.int64)
    rows_out = []
    for rv in (0.15, 0.25, 0.40, 0.60, 1.00, 2.50):
        err_1d_pt_mid, err_1d_pt_hi, err_1d_lg_hi, err_1d_bk_mid, err_1d_bk_hi = [], [], [], [], []
        rel_1d_pt_hi, rel_1d_bk_hi = [], []
        op_stats = {m: {"raw005_vs_bk1m_delta_hi": [], "pt1m_vs_bk1m_delta_hi": [], "lg1m_vs_bk1m_delta_hi": [], "pt1m_vs_bk1m_tot_hi": []} for m in models}
        for st in sites:
            vs_fine = generate_fine_2d_vs(vs1=st["vs1"], vs2=st["vs2"], h_soil_m=st["H"], bedrock_m=st["bed"], width_m=width_m, cov=0.25, r_h=30.0, r_v=rv, seed=st["seed"], dz_fine=dz_fine)
            nz_1m = st["H"] + st["bed"]
            vs_1m_point = vs_fine[sub // 2 :: sub, :]
            vs_blocks = vs_fine.reshape(nz_1m, sub, width_m)
            vs_1m_logmean = np.exp(np.mean(np.log(vs_blocks), axis=1))
            vs_1m_backus = np.power(np.mean(np.power(vs_blocks, -2.0), axis=1), -0.5)
            a0, a1 = rayleigh_coefficients(st["zeta"], st["f1"], st["f2"])
            tf1d_fine = outcrop_tf_rayleigh_batch(freq, vs_fine[:, rec_idx], a0, a1, dz=dz_fine)
            tf1d_pt = outcrop_tf_rayleigh_batch(freq, vs_1m_point[:, rec_idx], a0, a1, dz=1.0)
            tf1d_lg = outcrop_tf_rayleigh_batch(freq, vs_1m_logmean[:, rec_idx], a0, a1, dz=1.0)
            tf1d_bk = outcrop_tf_rayleigh_batch(freq, vs_1m_backus[:, rec_idx], a0, a1, dz=1.0)
            vs_nom = np.vstack([np.full((st["H"], 1), st["vs1"]), np.full((st["bed"], 1), st["vs2"])])
            tf1d_nom = outcrop_tf_rayleigh_batch(freq, vs_nom, a0, a1, dz=1.0)
            sig_1d_hi = float(np.mean(np.abs(tf1d_fine[:, hi_m] - tf1d_nom[:, hi_m])))
            err_1d_pt_mid.append(float(np.mean(np.abs(tf1d_pt[:, mid_m] - tf1d_fine[:, mid_m]))))
            err_1d_pt_hi.append(float(np.mean(np.abs(tf1d_pt[:, hi_m] - tf1d_fine[:, hi_m]))))
            err_1d_lg_hi.append(float(np.mean(np.abs(tf1d_lg[:, hi_m] - tf1d_fine[:, hi_m]))))
            err_1d_bk_mid.append(float(np.mean(np.abs(tf1d_bk[:, mid_m] - tf1d_fine[:, mid_m]))))
            err_1d_bk_hi.append(float(np.mean(np.abs(tf1d_bk[:, hi_m] - tf1d_fine[:, hi_m]))))
            rel_1d_pt_hi.append(err_1d_pt_hi[-1] / max(sig_1d_hi, 1e-6))
            rel_1d_bk_hi.append(err_1d_bk_hi[-1] / max(sig_1d_hi, 1e-6))
            pk_fine = pack_for_model(vs_fine, st["zeta"], st["f1"], st["f2"], rec_x, tf1d_fine, device)
            pk_pt = pack_for_model(vs_1m_point, st["zeta"], st["f1"], st["f2"], rec_x, tf1d_pt, device)
            pk_lg = pack_for_model(vs_1m_logmean, st["zeta"], st["f1"], st["f2"], rec_x, tf1d_lg, device)
            pk_bk = pack_for_model(vs_1m_backus, st["zeta"], st["f1"], st["f2"], rec_x, tf1d_fine, device)
            for mname, model in models.items():
                o_fine = model.forward_fields(pk_fine["log_vs"], pk_fine["log_zeta"], pk_fine["row_mask"], pk_fine["log_f1"], pk_fine["log_f2"], pk_fine["query"], pk_fine["prior"], f_t, dz_m=dz_fine)
                o_pt = model.forward_fields(pk_pt["log_vs"], pk_pt["log_zeta"], pk_pt["row_mask"], pk_pt["log_f1"], pk_pt["log_f2"], pk_pt["query"], pk_pt["prior"], f_t, dz_m=1.0)
                o_lg = model.forward_fields(pk_lg["log_vs"], pk_lg["log_zeta"], pk_lg["row_mask"], pk_lg["log_f1"], pk_lg["log_f2"], pk_lg["query"], pk_lg["prior"], f_t, dz_m=1.0)
                o_bk = model.forward_fields(pk_bk["log_vs"], pk_bk["log_zeta"], pk_bk["row_mask"], pk_bk["log_f1"], pk_bk["log_f2"], pk_bk["query"], pk_bk["prior"], f_t, dz_m=1.0)
                g_fine, g_pt, g_lg, g_bk = (o["g_pred"][0].float().cpu().numpy() for o in (o_fine, o_pt, o_lg, o_bk))
                tot_pt, tot_bk = o_pt["log_tf_pred"][0].float().cpu().numpy(), o_bk["log_tf_pred"][0].float().cpu().numpy()
                op_stats[mname]["raw005_vs_bk1m_delta_hi"].append(float(np.mean(np.abs(g_fine[:, hi_m] - g_bk[:, hi_m]))))
                op_stats[mname]["pt1m_vs_bk1m_delta_hi"].append(float(np.mean(np.abs(g_pt[:, hi_m] - g_bk[:, hi_m]))))
                op_stats[mname]["lg1m_vs_bk1m_delta_hi"].append(float(np.mean(np.abs(g_lg[:, hi_m] - g_bk[:, hi_m]))))
                op_stats[mname]["pt1m_vs_bk1m_tot_hi"].append(float(np.mean(np.abs(tot_pt[:, hi_m] - tot_bk[:, hi_m]))))
        row = {
            "rV_m": rv, "aHV": round(30.0 / rv, 1),
            "1d_pt1m_err_mid": round(float(np.mean(err_1d_pt_mid)), 4),
            "1d_pt1m_err_hi": round(float(np.mean(err_1d_pt_hi)), 4),
            "1d_log1m_err_hi": round(float(np.mean(err_1d_lg_hi)), 4),
            "1d_backus1m_err_mid": round(float(np.mean(err_1d_bk_mid)), 5),
            "1d_backus1m_err_hi": round(float(np.mean(err_1d_bk_hi)), 5),
            "1d_pt1m_rel_noise_hi_pct": round(100.0 * float(np.mean(rel_1d_pt_hi)), 1),
            "1d_backus1m_rel_noise_hi_pct": round(100.0 * float(np.mean(rel_1d_bk_hi)), 2),
        }
        for mname in models:
            pf = "iidls" if "LocalScale" in mname else "iid500"
            for k in ("pt1m_vs_bk1m_delta_hi", "lg1m_vs_bk1m_delta_hi", "raw005_vs_bk1m_delta_hi", "pt1m_vs_bk1m_tot_hi"):
                row[f"{pf}_{k}"] = round(float(np.mean(op_stats[mname][k])), 4)
        rows_out.append(row)

    _save_csv_tex(rows_out, args.out_dir / "tables" / "sub1m_rv_backus_metrics")
    plot_sub1m_sdee(rows_out, args.out_dir)


if __name__ == "__main__":
    main()
