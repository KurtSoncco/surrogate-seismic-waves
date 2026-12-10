#!/usr/bin/env python3
"""Evaluate and plot Stage S3 (v4-FM) Conditional Residual Flow Matching Refiner.

Scores both:
  1. Ensemble mean ``g_mean = g_base + mean_m(r_m)`` (deterministic accuracy),
  2. Single sharp realizations ``g_sample = g_base + r_0`` (high-frequency fine_E_ratio,
     checkerboard spectral fidelity, and ensemble spread-skill / CRPS),
on external real basins (``nice``, ``nice_pey``, ``nice_pey_100s``, ``ti``) and
``manifold:val`` / ``iid:test`` splits, plus generates diagnostic 4-panel heatmaps.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_v3_s3")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import TwoSlopeNorm

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
CASE7A_DIR = VARDOMAIN_DIR.parents[1] / "experiments" / "case7a"
for _p in (str(VARDOMAIN_DIR), str(CASE7A_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from case7_crops import qvs_xi  # noqa: E402
from v3.eval_v3 import BANDS, _hifreq_diagnostics, _pearson, load_v3_checkpoint  # noqa: E402
from v3.flow_refiner import (  # noqa: E402
    ResidualFlowRefiner2D,
    evaluate_base_on_5m_grid,
    sample_refiner_at_queries,
)
from v3.physics_invariants import VS_REF_MPS, ZETA_REF  # noqa: E402
from v3.plot_v3_diagnostics import _edges  # noqa: E402


def load_s3_refiner(refiner_ckpt: Path, device: torch.device) -> tuple[ResidualFlowRefiner2D, dict]:
    blob = torch.load(refiner_ckpt, map_location="cpu", weights_only=False)
    cfg = blob["config"]
    refiner = ResidualFlowRefiner2D(
        int(cfg["latent_dim"]),
        base_ch=int(cfg.get("base_ch", 48)),
        f_fm=int(cfg.get("f_fm", 256)),
        sigma_0=float(cfg.get("sigma_0", 0.35)),
        parity_equivariant=True,
    )
    refiner.load_state_dict(blob["state_dict"])
    refiner.to(device).eval()
    return refiner, cfg


def _crps_empirical(samples: np.ndarray, truth: np.ndarray) -> float:
    """Empirical CRPS: E|X - y| - 0.5 E|X - X'| over realizations ``samples (M, ...)``."""
    m = samples.shape[0]
    term1 = float(np.mean(np.abs(samples - truth[None, ...])))
    if m <= 1:
        return term1
    # Pairwise mean abs diff along M (subsample if large)
    diffs = np.abs(samples[:, None, ...] - samples[None, :, ...])
    term2 = 0.5 * float(np.mean(diffs))
    return term1 - term2


@torch.no_grad()
def eval_external_s3(
    base_model,
    refiner: ResidualFlowRefiner2D,
    name: str,
    grid_path: Path,
    score_npz_path: Path,
    score_json_path: Path,
    rock_vs_cut: float,
    device: torch.device,
    *,
    n_samples: int = 16,
    n_steps: int = 8,
    fig_dir: Path | None = None,
) -> dict:
    grid_blob = np.load(grid_path)
    vs = np.asarray(grid_blob["vs"], dtype=np.float64)
    rock = vs >= float(rock_vs_cut)
    xi_soil, xi_rock = qvs_xi(vs, rock)
    zeta = np.where(rock, xi_rock, xi_soil).astype(np.float64)

    meta = json.loads(score_json_path.read_text())
    f1, f2 = float(meta["f1_hz"]), float(meta["f2_hz"])
    sc = np.load(score_npz_path)
    freq = np.asarray(sc["freq"], dtype=np.float64)
    x_m = np.asarray(sc["x_m"], dtype=np.float64)
    tf_true = np.asarray(sc["tf_opensees"], dtype=np.float64)
    g_true = np.asarray(sc["g_true"], dtype=np.float64)
    log_true = np.log(np.maximum(tf_true, 1e-6))
    log_col = log_true - g_true

    pad_m = 512
    nz, nx = vs.shape
    lv_np = np.pad(np.log(np.maximum(vs, 1.0) / VS_REF_MPS).astype(np.float32), ((0, 0), (pad_m, pad_m)), mode="edge")
    lz_np = np.pad(np.log(np.maximum(zeta, 1e-6) / ZETA_REF).astype(np.float32), ((0, 0), (pad_m, pad_m)), mode="edge")
    h_pad = ((nz + 15) // 16) * 16
    w_pad = ((lv_np.shape[1] + 15) // 16) * 16
    pl = (w_pad - lv_np.shape[1]) // 2
    pr = w_pad - lv_np.shape[1] - pl
    lv_t = torch.nn.functional.pad(torch.from_numpy(lv_np).unsqueeze(0).unsqueeze(0), (pl, pr, 0, h_pad - nz), mode="replicate")[0].to(device)
    lz_t = torch.nn.functional.pad(torch.from_numpy(lz_np).unsqueeze(0).unsqueeze(0), (pl, pr, 0, h_pad - nz), mode="replicate")[0].to(device)
    rm_t = torch.zeros(1, h_pad, w_pad, device=device, dtype=torch.float32)
    rm_t[:, :nz, :] = 1.0
    lf1_t = torch.tensor([float(np.log(max(f1, 1e-6)))], device=device, dtype=torch.float32)
    lf2_t = torch.tensor([float(np.log(max(f2, 1e-6)))], device=device, dtype=torch.float32)
    query = torch.tensor(x_m + float(pad_m + pl), dtype=torch.float32, device=device).unsqueeze(0)
    prior_t = torch.from_numpy(log_col.astype(np.float32)).unsqueeze(0).to(device)
    freq_t = torch.from_numpy(freq.astype(np.float32)).to(device)

    base_out, g_base_5m, scale_x = evaluate_base_on_5m_grid(
        base_model, lv_t, lz_t, rm_t, lf1_t, lf2_t, query, prior_t, freq_t,
        stride_x_m=refiner.stride_x_m, f_fm=refiner.f_fm,
    )
    samp = sample_refiner_at_queries(
        refiner, base_out, g_base_5m, float(scale_x.item()), query, freq_t,
        n_samples=n_samples, n_steps=n_steps, seed=0,
    )
    g_base = base_out["g_pred"][0].cpu().numpy()
    g_mean = samp["g_mean"][0].cpu().numpy()
    g_std = samp["g_std"][0].cpu().numpy()
    g_samples = samp["g_samples"][:, 0].cpu().numpy()  # (M, K, F)

    bands_out = {}
    for bname, lo, hi in BANDS:
        m = (freq >= lo) & (freq <= hi)
        bands_out[bname] = {
            "col_log_l1": float(np.mean(np.abs(g_true[:, m]))),
            "base_log_l1": float(np.mean(np.abs(g_base[:, m] - g_true[:, m]))),
            "fm_mean_log_l1": float(np.mean(np.abs(g_mean[:, m] - g_true[:, m]))),
            "fm_sample0_log_l1": float(np.mean(np.abs(g_samples[0][:, m] - g_true[:, m]))),
            "fm_mean_pearson": _pearson(log_col[:, m] + g_mean[:, m], log_true[:, m]),
            "fm_crps": _crps_empirical(g_samples[:, :, m], g_true[:, m]),
        }

    # Average fine energy ratio across all M realizations
    samp_diags = [_hifreq_diagnostics(g_samples[m_i], g_true, freq) for m_i in range(n_samples)]
    hi_mean_diag = _hifreq_diagnostics(g_mean, g_true, freq)
    hi_sample_summary = {
        k: float(np.mean([d[k] for d in samp_diags])) for k in samp_diags[0]
    }
    hi_m = (freq >= 2.5) & (freq <= 10.0)
    spread_hi = float(np.sqrt(np.mean(g_std[:, hi_m] ** 2)))
    rmse_hi = float(np.sqrt(np.mean((g_mean[:, hi_m] - g_true[:, hi_m]) ** 2)))

    res = {
        "site": name,
        "bands": bands_out,
        "hifreq_ensemble_mean": hi_mean_diag,
        "hifreq_single_sample_avg": hi_sample_summary,
        "spread_skill_ratio_high": spread_hi / max(rmse_hi, 1e-9),
    }
    if name in ("nice_pey", "nice_pey_100s"):
        flanks = (x_m < 200.0) | (x_m > 1300.0)
        if np.any(flanks):
            res["flank_fm_mean_abs_g"] = float(np.mean(np.abs(g_mean[flanks])))
            res["flank_fm_sample0_abs_g"] = float(np.mean(np.abs(g_samples[0][flanks])))

    if fig_dir is not None:
        fig_dir.mkdir(parents=True, exist_ok=True)
        norm_g = TwoSlopeNorm(vmin=-0.8, vcenter=0.0, vmax=0.8)
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.4), dpi=150)
        panels = [
            ("OpenSees Truth g(x, f)", g_true, "RdBu_r", norm_g),
            (f"Base v4 g (hi L1={bands_out['high']['base_log_l1']:.3f})", g_base, "RdBu_r", norm_g),
            (f"S3 FM Sample #0 (fine_E={hi_sample_summary['fine_E_ratio_high']:.2f})", g_samples[0], "RdBu_r", norm_g),
            (f"S3 FM Ensemble Std (M={n_samples})", g_std, "viridis", None),
        ]
        for ax, (title, arr, cmap, norm) in zip(axes, panels):
            im = ax.pcolormesh(_edges(x_m), _edges(freq, log=True), arr.T, cmap=cmap, norm=norm, shading="flat")
            ax.set_yscale("log")
            ax.set_ylim(0.15, 10.0)
            ax.axhline(2.5, color="black", ls=":", lw=0.8, alpha=0.7)
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.set_xlabel("x (m)")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        axes[0].set_ylabel("Frequency (Hz)")
        fig.suptitle(f"{name} — Stage S3 Conditional Residual Flow Matching", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(fig_dir / f"{name}_s3_fm.png", dpi=150)
        plt.close(fig)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--refiner-ckpt", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--fig-dir", type=Path, default=None)
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--n-steps", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model, _ = load_v3_checkpoint(args.base_ckpt, device)
    refiner, _ = load_s3_refiner(args.refiner_ckpt, device)

    ext_root = VARDOMAIN_DIR / "external" / "grids"
    ext_specs = (
        ("nice", ext_root / "nice_vs.npz", ext_root / "nice_run" / "nice_score.npz", ext_root / "nice_run" / "nice_score.json", 1399.0),
        ("nice_pey", ext_root / "nice_pey" / "section_1500.npz", ext_root / "nice_pey" / "run" / "score.npz", ext_root / "nice_pey" / "run" / "score.json", 999.0),
        ("nice_pey_100s", ext_root / "nice_pey" / "section_1500.npz", ext_root / "nice_pey" / "run_100s" / "score.npz", ext_root / "nice_pey" / "run_100s" / "score.json", 999.0),
        ("ti", ext_root / "ti_center_vs.npz", ext_root / "ti_run" / "score.npz", ext_root / "ti_run" / "score.json", 760.0),
    )
    report: dict = {"base_ckpt": str(args.base_ckpt), "refiner_ckpt": str(args.refiner_ckpt), "external": {}}
    fig_dir = args.fig_dir or (args.refiner_ckpt.parent / "figures")
    for name, gp, sp, jp, cut in ext_specs:
        if gp.is_file() and sp.is_file() and jp.is_file():
            report["external"][name] = eval_external_s3(
                base_model, refiner, name, gp, sp, jp, cut, device,
                n_samples=args.n_samples, n_steps=args.n_steps, fig_dir=fig_dir,
            )
    out_path = args.out_json or (args.refiner_ckpt.parent / "eval_s3.json")
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
