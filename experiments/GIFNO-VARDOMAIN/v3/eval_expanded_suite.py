#!/usr/bin/env python3
"""Expanded physics & geotechnical evaluation suite for SeisOperatorV3/V4 and Stage S3 (v4-FM).

Covers:
  1. Cache splits: iid:test (720), ood_dipping:test (90), ood_three_layer:test (90),
     manifold:val (35), canon:val (6) — masked f <= f_res and unmasked.
  2. Residual log-std, mean log-bias, within-site realization log-std sigma_ln_site(f)
     (across 30 realizations/site), and within-run spatial log-std sigma_ln_spatial(f).
  3. Exact Konno-Ohmachi (1998) smoothed envelope log-L1 & skill at b=20 (KO20) and b=40 (KO40).
  4. Cross-station spatial correlation rho(dx, f) in mid (0.4-2.5 Hz) and high (2.5-10 Hz) bands.
  5. 5%-damped Pseudo-Spectral Acceleration Sa(T) amplification propagation (RVT/Parseval
     with Brune Mw=6.5 rock FAS, T in [0.1, 3.0] s): log-L1, skill, and within-site sigma_ln(Sa).
  6. External zero-shot basins (ti, nice_pey, nice_pey_100s, nice) + physics probes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
CASE7A_DIR = VARDOMAIN_DIR.parents[1] / "experiments" / "case7a"
for _p in (str(VARDOMAIN_DIR), str(CASE7A_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from case7_crops import qvs_xi  # noqa: E402
from data import Cache, eval_records  # noqa: E402
from v3.eval_flow_s3 import load_s3_refiner  # noqa: E402
from v3.eval_v3 import BANDS, _hifreq_diagnostics, _pearson, load_v3_checkpoint  # noqa: E402
from v3.flow_refiner import evaluate_base_on_5m_grid, sample_refiner_at_queries  # noqa: E402
from v3.physics_invariants import VS_REF_MPS, ZETA_REF, resolved_frequency_mask  # noqa: E402
from v3.train_v3 import FastV3Dataset, collate_v3, run_consistency_probes  # noqa: E402

SA_PERIODS = (0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0)
CENTER_STATION = 10


def konno_ohmachi_matrix(freq: np.ndarray, b: float = 20.0) -> np.ndarray:
    """Exact Konno-Ohmachi (1998) smoothing matrix W (F, F) with rows summing to 1."""
    f = np.asarray(freq, dtype=np.float64)
    ratio = np.clip(f[None, :] / np.maximum(f[:, None], 1e-12), 1e-12, 1e12)
    x = float(b) * np.log10(ratio)
    with np.errstate(divide="ignore", invalid="ignore"):
        sinc = np.where(np.abs(x) < 1e-12, 1.0, np.sin(x) / x)
    w = sinc ** 4
    w = np.where(np.abs(x) > 4.0 * np.pi, 0.0, w)
    row_sum = np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    return (w / row_sum).astype(np.float64)


def sa_amplification_weights(freq: np.ndarray, periods: tuple[float, ...] = SA_PERIODS, zeta: float = 0.05) -> np.ndarray:
    """Normalized Parseval/RVT power weights (n_T, F) for 5%-damped SDOF oscillator with Brune Mw=6.5 rock FAS."""
    f = np.asarray(freq, dtype=np.float64)
    df = np.gradient(f)
    # Brune (1970) acceleration FAS: omega^2 / (1 + (f/fc)^2) * exp(-pi * kappa0 * f)
    fc = 0.25
    kappa0 = 0.015
    fas_rock = ((f ** 2) / (1.0 + (f / fc) ** 2)) * np.exp(-np.pi * kappa0 * f)
    p_rock = (fas_rock ** 2) * df
    weights = np.empty((len(periods), f.size), dtype=np.float64)
    for i, T in enumerate(periods):
        r = f * float(T)
        h2 = 1.0 / ((1.0 - r ** 2) ** 2 + (2.0 * zeta * r) ** 2)
        w = h2 * p_rock
        weights[i] = w / np.maximum(w.sum(), 1e-12)
    return weights


def compute_log_sa_amp(log_tf: np.ndarray, sa_w: np.ndarray) -> np.ndarray:
    """Compute log(AF_Sa(T)) from log|TF(..., F)| -> shape (..., n_T)."""
    tf2 = np.exp(2.0 * np.clip(log_tf, -10.0, 10.0))
    # (..., F) @ (F, n_T) -> (..., n_T)
    af2 = np.matmul(tf2, sa_w.T)
    return 0.5 * np.log(np.maximum(af2, 1e-12))


def compute_ko_metrics(
    log_pred: np.ndarray,
    log_true: np.ndarray,
    log_prior: np.ndarray,
    freq: np.ndarray,
    w_ko: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """Apply Konno-Ohmachi smoothing in linear |TF| space, then score log-L1 and skill per band."""
    # log_pred: (..., F) -> smooth linear |TF| along last axis
    p_ko = np.log(np.maximum(np.matmul(np.exp(np.clip(log_pred, -10.0, 10.0)), w_ko.T), 1e-12))
    t_ko = np.log(np.maximum(np.matmul(np.exp(np.clip(log_true, -10.0, 10.0)), w_ko.T), 1e-12))
    c_ko = np.log(np.maximum(np.matmul(np.exp(np.clip(log_prior, -10.0, 10.0)), w_ko.T), 1e-12))
    out = {}
    for bname, lo, hi in BANDS:
        bm = (freq >= lo) & (freq <= hi)
        if mask is not None:
            m = mask[..., bm]
            if not np.any(m):
                continue
            err_p = float(np.mean(np.abs(p_ko[..., bm] - t_ko[..., bm])[m]))
            err_c = float(np.mean(np.abs(c_ko[..., bm] - t_ko[..., bm])[m]))
        else:
            err_p = float(np.mean(np.abs(p_ko[..., bm] - t_ko[..., bm])))
            err_c = float(np.mean(np.abs(c_ko[..., bm] - t_ko[..., bm])))
        out[bname] = {
            "pred_l1": err_p,
            "col_l1": err_c,
            "skill": 1.0 - err_p / max(err_c, 1e-12),
        }
    return out


def compute_cross_station_corr(
    log_arr: np.ndarray,
    freq: np.ndarray,
    dx_step_m: float,
    max_lag_idx: int = 10,
) -> dict[str, dict[str, float]]:
    """Compute mean Pearson cross-station correlation rho(dx, f) across runs & frequencies.

    log_arr: (N, K, F) where stations are uniformly spaced by dx_step_m.
    Centered across runs N at each (station, freq) when N >= 10, otherwise across stations.
    """
    n, k, _ = log_arr.shape
    max_lag = min(max_lag_idx, k - 2)
    out: dict[str, dict[str, float]] = {"mid": {}, "high": {}}
    # Compute correlation of spatial residuals g or log|TF| along station axis per run & freq
    # Specifically: for each lag d, corr_x(z[:, :-d, f], z[:, d:, f]) where z = log_arr - mean_k(log_arr)
    for bname, (lo, hi) in (("mid", (0.4, 2.5)), ("high", (2.5, 10.0))):
        bm = (freq >= lo) & (freq <= hi)
        sub = log_arr[:, :, bm]  # (N, K, F_b)
        if n >= 10:
            # Cross-realization correlation at lag d averaged over stations & freqs (standard geostatistical rho(dx))
            sub_c = sub - sub.mean(axis=0, keepdims=True)
            std = np.sqrt(np.mean(sub_c ** 2, axis=0) + 1e-12)  # (K, F_b)
            for lag in range(1, max_lag + 1):
                cov = np.mean(sub_c[:, :-lag, :] * sub_c[:, lag:, :], axis=0)
                corr = cov / np.maximum(std[:-lag, :] * std[lag:, :], 1e-12)
                out[bname][f"{int(round(lag * dx_step_m))}m"] = float(np.mean(corr))
        else:
            # Single-section spatial autocorrelation along x
            sub_c = sub - sub.mean(axis=1, keepdims=True)
            var = np.mean(sub_c ** 2, axis=1) + 1e-12  # (N, F_b)
            for lag in range(1, max_lag + 1):
                cov = np.mean(sub_c[:, :-lag, :] * sub_c[:, lag:, :], axis=1)
                corr = cov / np.maximum(var, 1e-12)
                out[bname][f"{int(round(lag * dx_step_m))}m"] = float(np.mean(corr))
    return out


def _corr_mae(rho_pred: dict, rho_true: dict) -> dict[str, float]:
    out = {}
    for bname in ("mid", "high"):
        keys = sorted(rho_true[bname].keys())
        diffs = [abs(rho_pred[bname][k] - rho_true[bname][k]) for k in keys if k in rho_pred[bname]]
        out[bname] = float(np.mean(diffs)) if diffs else 0.0
    return out


def compute_sa_metrics(
    log_pred: np.ndarray,
    log_true: np.ndarray,
    log_prior: np.ndarray,
    sa_w: np.ndarray,
    groups: np.ndarray | None = None,
) -> dict:
    """Compute Sa(T) amplification log-L1, skill, residual log-std, and within-site sigma_ln(Sa)."""
    sa_p = compute_log_sa_amp(log_pred, sa_w)
    sa_t = compute_log_sa_amp(log_true, sa_w)
    sa_c = compute_log_sa_amp(log_prior, sa_w)

    err_p = np.abs(sa_p - sa_t)
    err_c = np.abs(sa_c - sa_t)
    per_T = {}
    for i, T in enumerate(SA_PERIODS):
        lp = float(np.mean(err_p[..., i]))
        lc = float(np.mean(err_c[..., i]))
        res_std = float(np.std((sa_p - sa_t)[..., i], ddof=1))
        entry = {
            "pred_l1": lp,
            "col_l1": lc,
            "skill": 1.0 - lp / max(lc, 1e-12),
            "res_log_std": res_std,
        }
        if groups is not None and sa_p.ndim == 2:
            uniq = np.unique(groups)
            sp_p = float(np.mean([np.std(sa_p[groups == g, i], ddof=1) for g in uniq if np.sum(groups == g) >= 2]))
            sp_t = float(np.mean([np.std(sa_t[groups == g, i], ddof=1) for g in uniq if np.sum(groups == g) >= 2]))
            entry["site_sigma_pred"] = sp_p
            entry["site_sigma_true"] = sp_t
            entry["site_sigma_ratio"] = sp_p / max(sp_t, 1e-12)
        per_T[f"T={T:.2f}s"] = entry

    mean_p = float(np.mean(err_p))
    mean_c = float(np.mean(err_c))
    summary = {
        "mean_log_l1": mean_p,
        "col_log_l1": mean_c,
        "mean_skill": 1.0 - mean_p / max(mean_c, 1e-12),
        "short_period_0p1_0p3s_l1": float(np.mean(err_p[..., :4])),
        "short_period_0p1_0p3s_skill": 1.0 - float(np.mean(err_p[..., :4])) / max(float(np.mean(err_c[..., :4])), 1e-12),
        "mid_period_0p5_1p5s_l1": float(np.mean(err_p[..., 4:8])),
        "mid_period_0p5_1p5s_skill": 1.0 - float(np.mean(err_p[..., 4:8])) / max(float(np.mean(err_c[..., 4:8])), 1e-12),
        "per_period": per_T,
    }
    if groups is not None and sa_p.ndim == 2:
        rats = [per_T[f"T={T:.2f}s"]["site_sigma_ratio"] for T in SA_PERIODS]
        summary["mean_site_sigma_ratio"] = float(np.mean(rats))
        summary["short_period_site_sigma_ratio"] = float(np.mean(rats[:4]))
    return summary


@torch.no_grad()
def predict_run_family(
    base_model,
    refiner,
    cache: Cache,
    family: str,
    split: str,
    device: torch.device,
    *,
    batch_size: int = 16,
    n_samples: int = 8,
    n_steps: int = 8,
) -> dict:
    """Predict all 21 stations for a run family (`iid`, `ood_dipping`, `ood_three_layer`)."""
    recs = [r for r in eval_records(cache, split, families=(family,), positions=1) if r["kind"] == "run" and r["width"] == 500]
    ds = FastV3Dataset(cache, recs, 0, jitter=False, return_complex=(base_model.readout_kind == "complex"))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_v3, num_workers=0)
    freq_hz = torch.as_tensor(cache.freq, dtype=torch.float32, device=device)

    root = cache.root / family
    sp_arr = np.load(root / "split.npy").astype(str)
    rows = np.flatnonzero(sp_arr == split)
    groups = np.asarray(np.load(root / "group.npy")[rows])
    rec_x = np.asarray(np.load(root / "rec_x.npy"), dtype=np.float64)
    dx_step = float(np.median(np.diff(rec_x))) if rec_x.size > 1 else 25.0

    log_base_l, log_mean_l, log_samp_l, log_true_l, log_pri_l, fres_l = [], [], [], [], [], []
    for batch in loader:
        lv = batch["log_vs"].to(device)
        lz = batch["log_zeta"].to(device)
        rm = batch["row_mask"].to(device)
        lf1 = batch["log_f1"].to(device)
        lf2 = batch["log_f2"].to(device)
        query = batch["query"].to(device)
        target = batch["target"].to(device)
        prior = batch["prior"].to(device)
        prior_c = batch["prior_c"].to(device) if batch["prior_c"] is not None else None

        if refiner is None:
            out = base_model.forward_fields(lv, lz, rm, lf1, lf2, query, prior, freq_hz, prior_complex=prior_c)
            lp = out["log_tf_pred"].float().cpu().numpy()
            log_base_l.append(lp)
            log_mean_l.append(lp)
            log_samp_l.append(lp)
            fres_l.append(resolved_frequency_mask(out["f_res_hz"], freq_hz).cpu().numpy())
        else:
            base_out, g_base_5m, scale_x = evaluate_base_on_5m_grid(
                base_model, lv, lz, rm, lf1, lf2, query, prior, freq_hz,
                stride_x_m=refiner.stride_x_m, f_fm=refiner.f_fm,
            )
            samp = sample_refiner_at_queries(
                refiner, base_out, g_base_5m, float(scale_x.item()), query, freq_hz,
                n_samples=n_samples, n_steps=n_steps, seed=0,
            )
            pr_f = prior.float()
            log_base_l.append((pr_f + base_out["g_pred"].float()).cpu().numpy())
            log_mean_l.append((pr_f + samp["g_mean"].float()).cpu().numpy())
            log_samp_l.append((pr_f + samp["g_samples"][0].float()).cpu().numpy())
            fres_l.append(resolved_frequency_mask(base_out["f_res_hz"], freq_hz).cpu().numpy())

        log_true_l.append(target.float().cpu().numpy())
        log_pri_l.append(prior.float().cpu().numpy())

    return {
        "log_base": np.concatenate(log_base_l, axis=0).astype(np.float64),
        "log_mean": np.concatenate(log_mean_l, axis=0).astype(np.float64),
        "log_sample": np.concatenate(log_samp_l, axis=0).astype(np.float64),
        "log_true": np.concatenate(log_true_l, axis=0).astype(np.float64),
        "log_prior": np.concatenate(log_pri_l, axis=0).astype(np.float64),
        "fres_mask": np.concatenate(fres_l, axis=0),
        "groups": groups,
        "dx_step": dx_step,
        "freq": np.asarray(cache.freq, dtype=np.float64),
    }


def score_run_family_expanded(blob: dict, w_ko20: np.ndarray, w_ko40: np.ndarray, sa_w: np.ndarray, mode: str = "log_mean") -> dict:
    """Compute complete expanded metrics on a run family (21 stations + center station)."""
    freq = blob["freq"]
    log_p = blob[mode]
    log_t = blob["log_true"]
    log_c = blob["log_prior"]
    fres = blob["fres_mask"]
    groups = blob["groups"]
    uniq_g = np.unique(groups)

    # 1. Masked & unmasked band L1 + skill + harm rate (all 21 stations)
    bands_masked = {}
    bands_unmasked = {}
    for bname, lo, hi in BANDS:
        bm = (freq >= lo) & (freq <= hi)
        # Masked
        m = fres[:, :, bm]
        ep = float(np.mean(np.abs(log_p[:, :, bm] - log_t[:, :, bm])[m]))
        ec = float(np.mean(np.abs(log_c[:, :, bm] - log_t[:, :, bm])[m]))
        bands_masked[bname] = {"pred_l1": ep, "col_l1": ec, "skill": 1.0 - ep / max(ec, 1e-12)}
        # Unmasked
        ep_u = float(np.mean(np.abs(log_p[:, :, bm] - log_t[:, :, bm])))
        ec_u = float(np.mean(np.abs(log_c[:, :, bm] - log_t[:, :, bm])))
        bands_unmasked[bname] = {"pred_l1": ep_u, "col_l1": ec_u, "skill": 1.0 - ep_u / max(ec_u, 1e-12)}

    rec_err = np.mean(np.abs(log_p - log_t) * fres, axis=(1, 2)) / np.maximum(np.mean(fres, axis=(1, 2)), 1e-9)
    rec_col = np.mean(np.abs(log_c - log_t) * fres, axis=(1, 2)) / np.maximum(np.mean(fres, axis=(1, 2)), 1e-9)
    harm_all21 = float(np.mean(rec_err > rec_col))

    # 2. Residual log-std, bias, within-site log-std (center station, 30 realizations/site) & spatial log-std (21 stations)
    lp_c = log_p[:, CENTER_STATION, :]
    lt_c = log_t[:, CENTER_STATION, :]
    lc_c = log_c[:, CENTER_STATION, :]
    res_c = lp_c - lt_c

    def _site_sig(arr):
        return np.mean([np.std(arr[groups == g], axis=0, ddof=1) for g in uniq_g], axis=0)

    sig_site_p = _site_sig(lp_c)
    sig_site_t = _site_sig(lt_c)
    sig_site_col = _site_sig(lc_c)

    sig_sp_p = np.mean(np.std(log_p, axis=1, ddof=1), axis=0)
    sig_sp_t = np.mean(np.std(log_t, axis=1, ddof=1), axis=0)
    sig_sp_col = np.mean(np.std(log_c, axis=1, ddof=1), axis=0)

    log_std_report = {}
    for bname, lo, hi in BANDS:
        bm = (freq >= lo) & (freq <= hi)
        s_p = float(np.mean(sig_site_p[bm]))
        s_t = float(np.mean(sig_site_t[bm]))
        sp_p = float(np.mean(sig_sp_p[bm]))
        sp_t = float(np.mean(sig_sp_t[bm]))
        log_std_report[bname] = {
            "res_log_std_center": float(np.std(res_c[:, bm], ddof=1)),
            "res_log_std_all21": float(np.std((log_p - log_t)[:, :, bm], ddof=1)),
            "bias_center": float(np.mean(res_c[:, bm])),
            "site_sigma_pred": s_p,
            "site_sigma_true": s_t,
            "site_sigma_col": float(np.mean(sig_site_col[bm])),
            "site_sigma_ratio": s_p / max(s_t, 1e-12),
            "site_sigma_mae": float(np.mean(np.abs(sig_site_p[bm] - sig_site_t[bm]))),
            "spatial_sigma_pred": sp_p,
            "spatial_sigma_true": sp_t,
            "spatial_sigma_col": float(np.mean(sig_sp_col[bm])),
            "spatial_sigma_ratio": sp_p / max(sp_t, 1e-12),
            "spatial_sigma_mae": float(np.mean(np.abs(sig_sp_p[bm] - sig_sp_t[bm]))),
        }

    # 3. Konno-Ohmachi b=20 and b=40
    ko20 = compute_ko_metrics(log_p, log_t, log_c, freq, w_ko20, mask=fres)
    ko40 = compute_ko_metrics(log_p, log_t, log_c, freq, w_ko40, mask=fres)

    # 4. Cross-station correlation rho(dx, f)
    rho_true = compute_cross_station_corr(log_t, freq, blob["dx_step"], max_lag_idx=10)
    rho_pred = compute_cross_station_corr(log_p, freq, blob["dx_step"], max_lag_idx=10)
    rho_col = compute_cross_station_corr(log_c, freq, blob["dx_step"], max_lag_idx=10)

    # 5. Sa(T) propagation (center station for within-site sigma_ln(Sa) + all-21 stations for L1)
    sa_center = compute_sa_metrics(lp_c, lt_c, lc_c, sa_w, groups=groups)
    sa_all21 = compute_sa_metrics(log_p, log_t, log_c, sa_w, groups=None)

    # 6. High-frequency g diagnostics
    g_p_c = lp_c - lc_c
    g_t_c = lt_c - lc_c
    hifreq = _hifreq_diagnostics(g_p_c, g_t_c, freq)

    return {
        "n_records": int(log_t.shape[0]),
        "harm_rate_all21": harm_all21,
        "bands_masked": bands_masked,
        "bands_unmasked": bands_unmasked,
        "log_std": log_std_report,
        "ko20": ko20,
        "ko40": ko40,
        "cross_station_corr": {
            "true": rho_true,
            "pred": rho_pred,
            "col": rho_col,
            "pred_mae_vs_true": _corr_mae(rho_pred, rho_true),
            "col_mae_vs_true": _corr_mae(rho_col, rho_true),
        },
        "sa_center": sa_center,
        "sa_all21": {k: v for k, v in sa_all21.items() if k != "per_period"},
        "hifreq_center": hifreq,
    }


@torch.no_grad()
def eval_section_split_expanded(
    base_model,
    refiner,
    cache: Cache,
    family: str,
    device: torch.device,
    w_ko20: np.ndarray,
    w_ko40: np.ndarray,
    sa_w: np.ndarray,
    *,
    n_samples: int = 8,
    n_steps: int = 8,
) -> dict:
    """Evaluate manifold:val or canon:val with masked L1, KO20/40, spatial log-std, and Sa(T)."""
    if family == "manifold":
        recs = [
            r for r in eval_records(cache, "val", families=(), positions=1)
            if r["kind"] == "section" and r.get("section_prefix", "manifold") != "canon"
        ]
    else:
        recs = [
            r for r in eval_records(cache, "val", families=(), positions=1)
            if r["kind"] == "section" and r.get("section_prefix") == "canon"
        ]
    if not recs:
        return {}
    ds = FastV3Dataset(cache, recs, 0, jitter=False, return_complex=(base_model.readout_kind == "complex"))
    loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_v3, num_workers=0)
    freq_hz = torch.as_tensor(cache.freq, dtype=torch.float32, device=device)
    freq_np = np.asarray(cache.freq, dtype=np.float64)

    modes = ("mean", "sample") if refiner is not None else ("mean",)
    accum = {
        md: {
            "err": {b[0]: 0.0 for b in BANDS},
            "pri": {b[0]: 0.0 for b in BANDS},
            "cnt": {b[0]: 0.0 for b in BANDS},
            "ko20_err": {b[0]: 0.0 for b in BANDS},
            "ko20_pri": {b[0]: 0.0 for b in BANDS},
            "ko40_err": {b[0]: 0.0 for b in BANDS},
            "ko40_pri": {b[0]: 0.0 for b in BANDS},
            "sp_rat_mid": [],
            "sp_rat_hi": [],
            "sa_l1": [],
            "sa_col": [],
            "harmed": 0,
            "total": 0,
        }
        for md in modes
    }

    for batch in loader:
        lv = batch["log_vs"].to(device)
        lz = batch["log_zeta"].to(device)
        rm = batch["row_mask"].to(device)
        lf1 = batch["log_f1"].to(device)
        lf2 = batch["log_f2"].to(device)
        query = batch["query"].to(device)
        target = batch["target"].to(device)
        prior = batch["prior"].to(device)
        valid = batch["valid"].to(device)
        prior_c = batch["prior_c"].to(device) if batch["prior_c"] is not None else None

        if refiner is None:
            out = base_model.forward_fields(lv, lz, rm, lf1, lf2, query, prior, freq_hz, prior_complex=prior_c)
            preds_by_mode = {"mean": out["log_tf_pred"].float().cpu().numpy()}
            fres_np = resolved_frequency_mask(out["f_res_hz"], freq_hz).cpu().numpy()
        else:
            base_out, g_base_5m, scale_x = evaluate_base_on_5m_grid(
                base_model, lv, lz, rm, lf1, lf2, query, prior, freq_hz,
                stride_x_m=refiner.stride_x_m, f_fm=refiner.f_fm,
            )
            samp = sample_refiner_at_queries(
                refiner, base_out, g_base_5m, float(scale_x.item()), query, freq_hz,
                n_samples=n_samples, n_steps=n_steps, seed=0,
            )
            pr_f = prior.float()
            preds_by_mode = {
                "mean": (pr_f + samp["g_mean"].float()).cpu().numpy(),
                "sample": (pr_f + samp["g_samples"][0].float()).cpu().numpy(),
            }
            fres_np = resolved_frequency_mask(base_out["f_res_hz"], freq_hz).cpu().numpy()

        lt_np = target.float().cpu().numpy()
        lc_np = prior.float().cpu().numpy()
        val_np = valid.cpu().numpy()
        mid_f = (freq_np >= 0.4) & (freq_np <= 2.5)
        hi_f = (freq_np >= 2.5) & (freq_np <= 10.0)

        for md, lp_np in preds_by_mode.items():
            st = accum[md]
            for i in range(lt_np.shape[0]):
                vi = val_np[i]
                if not np.any(vi):
                    continue
                p_i = lp_np[i, vi].astype(np.float64)
                t_i = lt_np[i, vi].astype(np.float64)
                c_i = lc_np[i, vi].astype(np.float64)
                fr_i = fres_np[i, vi]

                for bname, lo, hi in BANDS:
                    bm = (freq_np >= lo) & (freq_np <= hi)
                    m = fr_i[:, bm]
                    if np.any(m):
                        st["err"][bname] += float(np.sum(np.abs(p_i[:, bm] - t_i[:, bm])[m]))
                        st["pri"][bname] += float(np.sum(np.abs(c_i[:, bm] - t_i[:, bm])[m]))
                        st["cnt"][bname] += float(np.sum(m))

                ko20_i = compute_ko_metrics(p_i, t_i, c_i, freq_np, w_ko20, mask=fr_i)
                ko40_i = compute_ko_metrics(p_i, t_i, c_i, freq_np, w_ko40, mask=fr_i)
                for bname in ko20_i:
                    st["ko20_err"][bname] += ko20_i[bname]["pred_l1"]
                    st["ko20_pri"][bname] += ko20_i[bname]["col_l1"]
                    st["ko40_err"][bname] += ko40_i[bname]["pred_l1"]
                    st["ko40_pri"][bname] += ko40_i[bname]["col_l1"]

                if p_i.shape[0] >= 4:
                    tm = float(np.mean(np.std(t_i[:, mid_f], axis=0, ddof=1)))
                    pm = float(np.mean(np.std(p_i[:, mid_f], axis=0, ddof=1)))
                    th = float(np.mean(np.std(t_i[:, hi_f], axis=0, ddof=1)))
                    ph = float(np.mean(np.std(p_i[:, hi_f], axis=0, ddof=1)))
                    if tm > 1e-4:
                        st["sp_rat_mid"].append(pm / tm)
                    if th > 1e-4:
                        st["sp_rat_hi"].append(ph / th)

                sa_p = compute_log_sa_amp(p_i, sa_w)
                sa_t = compute_log_sa_amp(t_i, sa_w)
                sa_c = compute_log_sa_amp(c_i, sa_w)
                st["sa_l1"].append(float(np.mean(np.abs(sa_p - sa_t))))
                st["sa_col"].append(float(np.mean(np.abs(sa_c - sa_t))))

                re_p = float(np.mean(np.abs(p_i - t_i)[fr_i])) if np.any(fr_i) else 0.0
                re_c = float(np.mean(np.abs(c_i - t_i)[fr_i])) if np.any(fr_i) else 0.0
                st["harmed"] += int(re_p > re_c)
                st["total"] += 1

    out = {}
    for md in modes:
        st = accum[md]
        n_tot = max(st["total"], 1)
        bands = {}
        ko20 = {}
        ko40 = {}
        for bname, _, _ in BANDS:
            ep = st["err"][bname] / max(st["cnt"][bname], 1.0)
            ec = st["pri"][bname] / max(st["cnt"][bname], 1.0)
            bands[bname] = {"pred_l1": ep, "col_l1": ec, "skill": 1.0 - ep / max(ec, 1e-12)}
            k20p, k20c = st["ko20_err"][bname] / n_tot, st["ko20_pri"][bname] / n_tot
            ko20[bname] = {"pred_l1": k20p, "col_l1": k20c, "skill": 1.0 - k20p / max(k20c, 1e-12)}
            k40p, k40c = st["ko40_err"][bname] / n_tot, st["ko40_pri"][bname] / n_tot
            ko40[bname] = {"pred_l1": k40p, "col_l1": k40c, "skill": 1.0 - k40p / max(k40c, 1e-12)}
        sa_p_m = float(np.mean(st["sa_l1"]))
        sa_c_m = float(np.mean(st["sa_col"]))
        out[md] = {
            "n_sections": st["total"],
            "harm_rate": st["harmed"] / n_tot,
            "bands_masked": bands,
            "ko20": ko20,
            "ko40": ko40,
            "spatial_sigma_ratio_mid": float(np.mean(st["sp_rat_mid"])) if st["sp_rat_mid"] else 0.0,
            "spatial_sigma_ratio_high": float(np.mean(st["sp_rat_hi"])) if st["sp_rat_hi"] else 0.0,
            "sa_mean_l1": sa_p_m,
            "sa_col_l1": sa_c_m,
            "sa_skill": 1.0 - sa_p_m / max(sa_c_m, 1e-12),
        }
    return out


@torch.no_grad()
def eval_external_expanded(
    base_model,
    refiner,
    name: str,
    grid_path: Path,
    score_npz_path: Path,
    score_json_path: Path,
    rock_vs_cut: float,
    device: torch.device,
    *,
    n_samples: int = 16,
    n_steps: int = 8,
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
    dx_step = float(np.median(np.diff(x_m))) if x_m.size > 1 else 20.0

    w_ko20 = konno_ohmachi_matrix(freq, b=20.0)
    w_ko40 = konno_ohmachi_matrix(freq, b=40.0)
    sa_w = sa_amplification_weights(freq)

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

    if refiner is None:
        out = base_model.forward_fields(lv_t, lz_t, rm_t, lf1_t, lf2_t, query, prior_t, freq_t)
        preds = {"mean": log_col + out["g_pred"][0].float().cpu().numpy().astype(np.float64)}
    else:
        base_out, g_base_5m, scale_x = evaluate_base_on_5m_grid(
            base_model, lv_t, lz_t, rm_t, lf1_t, lf2_t, query, prior_t, freq_t,
            stride_x_m=refiner.stride_x_m, f_fm=refiner.f_fm,
        )
        samp = sample_refiner_at_queries(
            refiner, base_out, g_base_5m, float(scale_x.item()), query, freq_t,
            n_samples=n_samples, n_steps=n_steps, seed=0,
        )
        preds = {
            "mean": log_col + samp["g_mean"][0].float().cpu().numpy().astype(np.float64),
            "sample": log_col + samp["g_samples"][0, 0].float().cpu().numpy().astype(np.float64),
        }

    res = {}
    rho_true = compute_cross_station_corr(log_true[None, :, :], freq, dx_step, max_lag_idx=10)
    rho_col = compute_cross_station_corr(log_col[None, :, :], freq, dx_step, max_lag_idx=10)
    for md, log_p in preds.items():
        bands = {}
        for bname, lo, hi in BANDS:
            m = (freq >= lo) & (freq <= hi)
            ep = float(np.mean(np.abs(log_p[:, m] - log_true[:, m])))
            ec = float(np.mean(np.abs(log_col[:, m] - log_true[:, m])))
            bands[bname] = {
                "pred_l1": ep,
                "col_l1": ec,
                "skill": 1.0 - ep / max(ec, 1e-12),
                "pearson": _pearson(log_p[:, m], log_true[:, m]),
            }
        ko20 = compute_ko_metrics(log_p, log_true, log_col, freq, w_ko20)
        ko40 = compute_ko_metrics(log_p, log_true, log_col, freq, w_ko40)
        rho_p = compute_cross_station_corr(log_p[None, :, :], freq, dx_step, max_lag_idx=10)
        sa = compute_sa_metrics(log_p, log_true, log_col, sa_w)
        g_p = log_p - log_col
        entry = {
            "bands": bands,
            "ko20": ko20,
            "ko40": ko40,
            "hifreq": _hifreq_diagnostics(g_p, g_true, freq),
            "cross_station_corr_mae": _corr_mae(rho_p, rho_true),
            "col_cross_station_corr_mae": _corr_mae(rho_col, rho_true),
            "sa": {k: v for k, v in sa.items() if k != "per_period"},
        }
        if name in ("nice_pey", "nice_pey_100s"):
            flanks = (x_m < 200.0) | (x_m > 1300.0)
            if np.any(flanks):
                entry["flank_abs_g"] = float(np.mean(np.abs(g_p[flanks])))
        res[md] = entry
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--refiner-ckpt", type=Path, default=None, help="Optional Stage S3 Flow-Matching refiner checkpoint")
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--n-steps", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model, cfg = load_v3_checkpoint(args.ckpt, device)
    refiner = None
    if args.refiner_ckpt is not None:
        refiner, _ = load_s3_refiner(args.refiner_ckpt, device)

    cache = Cache(args.cache, include_troughs=True)
    freq_np = np.asarray(cache.freq, dtype=np.float64)
    freq_t = torch.as_tensor(cache.freq, dtype=torch.float32, device=device)
    w_ko20 = konno_ohmachi_matrix(freq_np, b=20.0)
    w_ko40 = konno_ohmachi_matrix(freq_np, b=40.0)
    sa_w = sa_amplification_weights(freq_np)

    report: dict = {
        "ckpt": str(args.ckpt),
        "refiner_ckpt": str(args.refiner_ckpt) if args.refiner_ckpt else None,
        "arch_version": cfg.get("arch_version"),
        "physics_probes": run_consistency_probes(base_model, freq_t, device),
        "run_splits": {},
        "section_splits": {},
        "external": {},
    }

    for fam in ("iid", "ood_dipping", "ood_three_layer"):
        print(f"[expanded eval] {fam}:test ...", flush=True)
        blob = predict_run_family(
            base_model, refiner, cache, fam, "test", device,
            batch_size=args.batch, n_samples=args.n_samples, n_steps=args.n_steps,
        )
        if refiner is None:
            report["run_splits"][f"{fam}:test"] = {
                "mean": score_run_family_expanded(blob, w_ko20, w_ko40, sa_w, mode="log_mean"),
            }
        else:
            report["run_splits"][f"{fam}:test"] = {
                "base": score_run_family_expanded(blob, w_ko20, w_ko40, sa_w, mode="log_base"),
                "mean": score_run_family_expanded(blob, w_ko20, w_ko40, sa_w, mode="log_mean"),
                "sample": score_run_family_expanded(blob, w_ko20, w_ko40, sa_w, mode="log_sample"),
            }

    for fam in ("manifold", "canon"):
        print(f"[expanded eval] {fam}:val ...", flush=True)
        report["section_splits"][f"{fam}:val"] = eval_section_split_expanded(
            base_model, refiner, cache, fam, device, w_ko20, w_ko40, sa_w,
            n_samples=args.n_samples, n_steps=args.n_steps,
        )

    ext_root = VARDOMAIN_DIR / "external" / "grids"
    ext_specs = (
        ("ti", ext_root / "ti_center_vs.npz", ext_root / "ti_run" / "score.npz", ext_root / "ti_run" / "score.json", 760.0),
        ("nice_pey_100s", ext_root / "nice_pey" / "section_1500.npz", ext_root / "nice_pey" / "run_100s" / "score.npz", ext_root / "nice_pey" / "run_100s" / "score.json", 999.0),
        ("nice", ext_root / "nice_vs.npz", ext_root / "nice_run" / "nice_score.npz", ext_root / "nice_run" / "nice_score.json", 1399.0),
    )
    for name, gp, sp, jp, cut in ext_specs:
        if gp.is_file() and sp.is_file() and jp.is_file():
            print(f"[expanded eval] external:{name} ...", flush=True)
            report["external"][name] = eval_external_expanded(
                base_model, refiner, name, gp, sp, jp, cut, device,
                n_samples=max(args.n_samples, 16), n_steps=args.n_steps,
            )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
