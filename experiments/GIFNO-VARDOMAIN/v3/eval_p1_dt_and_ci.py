#!/usr/bin/env python3
"""Part 1 High-Band dt Offset Verification & Paired 95% Bootstrap CIs (Milestone M1).

Quantifies:
1. High-band (2.5-10 Hz) dt time-integrator roll-off vs. width extrapolation by
   evaluating all 5 Part 1 neural models + Pretell (active W) on both:
     - narrow_horiz_p1 (dt = 0.02 s, W in {50, 100, 250} m, master_lx_m = 500 m,
       seeds 7101-7106, plus canon__nh_ctrl_cov0_w100m.npz)
     - width_gen_p1 (dt = 0.01 s, W in {50, 100, 250, 1000, 1500} m, master_lx_m = 1500 m,
       seeds 7101-7106, plus canon__wg_ctrl_cov0_w0100m.npz)
   Note on realization semantics: m0..m5 share identical macro-parameters and rf_seed
   across both suites at W in {50, 100, 250} m, but differ in FFT random-field
   realization due to master_lx_m = 500 m vs. 1500 m; ctrl_cov0_w100m (CoV=0) is
   bit-identical in Vs(x, z) across both suites.

2. Paired 95% bootstrap confidence intervals via analysis/bootstrap_ci.py
   (N_DRAW=2000, rng=np.random.default_rng(42), alpha=0.05) using 1D integer
   index arrays so pooled ratio-of-means skill S = 1 - sum(E_model) / sum(E_1D)
   and paired differences are computed on identical resampled units:
     - Track 1 center-station (iid:test, N=720 records, 24 Sobol site clusters)
       across all/low_cov/mid_cov/high_cov strata and bands
     - Track 1 pairwise CIs & win rates (IID-LocalScale vs. baselines & SoP)
     - Harmonic-mode strata (Mode 0 f0, Mode 1 3f0, Mode 2+ 5f0+, H1_f high)
       including LOGLO-POD (P128n128), pretell_500m, dmult_3x, and all 5 neural models
     - Width generalization CIs on width_gen_p1 and narrow_horiz_p1 at both
       master_cluster (n_masters=6) and station_record (n_stations) levels.

Outputs under experiments/GIFNO-VARDOMAIN/analysis/part1_ci/:
  - dt_offset_summary.{csv,json}
  - bootstrap_ci_track1_center.{csv,json}
  - bootstrap_ci_track1_pairwise.{csv,json}
  - bootstrap_ci_higher_modes.{csv,json}
  - bootstrap_ci_width_gen.{csv,json}
  - part1_ci_report.md
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Callable

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
REPO = VARDOMAIN_DIR.parents[1]
CASE7A_DIR = REPO / "experiments" / "case7a"
for _p in (str(VARDOMAIN_DIR), str(CASE7A_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analysis.bootstrap_ci import (  # noqa: E402
    bootstrap_cluster_statistic,
    bootstrap_statistic,
    bootstrap_win_rate,
)
from data import Cache, eval_records  # noqa: E402
from v3.eval_expanded_suite import CENTER_STATION, konno_ohmachi_matrix  # noqa: E402
from v3.eval_narrow_horiz_p1 import _pretell_active_domain_log_tf  # noqa: E402
from v3.eval_v3 import BANDS, load_v3_checkpoint  # noqa: E402
from v3.physics_invariants import VS_REF_MPS, ZETA_REF, resolved_frequency_mask  # noqa: E402
from v3.train_v3 import FastV3Dataset, collate_v3  # noqa: E402

N_DRAW = 2000
SEED = 42
ALPHA = 0.05

PRIMARY_MODEL = "GSR-ResNO (IID-LocalScale)"

PART1_CKPTS: tuple[tuple[str, str], ...] = (
    ("GSR-ResNO (IID-500m)", "checkpoints/vardomain/v3_operator/h1_iid_500m/best_model.pt"),
    ("GSR-ResNO (IID-500+pads)", "checkpoints/vardomain/v3_operator/h2_iid_500_1000_1500m/best_model.pt"),
    ("GSR-ResNO (IID-LocalScale)", "checkpoints/vardomain/v3_operator/h4_iid_local_scale_r6k/best_model.pt"),
    ("GSR-ResNO (S0+IID-500m)", "checkpoints/vardomain/v3_operator/h3_s0_iid_500m/best_model.pt"),
    ("GSR-ResNO (S0+IID-500m lowLR)", "checkpoints/vardomain/v3_operator/h3_s0_iid_500m_lowlr/best_model.pt"),
)

PAIRWISE_BASELINES: tuple[str, ...] = (
    "GSR-ResNO (IID-500+pads)",
    "GSR-ResNO (IID-500m)",
    "GSR-ResNO (S0+IID-500m)",
    "GSR-ResNO (S0+IID-500m lowLR)",
    "pretell_500m",
    "toro",
    "passeri",
    "dmult_3x",
)

HIGHER_MODE_WINDOWS: tuple[tuple[str, float, float], ...] = (
    ("mode_0_f0", 0.7, 1.4),
    ("mode_1_3f0", 2.2, 3.8),
    ("mode_2p_5f0p", 4.0, 10.0),
)

WIDTH_GEN_BANDS: tuple[tuple[str, float, float], ...] = BANDS


def _clean_json(obj):
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, (np.floating, np.integer)):
        val = obj.item()
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return None
        return val
    return obj


def _write_csv_and_json(rows: list[dict], cols: list[str], out_stem: Path, meta: dict | None = None) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    with open(out_stem.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            row_out = {}
            for c in cols:
                v = r[c]
                if isinstance(v, float) and math.isnan(v):
                    row_out[c] = "NaN"
                else:
                    row_out[c] = v
            w.writerow(row_out)

    payload = {
        "metadata": _clean_json(meta or {}),
        "n_rows": len(rows),
        "columns": cols,
        "rows": _clean_json(rows),
    }
    out_stem.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")


def _run_bootstrap(
    idx: np.ndarray,
    unit_ids: np.ndarray,
    unit_kind: str,
    stat_fn: Callable[[np.ndarray], float],
) -> dict:
    rng = np.random.default_rng(SEED)
    if unit_kind in ("record", "station_record", "domain_record"):
        return bootstrap_statistic(idx, unit_ids, stat_fn, n_draw=N_DRAW, rng=rng, alpha=ALPHA)
    if unit_kind in ("site_cluster", "master_cluster"):
        return bootstrap_cluster_statistic(idx, unit_ids, stat_fn, n_draw=N_DRAW, rng=rng, alpha=ALPHA)
    raise ValueError(f"Unknown unit_kind: {unit_kind}")


@torch.no_grad()
def _predict_track1_center(
    models: list[tuple[str, torch.nn.Module]],
    cache: Cache,
    recs: list[dict],
    freq: np.ndarray,
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, np.ndarray]:
    ds = FastV3Dataset(cache, recs, seed=0, jitter=False, return_complex=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_v3, num_workers=0)
    f_t = torch.as_tensor(freq, dtype=torch.float32, device=device)

    preds: dict[str, list[np.ndarray]] = {lbl: [] for lbl, _ in models}
    for batch in loader:
        lv = batch["log_vs"].to(device)
        lz = batch["log_zeta"].to(device)
        rm = batch["row_mask"].to(device)
        lf1 = batch["log_f1"].to(device)
        lf2 = batch["log_f2"].to(device)
        q = batch["query"].to(device)
        pr = batch["prior"].to(device)
        for lbl, model in models:
            model.eval()
            out = model.forward_fields(lv, lz, rm, lf1, lf2, q, pr, f_t)
            preds[lbl].append(out["log_tf_pred"][:, CENTER_STATION, :].float().cpu().numpy())

    return {lbl: np.concatenate(chunks, axis=0).astype(np.float64) for lbl, chunks in preds.items()}


def _precompute_track1_per_record_arrays(
    log_pred: np.ndarray,
    log_true: np.ndarray,
    log_col: np.ndarray,
    freq: np.ndarray,
    f_mask: np.ndarray,
    w_ko20: np.ndarray,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute aligned (N,) per-record error, 1D error, and harm arrays matching analyze_iid_skills_harms.py."""
    err_p = np.abs(log_pred - log_true)
    err_c = np.abs(log_col - log_true)

    lp20 = np.log(np.clip(np.exp(log_pred) @ w_ko20.T, 1e-6, None))
    lt20 = np.log(np.clip(np.exp(log_true) @ w_ko20.T, 1e-6, None))
    lc20 = np.log(np.clip(np.exp(log_col) @ w_ko20.T, 1e-6, None))
    err_p20 = np.abs(lp20 - lt20)
    err_c20 = np.abs(lc20 - lt20)

    out: dict[str, dict[str, np.ndarray]] = {}
    for bname, lo, hi in BANDS:
        bm = ((freq >= lo) & (freq <= hi))[None, :] & f_mask
        w = bm.astype(np.float64)
        denom = np.maximum(w.sum(axis=1), 1.0)
        rec_p = (err_p * w).sum(axis=1) / denom
        rec_c = (err_c * w).sum(axis=1) / denom
        rec_p20 = (err_p20 * w).sum(axis=1) / denom
        rec_c20 = (err_c20 * w).sum(axis=1) / denom
        rec_harm = (rec_p > rec_c).astype(np.float64)
        out[bname] = {
            "rec_p": rec_p,
            "rec_c": rec_c,
            "rec_p20": rec_p20,
            "rec_c20": rec_c20,
            "rec_harm": rec_harm,
        }
    return out


def compute_track1_center_and_pairwise(
    models: list[tuple[str, torch.nn.Module]],
    cache: Cache,
    h5_dir: Path,
    sop_npz_path: Path,
    device: torch.device,
    out_dir: Path,
    batch_size: int = 16,
) -> tuple[list[dict], list[dict], dict[str, np.ndarray]]:
    """Compute bootstrap_ci_track1_center and bootstrap_ci_track1_pairwise."""
    recs = [r for r in eval_records(cache, "test", families=("iid",), widths=(500,), positions=1) if r["kind"] == "run" and r["width"] == 500]
    runs_arr = np.array([int(r["index"]) for r in recs], dtype=np.int64)
    group_ids = np.load(cache.root / "iid" / "group.npy")[runs_arr]
    freq = np.asarray(cache.freq, dtype=np.float64)
    w_ko20 = konno_ohmachi_matrix(freq, b=20.0)

    sop = np.load(sop_npz_path)
    if not np.array_equal(runs_arr, sop["runs"]):
        raise RuntimeError("sop_synthetic_iid.npz runs do not match cache_t2 iid:test ordering")

    lt = np.log(np.clip(np.asarray(sop["tf_true"], dtype=np.float64), 1e-6, None))
    lc = np.log(np.clip(np.asarray(sop["tf_col"], dtype=np.float64), 1e-6, None))
    fm = np.asarray(sop["f_mask"], dtype=bool)

    cov_arr = np.empty(runs_arr.size, dtype=np.float64)
    for i, rid in enumerate(runs_arr):
        with h5py.File(h5_dir / f"run_{int(rid)}.h5", "r") as h:
            cov_arr[i] = float(h["params"].attrs["CoV"])

    preds_center: dict[str, np.ndarray] = {}
    for sop_name in ("toro", "passeri", "pretell_500m", "dmult_3x", "dmult_6x"):
        preds_center[sop_name] = np.log(np.clip(np.asarray(sop[sop_name], dtype=np.float64), 1e-6, None))
    preds_center.update(_predict_track1_center(models, cache, recs, freq, device, batch_size=batch_size))

    per_rec: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for mname, lp in preds_center.items():
        per_rec[mname] = _precompute_track1_per_record_arrays(lp, lt, lc, freq, fm, w_ko20)

    qs = np.quantile(cov_arr, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
    strata_masks: dict[str, np.ndarray] = {
        "all": np.ones(runs_arr.size, dtype=bool),
        "low_cov": (cov_arr >= qs[0] - 1e-9) & (cov_arr <= qs[1]),
        "mid_cov": (cov_arr > qs[1]) & (cov_arr <= qs[2]),
        "high_cov": (cov_arr > qs[2]) & (cov_arr <= qs[3] + 1e-9),
    }

    center_rows: list[dict] = []
    method_order = (
        "toro",
        "passeri",
        "pretell_500m",
        "dmult_3x",
        "dmult_6x",
        "GSR-ResNO (IID-500m)",
        "GSR-ResNO (IID-500+pads)",
        "GSR-ResNO (IID-LocalScale)",
        "GSR-ResNO (S0+IID-500m)",
        "GSR-ResNO (S0+IID-500m lowLR)",
    )

    for unit_kind in ("record", "site_cluster"):
        for sname, smask in strata_masks.items():
            sub_runs = runs_arr[smask]
            sub_groups = group_ids[smask]
            unit_ids = sub_runs if unit_kind == "record" else sub_groups
            n_units = int(np.unique(unit_ids).size)
            idx_local = np.arange(sub_runs.size, dtype=np.float64)

            for mname in method_order:
                for bname, _, _ in BANDS:
                    rp = per_rec[mname][bname]["rec_p"][smask]
                    rc = per_rec[mname][bname]["rec_c"][smask]
                    rp20 = per_rec[mname][bname]["rec_p20"][smask]
                    rc20 = per_rec[mname][bname]["rec_c20"][smask]
                    rh = per_rec[mname][bname]["rec_harm"][smask]

                    stat_map: dict[str, Callable[[np.ndarray], float]] = {
                        "e_l1": lambda p_idx, _rp=rp: float(np.mean(_rp[p_idx.astype(int)])),
                        "skill": lambda p_idx, _rp=rp, _rc=rc: 1.0 - float(np.sum(_rp[p_idx.astype(int)])) / max(float(np.sum(_rc[p_idx.astype(int)])), 1e-12),
                        "ko20_skill": lambda p_idx, _rp=rp20, _rc=rc20: 1.0 - float(np.sum(_rp[p_idx.astype(int)])) / max(float(np.sum(_rc[p_idx.astype(int)])), 1e-12),
                        "harm_rate": lambda p_idx, _rh=rh: float(np.mean(_rh[p_idx.astype(int)])),
                    }
                    for metric_name, fn in stat_map.items():
                        ci = _run_bootstrap(idx_local, unit_ids, unit_kind, fn)
                        center_rows.append({
                            "split": "iid:test",
                            "unit": unit_kind,
                            "n_units": n_units,
                            "method": mname,
                            "stratum": sname,
                            "band": bname,
                            "metric": metric_name,
                            "point": round(ci["point"], 6),
                            "ci_low": round(ci["low"], 6),
                            "ci_high": round(ci["high"], 6),
                            "n_draw": N_DRAW,
                            "seed": SEED,
                        })

    center_cols = [
        "split", "unit", "n_units", "method", "stratum", "band", "metric",
        "point", "ci_low", "ci_high", "n_draw", "seed",
    ]
    _write_csv_and_json(
        center_rows,
        center_cols,
        out_dir / "bootstrap_ci_track1_center",
        meta={
            "split": "iid:test",
            "n_records": int(runs_arr.size),
            "n_site_clusters": int(np.unique(group_ids).size),
            "cov_tertile_edges": [float(x) for x in qs],
            "skill_definition": "pooled_ratio_of_means: 1 - sum(E_model) / sum(E_1D)",
            "bootstrap": {"n_draw": N_DRAW, "seed": SEED, "alpha": ALPHA},
        },
    )

    # Pairwise CIs & win rates: model_a = IID-LocalScale vs model_b
    pairwise_rows: list[dict] = []
    idx_all = np.arange(runs_arr.size, dtype=np.float64)
    for unit_kind in ("record", "site_cluster"):
        unit_ids = runs_arr if unit_kind == "record" else group_ids
        n_units = int(np.unique(unit_ids).size)
        for model_b in PAIRWISE_BASELINES:
            for bname, _, _ in BANDS:
                a_d = per_rec[PRIMARY_MODEL][bname]
                b_d = per_rec[model_b][bname]
                rc = a_d["rec_c"]

                diff_specs: list[tuple[str, Callable[[np.ndarray], float], np.ndarray, np.ndarray, bool]] = [
                    (
                        "e_l1",
                        lambda p_idx, _ap=a_d["rec_p"], _bp=b_d["rec_p"]: float(
                            np.mean(_ap[p_idx.astype(int)]) - np.mean(_bp[p_idx.astype(int)])
                        ),
                        a_d["rec_p"],
                        b_d["rec_p"],
                        True,
                    ),
                    (
                        "skill",
                        lambda p_idx, _ap=a_d["rec_p"], _bp=b_d["rec_p"], _rc=rc: (
                            (1.0 - float(np.sum(_ap[p_idx.astype(int)])) / max(float(np.sum(_rc[p_idx.astype(int)])), 1e-12))
                            - (1.0 - float(np.sum(_bp[p_idx.astype(int)])) / max(float(np.sum(_rc[p_idx.astype(int)])), 1e-12))
                        ),
                        a_d["rec_p"],
                        b_d["rec_p"],
                        True,
                    ),
                    (
                        "ko20_skill",
                        lambda p_idx, _ap=a_d["rec_p20"], _bp=b_d["rec_p20"], _rc=a_d["rec_c20"]: (
                            (1.0 - float(np.sum(_ap[p_idx.astype(int)])) / max(float(np.sum(_rc[p_idx.astype(int)])), 1e-12))
                            - (1.0 - float(np.sum(_bp[p_idx.astype(int)])) / max(float(np.sum(_rc[p_idx.astype(int)])), 1e-12))
                        ),
                        a_d["rec_p20"],
                        b_d["rec_p20"],
                        True,
                    ),
                    (
                        "harm_rate",
                        lambda p_idx, _ah=a_d["rec_harm"], _bh=b_d["rec_harm"]: float(
                            np.mean(_ah[p_idx.astype(int)]) - np.mean(_bh[p_idx.astype(int)])
                        ),
                        a_d["rec_harm"],
                        b_d["rec_harm"],
                        True,
                    ),
                ]

                for metric_name, diff_fn, score_a, score_b, lower_is_better in diff_specs:
                    d_ci = _run_bootstrap(idx_all, unit_ids, unit_kind, diff_fn)
                    wr_ci = bootstrap_win_rate(
                        score_a,
                        score_b,
                        unit_ids,
                        lower_is_better=lower_is_better,
                        n_draw=N_DRAW,
                        rng=np.random.default_rng(SEED),
                        alpha=ALPHA,
                    )
                    pairwise_rows.append({
                        "split": "iid:test",
                        "unit": unit_kind,
                        "n_units": n_units,
                        "model_a": PRIMARY_MODEL,
                        "model_b": model_b,
                        "band": bname,
                        "metric": metric_name,
                        "diff_point": round(d_ci["point"], 6),
                        "ci_low": round(d_ci["low"], 6),
                        "ci_high": round(d_ci["high"], 6),
                        "win_rate_point": round(wr_ci["point"], 6),
                        "win_rate_ci_low": round(wr_ci["low"], 6),
                        "win_rate_ci_high": round(wr_ci["high"], 6),
                        "n_draw": N_DRAW,
                        "seed": SEED,
                    })

    pairwise_cols = [
        "split", "unit", "n_units", "model_a", "model_b", "band", "metric",
        "diff_point", "ci_low", "ci_high",
        "win_rate_point", "win_rate_ci_low", "win_rate_ci_high",
        "n_draw", "seed",
    ]
    _write_csv_and_json(
        pairwise_rows,
        pairwise_cols,
        out_dir / "bootstrap_ci_track1_pairwise",
        meta={
            "split": "iid:test",
            "model_a": PRIMARY_MODEL,
            "sign_convention": "diff_point = metric(model_a) - metric(model_b)",
            "win_rate_note": "record unit evaluates per-record wins (N=720); site_cluster collapses 30 seeds/site by median before resampling 24 sites",
            "bootstrap": {"n_draw": N_DRAW, "seed": SEED, "alpha": ALPHA},
        },
    )

    return center_rows, pairwise_rows, preds_center


def compute_higher_modes_ci(
    preds_center: dict[str, np.ndarray],
    cache: Cache,
    h5_dir: Path,
    sop_npz_path: Path,
    frozen_p128_npz: Path,
    out_dir: Path,
) -> list[dict]:
    """Compute bootstrap_ci_higher_modes matching test_operator_properties.py."""
    recs = [r for r in eval_records(cache, "test", families=("iid",), widths=(500,), positions=1) if r["kind"] == "run" and r["width"] == 500]
    runs_arr = np.array([int(r["index"]) for r in recs], dtype=np.int64)
    group_ids = np.load(cache.root / "iid" / "group.npy")[runs_arr]
    freq = np.asarray(cache.freq, dtype=np.float64)
    dlnf = np.diff(np.log(freq))

    f0_site = np.empty(runs_arr.size, dtype=np.float64)
    for i, rid in enumerate(runs_arr):
        with h5py.File(h5_dir / f"run_{int(rid)}.h5", "r") as h:
            pa = h["params"].attrs
            h_soil = float(pa["H_discretized"] if "H_discretized" in pa else pa["H"])
            f0_site[i] = float(pa["Vs1"]) / max(4.0 * h_soil, 1.0)

    sop = np.load(sop_npz_path)
    lt = np.log(np.clip(np.asarray(sop["tf_true"], dtype=np.float64), 1e-6, None))
    lc = np.log(np.clip(np.asarray(sop["tf_col"], dtype=np.float64), 1e-6, None))
    fm = np.asarray(sop["f_mask"], dtype=bool)

    hm_preds: dict[str, np.ndarray] = {
        "pretell_500m": preds_center["pretell_500m"],
        "dmult_3x": preds_center["dmult_3x"],
    }
    p128 = np.load(frozen_p128_npz)
    run_to_row = {int(r): k for k, r in enumerate(p128["run"])}
    idx_map = [run_to_row[int(r)] for r in runs_arr]
    hm_preds["LOGLO-POD (P128n128)"] = np.asarray(p128["log_pred"][idx_map], dtype=np.float64)
    for lbl, _ in PART1_CKPTS:
        hm_preds[lbl] = preds_center[lbl]

    f_over_f0 = freq[None, :] / f0_site[:, None]
    hi_mask_f = (freq >= 2.5) & (freq <= 10.0)
    hi_edge_mask = hi_mask_f[:-1] & hi_mask_f[1:]
    fm_edges = fm[:, :-1] & fm[:, 1:] & hi_edge_mask[None, :]
    gt_delta = lt - lc
    gt_d_df = np.diff(gt_delta, axis=1) / dlnf[None, :]
    zero_d_df = np.zeros_like(gt_d_df)

    # Precompute per-record numerators and denominators per method and mode
    per_rec_hm: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    for mname, lp in hm_preds.items():
        per_rec_hm[mname] = {}
        err_p = np.abs(lp - lt)
        err_c = np.abs(lc - lt)
        for mode_name, r_lo, r_hi in HIGHER_MODE_WINDOWS:
            hm = fm & (f_over_f0 >= r_lo) & (f_over_f0 <= r_hi)
            w = hm.astype(np.float64)
            per_rec_hm[mname][mode_name] = (
                (err_p * w).sum(axis=1),
                (err_c * w).sum(axis=1),
                w.sum(axis=1),
            )
        pred_d_df = np.diff(lp - lc, axis=1) / dlnf[None, :]
        h1_p = np.abs(pred_d_df - gt_d_df)
        h1_c = np.abs(zero_d_df - gt_d_df)
        we = fm_edges.astype(np.float64)
        per_rec_hm[mname]["h1f_high"] = (
            (h1_p * we).sum(axis=1),
            (h1_c * we).sum(axis=1),
            we.sum(axis=1),
        )

    methods_hm = (
        "pretell_500m",
        "dmult_3x",
        "LOGLO-POD (P128n128)",
        "GSR-ResNO (IID-500m)",
        "GSR-ResNO (IID-500+pads)",
        "GSR-ResNO (IID-LocalScale)",
        "GSR-ResNO (S0+IID-500m)",
        "GSR-ResNO (S0+IID-500m lowLR)",
    )
    modes_all = ("mode_0_f0", "mode_1_3f0", "mode_2p_5f0p", "h1f_high")

    # Comparisons: every method vs LOGLO-POD (P128n128), plus IID-LocalScale vs IID-500+pads, S0+IID-500m, pretell_500m
    pair_specs: list[tuple[str, str]] = [(m, "LOGLO-POD (P128n128)") for m in methods_hm]
    for b in ("GSR-ResNO (IID-500+pads)", "GSR-ResNO (S0+IID-500m)", "pretell_500m"):
        pair_specs.append((PRIMARY_MODEL, b))

    rows: list[dict] = []
    idx_all = np.arange(runs_arr.size, dtype=np.float64)

    for unit_kind in ("record", "site_cluster"):
        unit_ids = runs_arr if unit_kind == "record" else group_ids
        n_units = int(np.unique(unit_ids).size)
        for mname, base_name in pair_specs:
            for mode_name in modes_all:
                sp, sc, cnt = per_rec_hm[mname][mode_name]
                bp, bc, bcnt = per_rec_hm[base_name][mode_name]

                def _el1(p_idx: np.ndarray, _sp=sp, _cnt=cnt) -> float:
                    ii = p_idx.astype(int)
                    return float(np.sum(_sp[ii])) / max(float(np.sum(_cnt[ii])), 1.0)

                def _skill(p_idx: np.ndarray, _sp=sp, _sc=sc) -> float:
                    ii = p_idx.astype(int)
                    return 1.0 - float(np.sum(_sp[ii])) / max(float(np.sum(_sc[ii])), 1e-12)

                def _diff_el1(p_idx: np.ndarray, _sp=sp, _cnt=cnt, _bp=bp, _bcnt=bcnt) -> float:
                    ii = p_idx.astype(int)
                    v_m = float(np.sum(_sp[ii])) / max(float(np.sum(_cnt[ii])), 1.0)
                    v_b = float(np.sum(_bp[ii])) / max(float(np.sum(_bcnt[ii])), 1.0)
                    return v_m - v_b

                def _diff_skill(p_idx: np.ndarray, _sp=sp, _sc=sc, _bp=bp, _bc=bc) -> float:
                    ii = p_idx.astype(int)
                    s_m = 1.0 - float(np.sum(_sp[ii])) / max(float(np.sum(_sc[ii])), 1e-12)
                    s_b = 1.0 - float(np.sum(_bp[ii])) / max(float(np.sum(_bc[ii])), 1e-12)
                    return s_m - s_b

                for metric_name, stat_fn, diff_fn in (
                    ("e_l1", _el1, _diff_el1),
                    ("skill", _skill, _diff_skill),
                ):
                    ci = _run_bootstrap(idx_all, unit_ids, unit_kind, stat_fn)
                    dci = _run_bootstrap(idx_all, unit_ids, unit_kind, diff_fn)
                    rows.append({
                        "split": "iid:test",
                        "unit": unit_kind,
                        "n_units": n_units,
                        "method": mname,
                        "comparison_baseline": base_name,
                        "mode": mode_name,
                        "metric": metric_name,
                        "point": round(ci["point"], 6),
                        "ci_low": round(ci["low"], 6),
                        "ci_high": round(ci["high"], 6),
                        "diff_vs_baseline_point": round(dci["point"], 6),
                        "diff_ci_low": round(dci["low"], 6),
                        "diff_ci_high": round(dci["high"], 6),
                        "n_draw": N_DRAW,
                        "seed": SEED,
                    })

    cols = [
        "split", "unit", "n_units", "method", "comparison_baseline", "mode", "metric",
        "point", "ci_low", "ci_high", "diff_vs_baseline_point", "diff_ci_low", "diff_ci_high",
        "n_draw", "seed",
    ]
    _write_csv_and_json(
        rows,
        cols,
        out_dir / "bootstrap_ci_higher_modes",
        meta={
            "split": "iid:test",
            "mode_windows": {
                "mode_0_f0": "0.7 <= f/f0 <= 1.4",
                "mode_1_3f0": "2.2 <= f/f0 <= 3.8",
                "mode_2p_5f0p": "4.0 <= f/f0 <= 10.0",
                "h1f_high": "d(Delta_TF)/d(ln f) over 2.5 <= f <= 10.0 Hz",
            },
            "sign_convention": "diff_vs_baseline_point = metric(method) - metric(comparison_baseline)",
            "bootstrap": {"n_draw": N_DRAW, "seed": SEED, "alpha": ALPHA},
        },
    )
    return rows


def _extract_master_id(path: Path) -> str:
    m = re.search(r"_(m\d+)_w\d+m", path.stem)
    if not m:
        raise ValueError(f"Could not extract master id from {path.name}")
    return m.group(1)


@torch.no_grad()
def _evaluate_width_suite_raw(
    suite_name: str,
    dt_s: float,
    npz_dir: Path,
    freq: np.ndarray,
    models: list[tuple[str, torch.nn.Module]],
    device: torch.device,
    *,
    pad_m: int = 384,
    margin_m: float = 5.0,
) -> dict:
    """Evaluate all models + Pretell (active W) on a narrow_horiz_p1 or width_gen_p1 suite."""
    f_t = torch.as_tensor(freq, dtype=torch.float32, device=device)
    all_files = sorted(npz_dir.glob("*.npz"))
    ctrl_files = [p for p in all_files if "cov0" in p.stem]
    var_files = [p for p in all_files if "cov0" not in p.stem]

    # CoV=0 1D outcrop calibration control check (all_x matches eval_narrow_horiz_p1.py)
    ctrl_mid = float("nan")
    ctrl_high = float("nan")
    ctrl_overall = float("nan")
    ctrl_name = ""
    if ctrl_files:
        cp = ctrl_files[0]
        ctrl_name = cp.name
        cd = np.load(cp)
        diff_ctrl = np.abs(np.asarray(cd["log_tf"], dtype=np.float64) - np.asarray(cd["log_tf1d"], dtype=np.float64))
        mid_m = (freq >= 0.4) & (freq <= 2.5)
        hi_m = (freq >= 2.5) & (freq <= 10.0)
        ov_m = (freq >= 0.1) & (freq <= 10.0)
        ctrl_mid = float(np.mean(diff_ctrl[:, mid_m]))
        ctrl_high = float(np.mean(diff_ctrl[:, hi_m]))
        ctrl_overall = float(np.mean(diff_ctrl[:, ov_m]))

    station_records_by_w: dict[int, dict] = {}
    by_w: dict[int, list[Path]] = {}
    for p in var_files:
        d = np.load(p)
        f2 = float(d["f2_hz"])
        if abs(f2 - 10.0) > 1e-2:
            raise ValueError(f"Part 1 requires f2 == 10.0 Hz, got {f2} in {p}")
        by_w.setdefault(int(d["vs"].shape[1]), []).append(p)

    method_names = ["Pretell (active W)"] + [lbl for lbl, _ in models]

    for w_m in sorted(by_w):
        p_list = sorted(by_w[w_m])
        acc_true, acc_col, acc_fmask = [], [], []
        acc_master, acc_sample_id = [], []
        acc_pred: dict[str, list[np.ndarray]] = {m: [] for m in method_names}

        for p in p_list:
            master_id = _extract_master_id(p)
            d = np.load(p)
            vs = np.asarray(d["vs"], dtype=np.float64)
            zeta = np.asarray(d["zeta"], dtype=np.float64)
            x_m = np.asarray(d["x_m"], dtype=np.float64)
            lt_all = np.asarray(d["log_tf"], dtype=np.float64)
            lc_all = np.asarray(d["log_tf1d"], dtype=np.float64)
            f1 = float(d["f1_hz"])
            f2 = float(d["f2_hz"])

            keep = (x_m >= margin_m) & (x_m <= float(w_m) - margin_m)
            xk = x_m[keep]
            lt = lt_all[keep]
            lc = lc_all[keep]

            cols_idx = np.clip(np.round(xk).astype(int), 0, w_m - 1)
            f_res = np.minimum(10.0, np.min(vs[:, cols_idx], axis=0) / 10.0)
            fmask = freq[None, :] <= f_res[:, None]

            acc_true.append(lt)
            acc_col.append(lc)
            acc_fmask.append(fmask)
            acc_master.extend([master_id] * int(xk.size))
            acc_sample_id.extend([p.stem] * int(xk.size))

            lp_pret = _pretell_active_domain_log_tf(vs, zeta, f1, f2, freq)
            acc_pred["Pretell (active W)"].append(np.repeat(lp_pret[None, :], xk.size, axis=0))

            lv_p = np.pad(np.log(np.maximum(vs, 1.0) / VS_REF_MPS).astype(np.float32), ((0, 0), (pad_m, pad_m)), mode="edge")
            lz_p = np.pad(np.log(np.maximum(zeta, 1e-6) / ZETA_REF).astype(np.float32), ((0, 0), (pad_m, pad_m)), mode="edge")
            rm_p = np.ones_like(lv_p, dtype=np.float32)
            lv_t = torch.as_tensor(lv_p[None], device=device)
            lz_t = torch.as_tensor(lz_p[None], device=device)
            rm_t = torch.as_tensor(rm_p[None], device=device)
            lf1_t = torch.tensor([float(np.log(max(f1, 1e-3)))], dtype=torch.float32, device=device)
            lf2_t = torch.tensor([float(np.log(max(f2, 1e-3)))], dtype=torch.float32, device=device)
            q_t = torch.as_tensor((xk + float(pad_m))[None], dtype=torch.float32, device=device)
            pr_t = torch.as_tensor(lc[None].astype(np.float32), device=device)

            for lbl, model in models:
                model.eval()
                out = model.forward_fields(lv_t, lz_t, rm_t, lf1_t, lf2_t, q_t, pr_t, f_t)
                acc_pred[lbl].append(out["log_tf_pred"][0].float().cpu().numpy().astype(np.float64))

        lt_cat = np.concatenate(acc_true, axis=0)
        lc_cat = np.concatenate(acc_col, axis=0)
        fm_cat = np.concatenate(acc_fmask, axis=0)
        master_arr = np.asarray(acc_master)
        sample_arr = np.asarray(acc_sample_id)
        pred_cats = {m: np.concatenate(chunks, axis=0) for m, chunks in acc_pred.items()}

        station_records_by_w[w_m] = {
            "n_domains": len(p_list),
            "n_stations": int(lt_cat.shape[0]),
            "master_ids": master_arr,
            "sample_ids": sample_arr,
            "log_true": lt_cat,
            "log_col": lc_cat,
            "f_mask": fm_cat,
            "preds": pred_cats,
        }

    return {
        "suite": suite_name,
        "dt_s": dt_s,
        "ctrl_name": ctrl_name,
        "ctrl_cov0_e_l1_mid": ctrl_mid,
        "ctrl_cov0_e_l1_high": ctrl_high,
        "ctrl_cov0_e_l1_overall": ctrl_overall,
        "by_w": station_records_by_w,
        "method_names": method_names,
    }


def _build_station_band_stats(
    by_w_entries: list[dict],
    freq: np.ndarray,
    method_names: list[str],
) -> dict:
    """Concatenate station-level arrays across one or more widths for pooled & bootstrap scoring."""
    lt = np.concatenate([e["log_true"] for e in by_w_entries], axis=0)
    lc = np.concatenate([e["log_col"] for e in by_w_entries], axis=0)
    fm = np.concatenate([e["f_mask"] for e in by_w_entries], axis=0)
    master_ids = np.concatenate([e["master_ids"] for e in by_w_entries], axis=0)
    sample_ids = np.concatenate([e["sample_ids"] for e in by_w_entries], axis=0)

    err_c = np.abs(lc - lt)
    out_methods: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for mname in method_names:
        lp = np.concatenate([e["preds"][mname] for e in by_w_entries], axis=0)
        err_p = np.abs(lp - lt)
        out_methods[mname] = {}
        for bname, lo, hi in WIDTH_GEN_BANDS:
            bm = fm & (freq[None, :] >= lo) & (freq[None, :] <= hi)
            w = bm.astype(np.float64)
            sum_p = (err_p * w).sum(axis=1)
            sum_c = (err_c * w).sum(axis=1)
            cnt = w.sum(axis=1)
            mean_p = sum_p / np.maximum(cnt, 1.0)
            mean_c = sum_c / np.maximum(cnt, 1.0)
            harm = ((cnt > 0) & (mean_p > mean_c)).astype(np.float64)
            out_methods[mname][bname] = {
                "sum_p": sum_p,
                "sum_c": sum_c,
                "cnt": cnt,
                "harm": harm,
            }
    return {
        "n_stations": int(lt.shape[0]),
        "n_masters": int(np.unique(master_ids).size),
        "n_domains": int(np.unique(sample_ids).size),
        "master_ids": master_ids,
        "sample_ids": sample_ids,
        "methods": out_methods,
    }


def compute_dt_and_width_gen(
    models: list[tuple[str, torch.nn.Module]],
    nh_dir: Path,
    wg_dir: Path,
    freq: np.ndarray,
    device: torch.device,
    out_dir: Path,
) -> tuple[list[dict], list[dict], dict]:
    """Compute dt_offset_summary and bootstrap_ci_width_gen."""
    nh_res = _evaluate_width_suite_raw("narrow_horiz_p1", 0.02, nh_dir, freq, models, device)
    wg_res = _evaluate_width_suite_raw("width_gen_p1", 0.01, wg_dir, freq, models, device)

    method_names = wg_res["method_names"]

    # Point lookup for dt_offset_delta_skill = S(dt=0.02) - S(dt=0.01)
    point_skills: dict[tuple[str, int, str, str], dict[str, float]] = {}
    for suite_res in (nh_res, wg_res):
        sname = suite_res["suite"]
        for w_m, w_entry in suite_res["by_w"].items():
            sb = _build_station_band_stats([w_entry], freq, method_names)
            for mname in method_names:
                for bname, _, _ in WIDTH_GEN_BANDS:
                    d = sb["methods"][mname][bname]
                    tot_cnt = max(float(np.sum(d["cnt"])), 1.0)
                    ep = float(np.sum(d["sum_p"])) / tot_cnt
                    ec = float(np.sum(d["sum_c"])) / tot_cnt
                    sk = 1.0 - float(np.sum(d["sum_p"])) / max(float(np.sum(d["sum_c"])), 1e-12)
                    hr = float(np.mean(d["harm"]))
                    point_skills[(sname, w_m, mname, bname)] = {
                        "n_domains": w_entry["n_domains"],
                        "n_stations": w_entry["n_stations"],
                        "e_l1": ep,
                        "e_l1_1d": ec,
                        "skill": sk,
                        "harm_rate": hr,
                    }

    dt_rows: list[dict] = []
    for suite_res in (nh_res, wg_res):
        sname = suite_res["suite"]
        dt_s = suite_res["dt_s"]
        ctrl_mid = suite_res["ctrl_cov0_e_l1_mid"]
        ctrl_hi = suite_res["ctrl_cov0_e_l1_high"]
        for w_m in sorted(suite_res["by_w"]):
            for mname in method_names:
                for bname, _, _ in WIDTH_GEN_BANDS:
                    st = point_skills[(sname, w_m, mname, bname)]
                    if w_m in (50, 100, 250):
                        s_02 = point_skills[("narrow_horiz_p1", w_m, mname, bname)]["skill"]
                        s_01 = point_skills[("width_gen_p1", w_m, mname, bname)]["skill"]
                        delta_sk = round(s_02 - s_01, 4)
                    else:
                        delta_sk = float("nan")
                    dt_rows.append({
                        "suite": sname,
                        "dt_s": dt_s,
                        "width_m": w_m,
                        "n_domains": st["n_domains"],
                        "n_stations": st["n_stations"],
                        "method": mname,
                        "band": bname,
                        "e_l1": round(st["e_l1"], 4),
                        "e_l1_1d": round(st["e_l1_1d"], 4),
                        "skill": round(st["skill"], 4),
                        "harm_rate": round(st["harm_rate"], 4),
                        "ctrl_cov0_e_l1_mid": round(ctrl_mid, 4),
                        "ctrl_cov0_e_l1_high": round(ctrl_hi, 4),
                        "dt_offset_delta_skill": delta_sk,
                    })

    dt_cols = [
        "suite", "dt_s", "width_m", "n_domains", "n_stations", "method", "band",
        "e_l1", "e_l1_1d", "skill", "harm_rate",
        "ctrl_cov0_e_l1_mid", "ctrl_cov0_e_l1_high", "dt_offset_delta_skill",
    ]
    dt_meta = {
        "realization_semantics": (
            "narrow_horiz_p1 (master_lx_m=500 m, dt=0.02 s) and width_gen_p1 (master_lx_m=1500 m, dt=0.01 s) "
            "share identical macro-parameters (H, Vs1, Vs2, CoV, rH, rV) and rf_seed (7101-7106) across m0..m5 "
            "at matching widths {50, 100, 250} m, but differ in FFT random-field realizations because of master_lx_m; "
            "ctrl_cov0_w100m (CoV=0) is bit-identical in Vs(x, z) across both suites and directly isolates "
            "the Newmark dt=0.02 s vs dt=0.01 s high-band (2.5-10 Hz) numerical roll-off."
        ),
        "dt_offset_convention": "dt_offset_delta_skill = S(dt=0.02) - S(dt=0.01) at matching widths {50, 100, 250} m; NaN at {1000, 1500} m",
        "ctrl_cov0_verification": {
            "narrow_horiz_p1": {
                "file": nh_res["ctrl_name"],
                "dt_s": 0.02,
                "mid_e_l1": round(nh_res["ctrl_cov0_e_l1_mid"], 4),
                "high_e_l1": round(nh_res["ctrl_cov0_e_l1_high"], 4),
                "overall_e_l1": round(nh_res["ctrl_cov0_e_l1_overall"], 4),
            },
            "width_gen_p1": {
                "file": wg_res["ctrl_name"],
                "dt_s": 0.01,
                "mid_e_l1": round(wg_res["ctrl_cov0_e_l1_mid"], 4),
                "high_e_l1": round(wg_res["ctrl_cov0_e_l1_high"], 4),
                "overall_e_l1": round(wg_res["ctrl_cov0_e_l1_overall"], 4),
            },
        },
    }
    _write_csv_and_json(dt_rows, dt_cols, out_dir / "dt_offset_summary", meta=dt_meta)

    # Width-gen bootstrap CIs
    wg_ci_rows: list[dict] = []
    suite_buckets: list[tuple[dict, list[tuple[str, list[int]]]]] = [
        (
            wg_res,
            [
                ("50", [50]),
                ("100", [100]),
                ("250", [250]),
                ("1000", [1000]),
                ("1500", [1500]),
                ("W<500m", [50, 100, 250]),
                ("W>500m", [1000, 1500]),
            ],
        ),
        (
            nh_res,
            [
                ("50", [50]),
                ("100", [100]),
                ("250", [250]),
                ("W<500m", [50, 100, 250]),
            ],
        ),
    ]

    n_stations_by_bucket: dict[str, dict[str, int]] = {}
    for suite_res, buckets in suite_buckets:
        ds_name = suite_res["suite"]
        dt_s = suite_res["dt_s"]
        n_stations_by_bucket[ds_name] = {}
        for width_lbl, w_list in buckets:
            entries = [suite_res["by_w"][w] for w in w_list]
            sb = _build_station_band_stats(entries, freq, method_names)
            n_stations_by_bucket[ds_name][width_lbl] = sb["n_stations"]
            idx_st = np.arange(sb["n_stations"], dtype=np.float64)

            for unit_kind, unit_ids, n_units in (
                ("master_cluster", sb["master_ids"], sb["n_masters"]),
                ("domain_record", sb["sample_ids"], sb["n_domains"]),
            ):
                for mname in method_names:
                    for bname, _, _ in WIDTH_GEN_BANDS:
                        md = sb["methods"][mname][bname]
                        lsd = sb["methods"][PRIMARY_MODEL][bname]

                        def _el1(p_idx: np.ndarray, _sp=md["sum_p"], _cnt=md["cnt"]) -> float:
                            ii = p_idx.astype(int)
                            return float(np.sum(_sp[ii])) / max(float(np.sum(_cnt[ii])), 1.0)

                        def _skill(p_idx: np.ndarray, _sp=md["sum_p"], _sc=md["sum_c"]) -> float:
                            ii = p_idx.astype(int)
                            return 1.0 - float(np.sum(_sp[ii])) / max(float(np.sum(_sc[ii])), 1e-12)

                        def _diff_el1(p_idx: np.ndarray, _ap=lsd["sum_p"], _bp=md["sum_p"], _cnt=md["cnt"]) -> float:
                            ii = p_idx.astype(int)
                            den = max(float(np.sum(_cnt[ii])), 1.0)
                            return float(np.sum(_ap[ii])) / den - float(np.sum(_bp[ii])) / den

                        def _diff_skill(p_idx: np.ndarray, _ap=lsd["sum_p"], _bp=md["sum_p"], _sc=md["sum_c"]) -> float:
                            ii = p_idx.astype(int)
                            den = max(float(np.sum(_sc[ii])), 1e-12)
                            s_ls = 1.0 - float(np.sum(_ap[ii])) / den
                            s_m = 1.0 - float(np.sum(_bp[ii])) / den
                            return s_ls - s_m

                        for metric_name, stat_fn, diff_fn in (
                            ("e_l1", _el1, _diff_el1),
                            ("skill", _skill, _diff_skill),
                        ):
                            ci = _run_bootstrap(idx_st, unit_ids, unit_kind, stat_fn)
                            if mname == PRIMARY_MODEL:
                                d_pt, d_lo, d_hi = 0.0, 0.0, 0.0
                            else:
                                dci = _run_bootstrap(idx_st, unit_ids, unit_kind, diff_fn)
                                d_pt, d_lo, d_hi = dci["point"], dci["low"], dci["high"]
                            wg_ci_rows.append({
                                "dataset": ds_name,
                                "dt_s": dt_s,
                                "unit": unit_kind,
                                "n_units": n_units,
                                "width_m": width_lbl,
                                "method": mname,
                                "band": bname,
                                "metric": metric_name,
                                "point": round(ci["point"], 6),
                                "ci_low": round(ci["low"], 6),
                                "ci_high": round(ci["high"], 6),
                                "diff_vs_localscale_point": round(d_pt, 6),
                                "diff_ci_low": round(d_lo, 6),
                                "diff_ci_high": round(d_hi, 6),
                                "n_draw": N_DRAW,
                                "seed": SEED,
                            })

    wg_cols = [
        "dataset", "dt_s", "unit", "n_units", "width_m", "method", "band", "metric",
        "point", "ci_low", "ci_high",
        "diff_vs_localscale_point", "diff_ci_low", "diff_ci_high",
        "n_draw", "seed",
    ]
    _write_csv_and_json(
        wg_ci_rows,
        wg_cols,
        out_dir / "bootstrap_ci_width_gen",
        meta={
            "sign_convention": "diff_vs_localscale_point = metric(IID-LocalScale) - metric(method)",
            "unit_labeling": (
                "master_cluster resamples n_masters=6 independent site parameterizations (6^6 discrete cluster draws, "
                "all stations and widths of a drawn master kept together); domain_record resamples FE domain sample_ids "
                "(n_domains=6 per single width, 18 for W<500m, 12 for W>500m, keeping all interior stations of a drawn "
                "FE domain together per bootstrap_ci.py)."
            ),
            "n_stations_by_bucket": n_stations_by_bucket,
            "realization_semantics": dt_meta["realization_semantics"],
            "bootstrap": {"n_draw": N_DRAW, "seed": SEED, "alpha": ALPHA},
        },
    )

    return dt_rows, wg_ci_rows, dt_meta


def _write_report(
    out_dir: Path,
    eval_v3_path: Path,
    dt_rows: list[dict],
    dt_meta: dict,
    center_rows: list[dict],
    pairwise_rows: list[dict],
    hm_rows: list[dict],
    wg_ci_rows: list[dict],
) -> None:
    lines: list[str] = [
        "# Part 1 High-Band `dt` Offset Verification & Paired 95% Bootstrap CI Report",
        "",
        "## 1. `h4_iid_local_scale_r6k` Consistency Probes & `cache_t2` Evaluation (`eval_v3.json`)",
        "",
    ]
    if eval_v3_path.is_file():
        ev = json.loads(eval_v3_path.read_text())
        cp = ev.get("consistency_probes", {})
        iid_test = ev.get("splits_masked_fres", {}).get("iid:test", {})
        lines.extend([
            f"- `probe_homogeneous_max`: `{cp.get('probe_homogeneous_max')}` (expected `0.0`)",
            f"- `probe_cov0_max`: `{cp.get('probe_cov0_max')}` (expected `0.0`)",
            f"- `probe_mirror_max`: `{cp.get('probe_mirror_max')}` (expected `<= 1e-5`)",
            f"- `iid:test` (all 21 stations, masked $f \\le f_{{\\mathrm{{res}}}}$): `n_records={iid_test.get('n_records')}`, `harm_rate_overall={iid_test.get('harm_rate_overall')}`",
        ])
        for b in ("low", "mid", "high", "overall"):
            bd = iid_test.get("bands", {}).get(b, {})
            lines.append(
                f"  - `{b}`: `v3_log_l1={bd.get('v3_log_l1', float('nan')):.4f}`, "
                f"`col_log_l1={bd.get('col_log_l1', float('nan')):.4f}`, "
                f"`skill={bd.get('skill', float('nan')):.4f}`"
            )
    else:
        lines.append(f"- Warning: `{eval_v3_path}` not found when report was written.")

    lines.extend([
        "",
        "## 2. `dt = 0.02 s` (`narrow_horiz_p1`) vs. `dt = 0.01 s` (`width_gen_p1`) High-Band Offset",
        "",
        "### Realization Semantics & Sample Size Labeling",
        f"- {dt_meta['realization_semantics']}",
        "- **Cluster vs. Station Labeling**: Both suites have $n_{\\mathrm{masters}} = 6$ independent Sobol site parameterizations (`m0..m5`, seeds `7101–7106`), with $n_{\\mathrm{stations}} \\in \\{120, 270, 720, 2970, 4470\\}$ active interior stations (`5 m` edge margin excluded) at $W \\in \\{50, 100, 250, 1000, 1500\\}\\text{ m}$ respectively. Because $n_{\\mathrm{masters}} = 6$ yields $6^6$ discrete cluster draws, `bootstrap_ci_width_gen.{csv,json}` reports both `master_cluster` ($n_{\\mathrm{units}} = 6$) and `domain_record` ($n_{\\mathrm{units}} = n_{\\mathrm{domains}}$, resampling FE domains `sample_id` with all interior stations kept together per `bootstrap_ci.py`).",
        "",
        "### Bit-Identical `CoV = 0` Outcrop Control (`ctrl_cov0_w100m`, $W = 100\\text{ m}$)",
    ])
    c_nh = dt_meta["ctrl_cov0_verification"]["narrow_horiz_p1"]
    c_wg = dt_meta["ctrl_cov0_verification"]["width_gen_p1"]
    lines.extend([
        f"- `narrow_horiz_p1` (`dt = 0.02 s`): Mid FE-vs-1D $|\\varepsilon| = {c_nh['mid_e_l1']:.4f}$, **High FE-vs-1D $|\\varepsilon| = {c_nh['high_e_l1']:.4f}$**",
        f"- `width_gen_p1` (`dt = 0.01 s`): Mid FE-vs-1D $|\\varepsilon| = {c_wg['mid_e_l1']:.4f}$, **High FE-vs-1D $|\\varepsilon| = {c_wg['high_e_l1']:.4f}$**",
        "",
        "### Matching-Width (`50, 100, 250 m`) & Extrapolation (`1000, 1500 m`) Summary for `GSR-ResNO (IID-LocalScale)`",
        "",
        "| Suite | `dt` (s) | $W$ (m) | Band | $S$ | $\\mathcal{E}_{L_1}$ | $\\mathcal{E}_{L_1,1\\mathrm{D}}$ | $\\Delta S_{dt} = S(0.02)-S(0.01)$ |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ])
    for r in dt_rows:
        if r["method"] == PRIMARY_MODEL and r["band"] in ("mid", "high", "overall"):
            d_str = "NaN" if (isinstance(r["dt_offset_delta_skill"], float) and math.isnan(r["dt_offset_delta_skill"])) else f"{r['dt_offset_delta_skill']:+.4f}"
            lines.append(
                f"| `{r['suite']}` | {r['dt_s']:.2f} | {r['width_m']} | `{r['band']}` | {r['skill']:.4f} | {r['e_l1']:.4f} | {r['e_l1_1d']:.4f} | {d_str} |"
            )

    lines.extend([
        "",
        "## 3. Track 1 Center-Station Paired 95% Bootstrap CIs (`iid:test`, `N=720` records, `24` site clusters)",
        "",
        "| Unit | Model B | Band | $\\Delta S$ (`IID-LocalScale` $-$ B) | 95% CI | Win Rate |",
        "|---|---|---|---|---|---|",
    ])
    for r in pairwise_rows:
        if r["metric"] == "skill" and r["band"] in ("mid", "high", "overall"):
            lines.append(
                f"| `{r['unit']}` | `{r['model_b']}` | `{r['band']}` | {r['diff_point']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | {r['win_rate_point']:.3f} [{r['win_rate_ci_low']:.3f}, {r['win_rate_ci_high']:.3f}] |"
            )

    lines.extend([
        "",
        "## 4. Higher-Modes & $H^1_f$ 95% Bootstrap CIs (`iid:test`, `record` vs `site_cluster`)",
        "",
        "| Unit | Method | Mode | $S$ [95% CI] | $\\Delta S$ vs `LOGLO-POD (P128n128)` [95% CI] |",
        "|---|---|---|---|---|",
    ])
    for r in hm_rows:
        if r["metric"] == "skill" and r["comparison_baseline"] == "LOGLO-POD (P128n128)":
            lines.append(
                f"| `{r['unit']}` | `{r['method']}` | `{r['mode']}` | {r['point']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}] | {r['diff_vs_baseline_point']:+.4f} [{r['diff_ci_low']:+.4f}, {r['diff_ci_high']:+.4f}] |"
            )

    lines.extend([
        "",
        "## 5. Width Generalization 95% Bootstrap CIs (`width_gen_p1`, `dt = 0.01 s`)",
        "",
        "| Unit ($n_{\\mathrm{units}}$) | Width | Band | Method | $S$ [95% CI] | $\\Delta S$ (`LocalScale` $-$ Method) [95% CI] |",
        "|---|---|---|---|---|---|",
    ])
    for r in wg_ci_rows:
        if (
            r["dataset"] == "width_gen_p1"
            and r["metric"] == "skill"
            and r["band"] in ("mid", "high", "overall")
            and r["width_m"] in ("50", "100", "250", "1000", "1500", "W<500m", "W>500m")
            and r["method"] in ("GSR-ResNO (IID-LocalScale)", "GSR-ResNO (IID-500+pads)", "GSR-ResNO (S0+IID-500m)", "Pretell (active W)")
        ):
            lines.append(
                f"| `{r['unit']}` ({r['n_units']}) | `{r['width_m']}` | `{r['band']}` | `{r['method']}` | "
                f"{r['point']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}] | "
                f"{r['diff_vs_localscale_point']:+.4f} [{r['diff_ci_low']:+.4f}, {r['diff_ci_high']:+.4f}] |"
            )

    (out_dir / "part1_ci_report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=REPO / "data" / "vardomain" / "cache_t2")
    ap.add_argument("--h5-dir", type=Path, default=REPO / "data" / "gifno_h5")
    ap.add_argument(
        "--sop-npz",
        type=Path,
        default=REPO / "checkpoints" / "vardomain" / "v3_operator" / "sop_sdee_n100_dmult_v2" / "sop_synthetic_iid.npz",
    )
    ap.add_argument(
        "--frozen-p128",
        type=Path,
        default=VARDOMAIN_DIR / "analysis" / "frozen" / "center_iid.npz",
    )
    ap.add_argument("--nh-dir", type=Path, default=REPO / "data" / "vardomain" / "narrow_horiz_p1")
    ap.add_argument("--wg-dir", type=Path, default=REPO / "data" / "vardomain" / "width_gen_p1")
    ap.add_argument("--out-dir", type=Path, default=VARDOMAIN_DIR / "analysis" / "part1_ci")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--only-width-gen", action="store_true", help="Reuse existing Track 1 / Higher Modes JSONs and compute dt + width-gen + report")
    ap.add_argument("--force", action="store_true", help="Recompute all outputs even if CSV/JSON already exist")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = Cache(args.cache, include_troughs=True)
    freq = np.asarray(cache.freq, dtype=np.float64)

    models: list[tuple[str, torch.nn.Module]] = []
    for lbl, rel_ckpt in PART1_CKPTS:
        ckpt_p = REPO / rel_ckpt
        m, _ = load_v3_checkpoint(ckpt_p, device)
        models.append((lbl, m))

    t1_c_json = args.out_dir / "bootstrap_ci_track1_center.json"
    t1_p_json = args.out_dir / "bootstrap_ci_track1_pairwise.json"
    hm_json = args.out_dir / "bootstrap_ci_higher_modes.json"

    preds_center: dict[str, np.ndarray] | None = None
    if not args.force and (args.only_width_gen or (t1_c_json.is_file() and t1_p_json.is_file())):
        print("[M1] Reusing existing Track 1 center-station & pairwise CIs...", flush=True)
        center_rows = json.loads(t1_c_json.read_text())["rows"]
        pairwise_rows = json.loads(t1_p_json.read_text())["rows"]
    else:
        print("[M1] Computing Track 1 center-station & pairwise CIs...", flush=True)
        center_rows, pairwise_rows, preds_center = compute_track1_center_and_pairwise(
            models, cache, args.h5_dir, args.sop_npz, device, args.out_dir, batch_size=args.batch
        )

    if not args.force and (args.only_width_gen or hm_json.is_file()):
        print("[M1] Reusing existing Higher-Modes & H1_f CIs...", flush=True)
        hm_rows = json.loads(hm_json.read_text())["rows"]
    else:
        if preds_center is None:
            recs = [r for r in eval_records(cache, "test", families=("iid",), widths=(500,), positions=1) if r["kind"] == "run" and r["width"] == 500]
            sop = np.load(args.sop_npz)
            preds_center = {
                s: np.log(np.clip(np.asarray(sop[s], dtype=np.float64), 1e-6, None))
                for s in ("toro", "passeri", "pretell_500m", "dmult_3x", "dmult_6x")
            }
            preds_center.update(_predict_track1_center(models, cache, recs, freq, device, batch_size=args.batch))
        print("[M1] Computing Higher-Modes & H1_f CIs...", flush=True)
        hm_rows = compute_higher_modes_ci(
            preds_center, cache, args.h5_dir, args.sop_npz, args.frozen_p128, args.out_dir
        )

    print("[M1] Computing dt offset verification & width-gen CIs...", flush=True)
    dt_rows, wg_ci_rows, dt_meta = compute_dt_and_width_gen(
        models, args.nh_dir, args.wg_dir, freq, device, args.out_dir
    )

    eval_v3_path = REPO / "checkpoints" / "vardomain" / "v3_operator" / "h4_iid_local_scale_r6k" / "eval_v3.json"
    _write_report(args.out_dir, eval_v3_path, dt_rows, dt_meta, center_rows, pairwise_rows, hm_rows, wg_ci_rows)
    print(f"[M1] Wrote all Part 1 dt & CI artifacts to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
