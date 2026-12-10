#!/usr/bin/env python3
"""Original-paper-faithful State-of-Practice (SoP) 1D transfer-function baselines.

Implements Toro (1995/2022 full model), Passeri (2019/2020 full TTS model),
and Pretell (2022/2023 spatial 1D averaging) on the exact same elastic half-space
outcrop + Q(Vs) Rayleigh damping physics (``outcrop_tf_rayleigh``) as 2D OpenSees.

Regime separation:
  - Synthetic splits (``iid:test``, ``ood_dipping:test``): center station (idx 10)
    using each record's known 2-layer base case (vs_1, H, vs_2, CoV) for Toro/Passeri
    (N_SEEDS=100) and the 500 m interior variability strip (200 columns) for Pretell.
  - Real zero-shot cross-sections (``ti``, ``nice_pey_100s``, ``nice``): full surface
    array with each station's true multi-layer V_s(x_i, z) preserved (no 2-layer
    collapse), original-paper default randomization parameters for Toro (SPID
    depth-dependent sigma_ln_vs, NHPP layer thicknesses, bedrock depth) and Passeri
    (TTS sigma_ln_tts=0.02, NHPP, joint bedrock depth-Vs rho=0.508, N_SEEDS=100),
    and Pretell window-width sensitivity sweep (W in {200, 500, 1000} m, 200 columns).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
REPO = VARDOMAIN_DIR.parents[1]
CASE7A_DIR = REPO / "experiments" / "case7a"
SEISKIT_ROOT = Path(os.environ.get("SEISKIT_ROOT", str(Path.home() / "seiskit")))

for _p in (str(VARDOMAIN_DIR), str(CASE7A_DIR), str(SEISKIT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from case7_crops import qvs_xi  # noqa: E402
from section_1d import RHO, outcrop_tf_rayleigh, rayleigh_coefficients  # noqa: E402
from seiskit.profile_randomization import (  # noqa: E402
    ProfileRandomizationConfig,
    generate_tts_randomized_profile_full,
    generate_vs_randomized_profile_full,
)
from v3.eval_expanded_suite import konno_ohmachi_matrix  # noqa: E402
from v3.eval_v3 import BANDS, _pearson  # noqa: E402
from v3.physics_invariants import resolved_frequency_mask  # noqa: E402

N_SEEDS_DEFAULT = 100
PRETELL_N_SAMPLES = 200
PRETELL_WINDOWS_M = (200.0, 500.0, 1000.0)
DMULT_FACTORS: tuple[tuple[str, float], ...] = (("dmult_3x", 3.0), ("dmult_6x", 6.0))
CENTER_STATION = 10


def _geomean(stack: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(stack, dtype=np.float64), 1e-12, None)
    return np.exp(np.mean(np.log(clipped), axis=0))


def _eval_column_outcrop_tf(
    freq: np.ndarray,
    vs_col: np.ndarray,
    *,
    rock_vs_cut: float,
    f1: float,
    f2: float,
    dz: float = 1.0,
) -> np.ndarray:
    vs = np.asarray(vs_col, dtype=np.float64).ravel()
    rock = vs >= float(rock_vs_cut)
    if np.all(rock):
        # Homogeneous rock half-space outcrop has |TF| == 1.0 identically
        return np.ones(freq.size, dtype=np.float64)
    if not np.any(rock):
        # Append a rock sample solely to satisfy qvs_xi's soil+rock check
        vs_tmp = np.append(vs, float(rock_vs_cut))
        rock_tmp = np.append(rock, True)
        xi_soil, xi_rock = qvs_xi(vs_tmp, rock_tmp)
    else:
        xi_soil, xi_rock = qvs_xi(vs, rock)
    zeta = np.where(rock, xi_rock, xi_soil).astype(np.float64)
    a0, a1 = rayleigh_coefficients(zeta, float(f1), float(f2))
    tf_c = outcrop_tf_rayleigh(freq, vs, a0, a1, dz=float(dz), rho=RHO)
    return np.abs(tf_c).astype(np.float64)


def run_toro_or_passeri_station(
    *,
    kind: str,
    freq: np.ndarray,
    vs_base_soil: np.ndarray | None,
    vs_mean: float,
    thickness: float,
    vs_bedrock: float,
    rock_vs_cut: float,
    f1: float,
    f2: float,
    dz: float = 1.0,
    n_seeds: int = N_SEEDS_DEFAULT,
    cov: float | None = None,
    bedrock_thickness: float = 10.0,
    randomize_bedrock_depth: bool = False,
    vary_bedrock_vs: bool = False,
) -> np.ndarray:
    """Geometric-mean outcrop |TF(f)| over ``n_seeds`` Toro or Passeri profiles.

    If ``vs_base_soil`` is given (real multi-layer station), preserves the true
    multi-layer median V_s(z) while randomizing NHPP layer thicknesses. By default
    bedrock depth H and bedrock Vs are frozen to the known profile
    (``randomize_bedrock_depth=False, vary_bedrock_vs=False``) so 1D SoP
    randomization is not artificially penalized on sites with known stratigraphy.
    """
    if thickness <= max(dz, 1.0):
        # Rock outcrop station (no soil cover): return 1D rock column directly
        col = (
            np.asarray(vs_base_soil, dtype=np.float64)
            if vs_base_soil is not None and len(vs_base_soil) > 0
            else np.full(max(2, int(round(bedrock_thickness / dz))), float(vs_bedrock))
        )
        return _eval_column_outcrop_tf(freq, col, rock_vs_cut=rock_vs_cut, f1=f1, f2=f2, dz=dz)

    cfg_kwargs: dict = dict(
        vs_mean=float(vs_mean),
        thickness=float(thickness),
        dz=float(dz),
        vs_bedrock=float(vs_bedrock),
        bedrock_thickness=float(bedrock_thickness),
        use_full_model=True,
        randomize_layer_thickness=True,
        randomize_bedrock_depth=bool(randomize_bedrock_depth),
        vary_bedrock_vs=bool(vary_bedrock_vs),
    )
    if cov is not None:
        sig = float(np.sqrt(np.log(1.0 + max(float(cov), 1e-6) ** 2)))
        cfg_kwargs["cov"] = float(cov)
        cfg_kwargs["sigma_ln_vs"] = sig
        cfg_kwargs["sigma_ln_vs_surface"] = sig

    cfg = ProfileRandomizationConfig(**cfg_kwargs)
    gen = (
        generate_vs_randomized_profile_full
        if kind == "toro"
        else generate_tts_randomized_profile_full
    )
    rows = []
    for seed in range(1, int(n_seeds) + 1):
        rng = np.random.default_rng(seed)
        prof = gen(cfg, rng, vs_base=vs_base_soil)
        tf = _eval_column_outcrop_tf(
            freq,
            prof.vs_depth,
            rock_vs_cut=rock_vs_cut,
            f1=f1,
            f2=f2,
            dz=dz,
        )
        rows.append(tf)
    return _geomean(np.vstack(rows))


def run_dmult_station(
    *,
    freq: np.ndarray,
    vs_col: np.ndarray,
    rock_vs_cut: float,
    f1: float,
    f2: float,
    dz: float = 1.0,
    multiplier: float = 3.0,
) -> np.ndarray:
    """Tao & Rathje (2019) D_mult 1D outcrop |TF(f)| with soil damping scaled by a single factor."""
    vs = np.asarray(vs_col, dtype=np.float64).ravel()
    rock = vs >= float(rock_vs_cut)
    if np.all(rock):
        return np.ones(freq.size, dtype=np.float64)
    if not np.any(rock):
        vs_tmp = np.append(vs, float(rock_vs_cut))
        rock_tmp = np.append(rock, True)
        xi_soil, xi_rock = qvs_xi(vs_tmp, rock_tmp)
    else:
        xi_soil, xi_rock = qvs_xi(vs, rock)

    zeta = np.where(rock, xi_rock, xi_soil * float(multiplier)).astype(np.float64)
    a0, a1 = rayleigh_coefficients(zeta, float(f1), float(f2))
    tf_c = outcrop_tf_rayleigh(freq, vs, a0, a1, dz=float(dz), rho=RHO)
    return np.abs(tf_c).astype(np.float64)


def run_pretell_window_station(
    *,
    freq: np.ndarray,
    vs_2d: np.ndarray,
    x_m: float,
    window_m: float,
    rock_vs_cut: float,
    f1: float,
    f2: float,
    n_samples: int = PRETELL_N_SAMPLES,
    dz: float = 1.0,
) -> np.ndarray:
    """Pretell geometric-mean 1D outcrop |TF(f)| over ``n_samples`` columns in [x - W/2, x + W/2]."""
    nx = vs_2d.shape[1]
    if window_m <= 0.0 or n_samples <= 1:
        col_idx = int(np.clip(round(x_m), 0, nx - 1))
        return _eval_column_outcrop_tf(freq, vs_2d[:, col_idx], rock_vs_cut=rock_vs_cut, f1=f1, f2=f2, dz=dz)

    xs = np.linspace(float(x_m) - 0.5 * float(window_m), float(x_m) + 0.5 * float(window_m), int(n_samples))
    cols = np.clip(np.round(xs).astype(np.int64), 0, nx - 1)
    # Deduplicate columns with multiplicity weights for speed while preserving exact weighting
    uniq, counts = np.unique(cols, return_counts=True)
    log_sum = np.zeros(freq.size, dtype=np.float64)
    total = float(np.sum(counts))
    for col_idx, cnt in zip(uniq, counts):
        tf = _eval_column_outcrop_tf(freq, vs_2d[:, int(col_idx)], rock_vs_cut=rock_vs_cut, f1=f1, f2=f2, dz=dz)
        log_sum += float(cnt) * np.log(np.clip(tf, 1e-12, None))
    return np.exp(log_sum / total)


def score_tf_predictions(
    tf_pred: np.ndarray,
    tf_true: np.ndarray,
    tf_col: np.ndarray,
    freq: np.ndarray,
    f_mask: np.ndarray | None = None,
) -> dict:
    """Compute TF-only SDEE metrics: raw, KO20, KO40 log-L1, skill vs 1D col, Pearson r."""
    lp = np.log(np.clip(tf_pred, 1e-6, None))
    lt = np.log(np.clip(tf_true, 1e-6, None))
    lc = np.log(np.clip(tf_col, 1e-6, None))

    if f_mask is None:
        f_mask = np.ones_like(lt, dtype=bool)
    else:
        f_mask = np.broadcast_to(np.asarray(f_mask, dtype=bool), lt.shape)

    def _band_stats(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> dict:
        out = {}
        for bname, lo, hi in BANDS:
            bm = ((freq >= lo) & (freq <= hi))[None, :] & f_mask if a.ndim == 2 else ((freq >= lo) & (freq <= hi)) & f_mask
            if not np.any(bm):
                continue
            pred_l1 = float(np.mean(np.abs(a[bm] - b[bm])))
            col_l1 = float(np.mean(np.abs(c[bm] - b[bm])))
            skill = float(1.0 - pred_l1 / max(col_l1, 1e-12))
            r = _pearson(np.exp(a[bm]), np.exp(b[bm]))
            out[bname] = {"pred_l1": pred_l1, "col_l1": col_l1, "skill": skill, "pearson": r}
        return out

    W20 = konno_ohmachi_matrix(freq, b=20.0)
    W40 = konno_ohmachi_matrix(freq, b=40.0)
    lp20, lt20, lc20 = lp @ W20.T, lt @ W20.T, lc @ W20.T
    lp40, lt40, lc40 = lp @ W40.T, lt @ W40.T, lc @ W40.T

    return {
        "bands": _band_stats(lp, lt, lc),
        "ko20": _band_stats(lp20, lt20, lc20),
        "ko40": _band_stats(lp40, lt40, lc40),
    }


def _external_station_worker(task: dict) -> dict:
    i = task["i"]
    freq = task["freq"]
    vs_col = task["vs_col"]
    rock_vs_cut = task["rock_vs_cut"]
    f1, f2 = task["f1"], task["f2"]
    n_seeds = task["n_seeds"]

    rock_idx = np.flatnonzero(vs_col >= rock_vs_cut)
    soil_nz = int(rock_idx[0]) if rock_idx.size > 0 else int(vs_col.size)
    vs_soil = vs_col[:soil_nz] if soil_nz > 0 else np.empty(0, dtype=np.float64)
    vs_rock = float(np.median(vs_col[rock_idx])) if rock_idx.size > 0 else float(rock_vs_cut)
    vs_mean = float(1.0 / np.mean(1.0 / np.maximum(vs_soil, 1.0))) if vs_soil.size > 0 else vs_rock
    thickness = float(soil_nz)  # dz = 1.0 m

    tf_toro = run_toro_or_passeri_station(
        kind="toro",
        freq=freq,
        vs_base_soil=vs_soil,
        vs_mean=vs_mean,
        thickness=thickness,
        vs_bedrock=vs_rock,
        rock_vs_cut=rock_vs_cut,
        f1=f1,
        f2=f2,
        dz=1.0,
        n_seeds=n_seeds,
        cov=None,
    )
    tf_passeri = run_toro_or_passeri_station(
        kind="passeri",
        freq=freq,
        vs_base_soil=vs_soil,
        vs_mean=vs_mean,
        thickness=thickness,
        vs_bedrock=vs_rock,
        rock_vs_cut=rock_vs_cut,
        f1=f1,
        f2=f2,
        dz=1.0,
        n_seeds=n_seeds,
        cov=None,
    )
    dmult_res = {
        k: run_dmult_station(
            freq=freq,
            vs_col=vs_col,
            rock_vs_cut=rock_vs_cut,
            f1=f1,
            f2=f2,
            dz=1.0,
            multiplier=mult,
        ).astype(np.float32)
        for k, mult in DMULT_FACTORS
    }
    return {
        "i": i,
        "toro": tf_toro.astype(np.float32),
        "passeri": tf_passeri.astype(np.float32),
        **dmult_res,
    }


def _precompute_col_worker(args: tuple) -> tuple[int, np.ndarray]:
    col_idx, freq, vs_col, rock_vs_cut, f1, f2, dz = args
    tf = _eval_column_outcrop_tf(freq, vs_col, rock_vs_cut=rock_vs_cut, f1=f1, f2=f2, dz=dz)
    return int(col_idx), np.log(np.clip(tf, 1e-12, None)).astype(np.float32)


def evaluate_external_basin(
    name: str,
    grid_path: Path,
    score_npz_path: Path,
    score_json_path: Path,
    rock_vs_cut: float,
    out_dir: Path,
    *,
    n_seeds: int = N_SEEDS_DEFAULT,
    windows_m: tuple[float, ...] = PRETELL_WINDOWS_M,
    workers: int = 8,
) -> dict:
    cache_npz = out_dir / f"sop_external_{name}.npz"
    if cache_npz.is_file():
        print(f"[SoP external:{name}] reusing cached {cache_npz.name}", flush=True)
        blob = np.load(cache_npz)
        freq_c = np.asarray(blob["freq"], dtype=np.float64)
        tf_true_c = np.asarray(blob["tf_true"], dtype=np.float64)
        tf_col_c = np.asarray(blob["tf_col"], dtype=np.float64)
        summary: dict[str, dict] = {
            "n_stations": int(blob["x_m"].size),
            "n_seeds": int(n_seeds),
            "toro": score_tf_predictions(blob["toro"], tf_true_c, tf_col_c, freq_c),
            "passeri": score_tf_predictions(blob["passeri"], tf_true_c, tf_col_c, freq_c),
        }
        for w in windows_m:
            k = f"pretell_{int(w)}m"
            if k in blob:
                summary[k] = score_tf_predictions(blob[k], tf_true_c, tf_col_c, freq_c)
        return summary

    grid = np.load(grid_path)
    vs_2d = np.asarray(grid["vs"], dtype=np.float64)
    meta = json.loads(score_json_path.read_text())
    f1, f2 = float(meta["f1_hz"]), float(meta["f2_hz"])
    sc = np.load(score_npz_path)
    freq = np.asarray(sc["freq"], dtype=np.float64)
    x_m = np.asarray(sc["x_m"], dtype=np.float64)
    tf_true = np.asarray(sc["tf_opensees"], dtype=np.float64)
    g_true = np.asarray(sc["g_true"], dtype=np.float64)
    tf_col = np.exp(np.log(np.maximum(tf_true, 1e-6)) - g_true)

    n_st = x_m.size
    nx = vs_2d.shape[1]
    print(f"[SoP external:{name}] n_stations={n_st}, nx={nx}, n_seeds={n_seeds} ...", flush=True)

    # 1. Precompute unique columns needed by Pretell across all windows in parallel
    needed_cols: set[int] = set()
    window_col_lists: dict[str, list[np.ndarray]] = {}
    for w in windows_m:
        per_st = []
        for xi in x_m:
            xs = np.linspace(float(xi) - 0.5 * float(w), float(xi) + 0.5 * float(w), PRETELL_N_SAMPLES)
            cols = np.clip(np.round(xs).astype(np.int64), 0, nx - 1)
            per_st.append(cols)
            needed_cols.update(int(c) for c in np.unique(cols))
        window_col_lists[f"pretell_{int(w)}m"] = per_st

    col_tasks = [(c, freq, vs_2d[:, c].copy(), rock_vs_cut, f1, f2, 1.0) for c in sorted(needed_cols)]
    log_tf_by_col: dict[int, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for col_idx, ltf in ex.map(_precompute_col_worker, col_tasks, chunksize=16):
            log_tf_by_col[col_idx] = ltf

    pretell_tfs: dict[str, np.ndarray] = {}
    for k, per_st in window_col_lists.items():
        arr = np.empty((n_st, freq.size), dtype=np.float32)
        for i, cols in enumerate(per_st):
            uniq, counts = np.unique(cols, return_counts=True)
            acc = np.zeros(freq.size, dtype=np.float64)
            for c, cnt in zip(uniq, counts):
                acc += float(cnt) * log_tf_by_col[int(c)]
            arr[i] = np.exp(acc / float(cols.size)).astype(np.float32)
        pretell_tfs[k] = arr
    print(f"  [{name}] Pretell (200/500/1000m) done ({len(needed_cols)} unique cols).", flush=True)

    # 2. Toro, Passeri & Dmult across all stations (parallelized)
    toro_tf = np.empty((n_st, freq.size), dtype=np.float32)
    passeri_tf = np.empty((n_st, freq.size), dtype=np.float32)
    dmult_tfs = {k: np.empty((n_st, freq.size), dtype=np.float32) for k, _ in DMULT_FACTORS}
    tasks = []
    for i, xi in enumerate(x_m):
        col_idx = int(np.clip(round(float(xi)), 0, nx - 1))
        tasks.append({
            "i": i,
            "freq": freq,
            "vs_col": vs_2d[:, col_idx].copy(),
            "rock_vs_cut": rock_vs_cut,
            "f1": f1,
            "f2": f2,
            "n_seeds": n_seeds,
        })
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_external_station_worker, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            toro_tf[res["i"]] = res["toro"]
            passeri_tf[res["i"]] = res["passeri"]
            for k, _ in DMULT_FACTORS:
                dmult_tfs[k][res["i"]] = res[k]
            done += 1
            if done % 25 == 0 or done == n_st:
                print(f"  [{name}] Toro+Passeri+Dmult {done}/{n_st} stations", flush=True)

    cache_npz = out_dir / f"sop_external_{name}.npz"
    np.savez_compressed(
        cache_npz,
        freq=freq,
        x_m=x_m,
        tf_true=tf_true.astype(np.float32),
        tf_col=tf_col.astype(np.float32),
        toro=toro_tf,
        passeri=passeri_tf,
        **dmult_tfs,
        **pretell_tfs,
    )

    summary: dict[str, dict] = {
        "n_stations": int(n_st),
        "n_seeds": int(n_seeds),
        "toro": score_tf_predictions(toro_tf, tf_true, tf_col, freq),
        "passeri": score_tf_predictions(passeri_tf, tf_true, tf_col, freq),
    }
    for k, arr in dmult_tfs.items():
        summary[k] = score_tf_predictions(arr, tf_true, tf_col, freq)
    for k, arr in pretell_tfs.items():
        summary[k] = score_tf_predictions(arr, tf_true, tf_col, freq)
    return summary


def _synthetic_run_worker(task: dict) -> dict:
    run = task["run"]
    freq = task["freq"]
    vs_2d = task["vs_2d"]
    vs1, H, cov, vs2 = task["vs1"], task["H"], task["cov"], task["vs2"]
    f1, f2 = task["f1"], task["f2"]
    n_seeds = task["n_seeds"]
    rock_vs_cut = min(float(vs2) * 0.95, 760.0)

    # Full Toro & Passeri from base case (vs1, H, vs2, cov) at center station
    tf_toro = run_toro_or_passeri_station(
        kind="toro",
        freq=freq,
        vs_base_soil=None,
        vs_mean=vs1,
        thickness=H,
        vs_bedrock=vs2,
        rock_vs_cut=rock_vs_cut,
        f1=f1,
        f2=f2,
        dz=1.0,
        n_seeds=n_seeds,
        cov=cov,
    )
    tf_passeri = run_toro_or_passeri_station(
        kind="passeri",
        freq=freq,
        vs_base_soil=None,
        vs_mean=vs1,
        thickness=H,
        vs_bedrock=vs2,
        rock_vs_cut=rock_vs_cut,
        f1=f1,
        f2=f2,
        dz=1.0,
        n_seeds=n_seeds,
        cov=cov,
    )
    # Pretell across the 500 m interior variability strip centered on station 10
    x_center = 0.5 * (vs_2d.shape[1] - 1)
    tf_pretell = run_pretell_window_station(
        freq=freq,
        vs_2d=vs_2d,
        x_m=x_center,
        window_m=500.0,
        rock_vs_cut=rock_vs_cut,
        f1=f1,
        f2=f2,
        n_samples=PRETELL_N_SAMPLES,
        dz=1.0,
    )
    # Dmult (Tao & Rathje 2019) on the nominal (Vs1, H, Vs2) 2-layer column (NOT realized vs_2d)
    vs_nom = np.full(vs_2d.shape[0], float(vs2), dtype=np.float64)
    soil_n = max(1, min(int(round(float(H))), vs_2d.shape[0] - 1))
    vs_nom[:soil_n] = float(vs1)
    dmult_res = {
        k: run_dmult_station(
            freq=freq,
            vs_col=vs_nom,
            rock_vs_cut=rock_vs_cut,
            f1=f1,
            f2=f2,
            dz=1.0,
            multiplier=mult,
        ).astype(np.float32)
        for k, mult in DMULT_FACTORS
    }
    return {
        "idx": task["idx"],
        "run": run,
        "toro": tf_toro.astype(np.float32),
        "passeri": tf_passeri.astype(np.float32),
        "pretell_500m": tf_pretell.astype(np.float32),
        **dmult_res,
    }


def evaluate_synthetic_split(
    family: str,
    cache_dir: Path,
    h5_dir: Path,
    out_dir: Path,
    *,
    n_seeds: int = N_SEEDS_DEFAULT,
    workers: int = 8,
    max_runs: int | None = None,
) -> dict:
    fam_dir = cache_dir / family
    split = np.load(fam_dir / "split.npy")
    runs = np.flatnonzero(np.asarray(split).astype(str) == "test").astype(np.int64)
    if max_runs is not None and runs.size > max_runs:
        rng = np.random.default_rng(0)
        runs = np.sort(rng.choice(runs, size=max_runs, replace=False))

    freq = np.asarray(np.load(cache_dir / "freq.npy"), dtype=np.float64)
    log_tf = np.asarray(np.load(fam_dir / "log_tf.npy", mmap_mode="r")[runs, CENTER_STATION], dtype=np.float64)
    log_col = np.asarray(np.load(fam_dir / "log_tf1d.npy", mmap_mode="r")[runs, CENTER_STATION], dtype=np.float64)
    f1_arr = np.asarray(np.load(fam_dir / "rayleigh_f1.npy")[runs], dtype=np.float64)
    f2_arr = np.asarray(np.load(fam_dir / "rayleigh_f2.npy")[runs], dtype=np.float64)
    vs_all = np.load(fam_dir / "vs.npy", mmap_mode="r")

    tf_true = np.exp(log_tf)
    tf_col = np.exp(log_col)

    print(f"[SoP synthetic:{family}:test] n_runs={runs.size}, n_seeds={n_seeds} ...", flush=True)
    tasks = []
    f_masks = np.ones((runs.size, freq.size), dtype=bool)
    for idx, run in enumerate(runs):
        h5_path = h5_dir / f"run_{int(run)}.h5"
        with h5py.File(h5_path, "r") as h:
            p = h["params"].attrs
            H = float(p["H_discretized"] if "H_discretized" in p else p["H"])
            vs1 = float(p["Vs1"])
            vs2 = float(p["Vs2"])
            cov = float(p["CoV"])
        vs_2d = np.asarray(vs_all[int(run)], dtype=np.float64)
        c_col = vs_2d.shape[1] // 2
        f_res = min(10.0, float(np.min(vs_2d[:, c_col])) / 10.0)
        f_masks[idx] = freq <= f_res
        tasks.append({
            "idx": idx,
            "run": int(run),
            "freq": freq,
            "vs_2d": vs_2d,
            "vs1": vs1,
            "H": H,
            "cov": cov,
            "vs2": vs2,
            "f1": float(f1_arr[idx]),
            "f2": float(f2_arr[idx]),
            "n_seeds": n_seeds,
        })

    toro_tf = np.empty((runs.size, freq.size), dtype=np.float32)
    passeri_tf = np.empty((runs.size, freq.size), dtype=np.float32)
    pretell_tf = np.empty((runs.size, freq.size), dtype=np.float32)
    dmult_tfs = {k: np.empty((runs.size, freq.size), dtype=np.float32) for k, _ in DMULT_FACTORS}
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_synthetic_run_worker, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            toro_tf[res["idx"]] = res["toro"]
            passeri_tf[res["idx"]] = res["passeri"]
            pretell_tf[res["idx"]] = res["pretell_500m"]
            for k, _ in DMULT_FACTORS:
                dmult_tfs[k][res["idx"]] = res[k]
            done += 1
            if done % 100 == 0 or done == runs.size:
                print(f"  [{family}] {done}/{runs.size}", flush=True)

    np.savez_compressed(
        out_dir / f"sop_synthetic_{family}.npz",
        runs=runs,
        freq=freq,
        tf_true=tf_true.astype(np.float32),
        tf_col=tf_col.astype(np.float32),
        toro=toro_tf,
        passeri=passeri_tf,
        pretell_500m=pretell_tf,
        **dmult_tfs,
        f_mask=f_masks,
    )
    out_summary = {
        "n_runs": int(runs.size),
        "n_seeds": int(n_seeds),
        "toro": score_tf_predictions(toro_tf, tf_true, tf_col, freq, f_mask=f_masks),
        "passeri": score_tf_predictions(passeri_tf, tf_true, tf_col, freq, f_mask=f_masks),
        "pretell_500m": score_tf_predictions(pretell_tf, tf_true, tf_col, freq, f_mask=f_masks),
    }
    for k, arr in dmult_tfs.items():
        out_summary[k] = score_tf_predictions(arr, tf_true, tf_col, freq, f_mask=f_masks)
    return out_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=REPO / "data" / "vardomain" / "cache_t2")
    ap.add_argument("--n-seeds", type=int, default=N_SEEDS_DEFAULT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-synthetic", action="store_true")
    ap.add_argument("--max-synthetic-runs", type=int, default=None)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results: dict = {"n_seeds": args.n_seeds, "external": {}, "synthetic": {}}

    ext_root = VARDOMAIN_DIR / "external" / "grids"
    ext_specs = (
        ("ti", ext_root / "ti_center_vs.npz", ext_root / "ti_run" / "score.npz", ext_root / "ti_run" / "score.json", 760.0),
        ("nice_pey_100s", ext_root / "nice_pey" / "section_1500.npz", ext_root / "nice_pey" / "run_100s" / "score.npz", ext_root / "nice_pey" / "run_100s" / "score.json", 999.0),
        ("nice", ext_root / "nice_vs.npz", ext_root / "nice_run" / "nice_score.npz", ext_root / "nice_run" / "nice_score.json", 1399.0),
    )
    for name, gp, sp, jp, cut in ext_specs:
        if gp.is_file() and sp.is_file() and jp.is_file():
            results["external"][name] = evaluate_external_basin(
                name, gp, sp, jp, cut, args.out_dir, n_seeds=args.n_seeds, workers=args.workers
            )

    if not args.skip_synthetic:
        syn_specs = (
            ("iid", REPO / "data" / "gifno_screen" / "h5"),
            ("ood_dipping", REPO / "data" / "gifno_screen" / "ood_dipping" / "h5"),
        )
        for fam, h5_dir in syn_specs:
            if (args.cache / fam / "split.npy").is_file() and h5_dir.is_dir():
                results["synthetic"][fam] = evaluate_synthetic_split(
                    fam, args.cache, h5_dir, args.out_dir, n_seeds=args.n_seeds, workers=args.workers, max_runs=args.max_synthetic_runs
                )

    out_json = args.out_dir / "sop_sdee_summary.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
