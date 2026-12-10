#!/usr/bin/env python3
"""Extract exact complex TF_2D(omega) and Rayleigh TF_1D(omega) from raw H5 time histories.

Augments an existing ``data/vardomain/cache`` directory in place with:
- ``<campaign>/tf_complex.npy`` and ``<campaign>/tf1d_complex.npy`` (float32, shape ``(N, 21, F, 2)``)
  for fixed-strip campaigns (``iid``, ``ood_dipping``, ``ood_three_layer``), and/or
- ``tf_complex``, ``tf1d_complex``, ``f_res_hz``, ``tail_energy_ratio`` keys inside
  ``sections/<prefix>__<sample_id>.npz`` for manifold/basin sections.

Allows apples-to-apples head-to-head training of Option D1 (Frequency-Warped)
vs Option D2 (Complex Scattered TF) on identical Tier 1 splits without re-running OpenSees.

Examples:
    # Extract complex TFs for local IID & dipping H5s
    python -m v3.extract_complex_tfs --cache ../../data/vardomain/cache \\
        --campaign iid=../../data/gifno_screen/h5 \\
        --campaign ood_dipping=../../data/gifno_screen/ood_dipping/h5

    # Extract complex TFs for Box manifold150 H5s
    python -m v3.extract_complex_tfs --cache ../../data/vardomain/cache \\
        --sections-h5 "/mnt/box/GIG Lab - UC Berkeley/Projects/Neural Operator/data/vardomain/manifold150/h5"
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
CASE7A_DIR = VARDOMAIN_DIR.parents[1] / "experiments" / "case7a"
for p in (str(VARDOMAIN_DIR), str(CASE7A_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from labels import (  # noqa: E402
    LABEL_WINDOW_S,
    complex_tf_over_input,
    seiskit_input_acceleration,
    tail_energy_ratio,
)
from section_1d import RHO, outcrop_tf_rayleigh, rayleigh_coefficients  # noqa: E402

MOTION_T_SHIFT = 0.5
RAYLEIGH_F2_FALLBACK = 10.0

CAMPAIGN_DEFAULTS: dict[str, tuple[str, float]] = {
    "iid": ("velocity", 1.982620120048523),
    "ood_dipping": ("acceleration", 1.9776999950408936),
    "ood_three_layer": ("acceleration", 1.9776999950408936),
}


def extract_complex_from_h5(
    h5_path: Path,
    freq: np.ndarray,
    *,
    x_query_m: np.ndarray | None = None,
    rec_cols: np.ndarray | None = None,
    pad_m: float | None = None,
    scale: float = 1.9777,
    ricker_is: str | None = None,
    window_s: float = LABEL_WINDOW_S,
) -> dict[str, np.ndarray]:
    """Compute complex TF_2D(omega) and exact complex Rayleigh TF_1D(omega) from one H5 file."""
    import h5py
    import hdf5plugin  # noqa: F401
    from applied_damping import applied_zeta

    with h5py.File(h5_path, "r") as f:
        params = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in f["params"].attrs.items()}
        grid = dict(f["grid"].attrs)
        dx = float(grid.get("dx", 1.0))
        dz = float(grid.get("dz", 1.0))
        time = np.asarray(f["recorders/accel/time"][:], dtype=np.float64)
        vs = np.asarray(f["Vs_realization_2D"][:], dtype=np.float64)
        zeta = applied_zeta(f)
        eff_pad = float(params.get("pad_m") or 0.0) if pad_m is None else float(pad_m)

        if "recorders/accel/surface" in f:
            surface = f["recorders/accel/surface"]
            x_nodes = np.asarray(surface.attrs["x_m"], dtype=np.float64)
            if x_query_m is not None:
                targets = np.asarray(x_query_m, dtype=np.float64) + eff_pad
                nodes = np.array([int(np.argmin(np.abs(x_nodes - t))) for t in targets], dtype=np.int64)
            elif rec_cols is not None:
                targets = np.asarray(rec_cols, dtype=np.float64) * dx + eff_pad
                nodes = np.array([int(np.argmin(np.abs(x_nodes - t))) for t in targets], dtype=np.int64)
            else:
                nodes = np.arange(x_nodes.size, dtype=np.int64)
            acc = np.asarray(surface[:, nodes], dtype=np.float64)
            cols = np.minimum(np.round(x_nodes[nodes] / dx).astype(np.int64), vs.shape[1] - 1)
            default_ricker = "acceleration"
        elif "recorders/accel/data" in f:
            # Legacy IID / dipping / three-layer H5 layout: [base_0..N-1, surface_0..N-1].
            raw_data = np.asarray(f["recorders/accel/data"][:], dtype=np.float64)
            n_surf = raw_data.shape[1] // 2
            acc = raw_data[:, n_surf:]
            if rec_cols is not None:
                cols = np.minimum(np.asarray(rec_cols, dtype=np.int64) + int(round(eff_pad / dx)), vs.shape[1] - 1)
            else:
                cols = np.linspace(0, vs.shape[1] - 1, n_surf).round().astype(np.int64)
            default_ricker = "velocity"
        else:
            raise KeyError(f"{h5_path}: neither recorders/accel/surface nor recorders/accel/data found")

    dt = float(time[1] - time[0])
    motion_freq = float(grid.get("motion_freq", 3.0))
    eff_ricker = ricker_is if ricker_is is not None else str(params.get("ricker_is", default_ricker))
    input_acc = seiskit_input_acceleration(motion_freq, MOTION_T_SHIFT, time, eff_ricker)
    tf_c = complex_tf_over_input(acc, input_acc, dt, freq, scale=scale, window_s=window_s)

    f1 = float(params.get("damping_freq_first", 1.0))
    f2 = float(params.get("damping_freq_second", RAYLEIGH_F2_FALLBACK))
    tf1d_c = np.empty((cols.size, freq.size), dtype=np.complex64)
    f_res = np.empty(cols.size, dtype=np.float32)
    for j, col in enumerate(cols):
        a0, a1 = rayleigh_coefficients(zeta[:, col], f1, f2)
        tf1d_c[j] = outcrop_tf_rayleigh(freq, vs[:, col], a0, a1, dz=dz, rho=RHO).astype(np.complex64)
        f_res[j] = float(min(10.0, float(np.min(vs[:, col])) / (10.0 * dx)))

    return {
        "tf_complex": np.stack([tf_c.real, tf_c.imag], axis=-1).astype(np.float32),
        "tf1d_complex": np.stack([tf1d_c.real, tf1d_c.imag], axis=-1).astype(np.float32),
        "f_res_hz": f_res,
        "tail_energy_ratio": np.float32(tail_energy_ratio(acc)),
        "duration_s": np.float32(time[-1] - time[0]),
    }


def _campaign_worker(
    job: tuple[int, int],
    *,
    h5_dir: Path,
    freq: np.ndarray,
    rec_x: np.ndarray,
    scale: float,
    ricker_is: str,
) -> tuple[int, np.ndarray, np.ndarray]:
    i, ridx = job
    p = h5_dir / f"run_{ridx}.h5"
    res = extract_complex_from_h5(p, freq, rec_cols=rec_x, pad_m=500.0, scale=scale, ricker_is=ricker_is)
    return i, res["tf_complex"].astype(np.float16), res["tf1d_complex"].astype(np.float16)


def extract_campaign(
    cache_root: Path,
    name: str,
    h5_dir: Path,
    *,
    scale: float | None,
    ricker_is: str | None,
    workers: int,
    limit: int | None,
) -> None:
    camp_dir = cache_root / name
    freq = np.load(cache_root / "freq.npy").astype(np.float64)
    run_idx = np.load(camp_dir / "run_index.npy")
    rec_x = np.load(camp_dir / "rec_x.npy")
    def_ricker, def_scale = CAMPAIGN_DEFAULTS.get(name, ("acceleration", 1.9776999950408936))
    eff_ricker = def_ricker if ricker_is is None else ricker_is
    eff_scale = def_scale if scale is None else float(scale)

    n = run_idx.size if limit is None else min(int(limit), run_idx.size)
    tf_c_out = np.zeros((n, rec_x.size, freq.size, 2), dtype=np.float16)
    tf1d_c_out = np.zeros((n, rec_x.size, freq.size, 2), dtype=np.float16)

    jobs = [(i, int(run_idx[i])) for i in range(n)]
    work = partial(_campaign_worker, h5_dir=h5_dir, freq=freq, rec_x=rec_x, scale=eff_scale, ricker_is=eff_ricker)
    print(f"[{name}] starting {n} runs (ricker={eff_ricker}, scale={eff_scale:.5f}, workers={workers})", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, (i, tc, t1c) in enumerate(pool.map(work, jobs, chunksize=8), start=1):
            tf_c_out[i] = tc
            tf1d_c_out[i] = t1c
            if done % 500 == 0 or done == n:
                print(f"[{name}] extracted {done}/{n} complex TFs", flush=True)

    np.save(camp_dir / "tf_complex.npy", tf_c_out)
    np.save(camp_dir / "tf1d_complex.npy", tf1d_c_out)


def _section_worker(
    p: Path,
    *,
    h5_dir: Path,
    freq: np.ndarray,
    scale: float,
    skip_existing: bool,
) -> str:
    sid = p.stem.split("__")[-1]
    h5_path = h5_dir / f"{sid}.h5"
    if not h5_path.is_file():
        return f"missing:{sid}"
    blob = dict(np.load(p, allow_pickle=True))
    if skip_existing and "tf_complex" in blob and "tf1d_complex" in blob:
        return f"skip:{sid}"
    res = extract_complex_from_h5(h5_path, freq, x_query_m=blob["x_m"], pad_m=None, scale=scale, ricker_is="acceleration")
    blob.update(res)
    tmp = p.with_name(f".{p.stem}.tmp.npz")
    np.savez(tmp, **blob)
    tmp.replace(p)
    return f"ok:{sid}"


def extract_sections(
    cache_root: Path,
    h5_dir: Path,
    *,
    scale: float,
    workers: int,
    limit: int | None,
    skip_existing: bool = True,
) -> None:
    freq = np.load(cache_root / "freq.npy").astype(np.float64)
    sec_files = sorted((cache_root / "sections").glob("*.npz"))
    if limit is not None:
        sec_files = sec_files[: int(limit)]
    work = partial(_section_worker, h5_dir=h5_dir, freq=freq, scale=scale, skip_existing=skip_existing)
    ok = skip = miss = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, status in enumerate(pool.map(work, sec_files, chunksize=2), start=1):
            if status.startswith("ok:"):
                ok += 1
            elif status.startswith("skip:"):
                skip += 1
            else:
                miss += 1
            if done % 25 == 0 or done == len(sec_files):
                print(f"[sections] {done}/{len(sec_files)} (ok={ok}, skip={skip}, missing={miss})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--campaign", action="append", default=[], help="name=/path/to/h5_dir")
    ap.add_argument("--sections-h5", type=Path, default=None)
    ap.add_argument("--scale", type=float, default=None, help="Override calibrated input scale c (default: per-campaign)")
    ap.add_argument("--ricker-is", type=str, default=None, help="Override ricker_is ('velocity' or 'acceleration')")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="Optional cap for fast smoke tests")
    ap.add_argument("--overwrite", action="store_true", help="Re-extract section files that already hold tf_complex")
    args = ap.parse_args()

    for spec in args.campaign:
        name, path_s = spec.split("=", 1)
        extract_campaign(
            args.cache, name, Path(path_s),
            scale=args.scale, ricker_is=args.ricker_is, workers=args.workers, limit=args.limit,
        )
    if args.sections_h5 is not None:
        sec_scale = 1.9776999950408936 if args.scale is None else float(args.scale)
        extract_sections(
            args.cache, args.sections_h5,
            scale=sec_scale, workers=args.workers, limit=args.limit, skip_existing=not args.overwrite,
        )


if __name__ == "__main__":
    main()
