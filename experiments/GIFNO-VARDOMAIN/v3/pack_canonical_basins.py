#!/usr/bin/env python3
"""Pack completed canonical simplified basin H5 runs into dense 5 m cache sections.

Produces ``canon__<sample_id>.npz`` files matching the exact ``build_manifold``
schema consumed by ``data.Cache`` (``vs``, ``zeta``, ``x_m``, ``log_tf``,
``log_tf1d``, ``split``, ``f1_hz``, ``f2_hz``, ``stratum``, ``group_id``,
``damping``), and can assemble a non-destructive symlinked cache directory
combining an existing cache with the packed canonical basins.

Strictly preserves manifest splits (``train``, ``val``, ``ood_basin``) so held-out
val/OOD basins are never leaked into training.
"""

from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
CASE7A_DIR = VARDOMAIN_DIR.parents[1] / "experiments" / "case7a"
for _p in (str(VARDOMAIN_DIR), str(CASE7A_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

OUTCROP_SCALE = 1.9776999950408936
LABEL_WINDOW_S = 1310.72
LOG_FLOOR = 1e-6


def _pack_one(
    h5_path: Path,
    row: dict[str, str],
    out_dir: Path,
    *,
    scale: float = OUTCROP_SCALE,
    stride_m: float = 5.0,
    window_s: float = LABEL_WINDOW_S,
) -> str:
    import h5py
    import hdf5plugin  # noqa: F401
    from applied_damping import applied_zeta
    from dense_labels import MOTION_T_SHIFT, _ttf
    from labels import seiskit_input_acceleration, tail_energy_ratio, tf_over_input
    from section_1d import RHO, rayleigh_xi_target, surface_over_outcrop

    sid = str(row["sample_id"])
    dest = out_dir / f"canon__{sid}.npz"
    if dest.is_file():
        return f"skip {dest.name}"

    with h5py.File(h5_path, "r") as f:
        params = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in f["params"].attrs.items()}
        grid = dict(f["grid"].attrs)
        dx = float(grid["dx"])
        dz = float(grid["dz"])
        if abs(dx - 1.0) > 1e-6 or abs(dz - 1.0) > 1e-6:
            raise ValueError(f"{sid}: expected 1 m grid, got dx={dx}, dz={dz}")
        pad_m = float(params.get("pad_m") or 500.0)
        lx_m = float(params.get("lx_interior_m") or params.get("lx_m") or row["lx_m"])
        pad = int(round(pad_m))
        lx = int(round(lx_m))

        surface = f["recorders/accel/surface"]
        x_nodes = np.asarray(surface.attrs["x_m"], dtype=np.float64)
        step = max(1, int(round(stride_m / dx)))
        nodes = np.arange(0, x_nodes.size, step)
        x_all = x_nodes[nodes]
        keep = (x_all >= pad_m - 1e-3) & (x_all < pad_m + lx_m - 1e-3)
        nodes = nodes[keep]
        if nodes.size == 0:
            raise ValueError(f"{sid}: no interior nodes at stride {stride_m}")

        acc = np.asarray(surface[:, nodes], dtype=np.float64)
        vs_full = np.asarray(f["Vs_realization_2D"][:], dtype=np.float64)
        zeta_full = np.asarray(applied_zeta(f), dtype=np.float64)
        time = np.asarray(f["recorders/accel/time"][:], dtype=np.float64)
        f1 = float(params["damping_freq_first"])
        f2 = float(params["damping_freq_second"])
        motion_freq = float(grid.get("motion_freq", 3.0))
        ricker_is = str(params.get("ricker_is", "acceleration"))

    dt = float(time[1] - time[0])
    input_acc = seiskit_input_acceleration(motion_freq, MOTION_T_SHIFT, time, ricker_is)
    freq, tf_raw = tf_over_input(acc, input_acc, dt, _ttf(), window_s=window_s)
    tf_cal = tf_raw / float(scale)

    tf1d = np.empty_like(tf_cal)
    for j, col in enumerate(np.minimum(nodes, vs_full.shape[1] - 1)):
        xi = np.stack([rayleigh_xi_target(freq, z, f1, f2) for z in zeta_full[:, col]])
        tf1d[j] = surface_over_outcrop(freq, vs_full[:, col], dz=dz, xi=xi, rho=RHO)

    vs_int = vs_full[:, pad : pad + lx].astype(np.float32)
    zeta_int = zeta_full[:, pad : pad + lx].astype(np.float32)
    if vs_int.shape[1] != lx:
        raise ValueError(f"{sid}: cropped Vs width {vs_int.shape[1]} != interior {lx}")

    x_m = (x_nodes[nodes] - pad_m).astype(np.float32)
    log_tf = np.log(np.maximum(tf_cal, LOG_FLOOR)).astype(np.float32)
    log_tf1d = np.log(np.maximum(tf1d, LOG_FLOOR)).astype(np.float32)

    np.savez(
        dest,
        vs=vs_int,
        zeta=zeta_int,
        x_m=x_m,
        log_tf=log_tf,
        log_tf1d=log_tf1d,
        split=np.array(str(row["split"])),
        f1_hz=np.float32(f1),
        f2_hz=np.float32(f2),
        stratum=np.array(str(row["stratum"])),
        group_id=np.array(str(row.get("group_id", sid))),
        damping=np.array(str(row.get("damping_family", "qvs"))),
        duration_s=np.float32(time[-1] - time[0]),
        tail_energy_ratio=np.float32(tail_energy_ratio(acc)),
    )
    return f"wrote {dest.name} split={row['split']} lx={lx} k={x_m.size}"


def build_augmented_cache(base_cache: Path, canon_npz_dir: Path, out_cache: Path) -> None:
    """Create a lightweight symlinked cache combining base_cache + canon__*.npz."""
    base_cache = base_cache.resolve()
    canon_npz_dir = canon_npz_dir.resolve()
    out_cache = out_cache.resolve()
    out_cache.mkdir(parents=True, exist_ok=True)

    for item in ("freq.npy", "meta.json", "iid", "ood_dipping", "ood_three_layer"):
        src = base_cache / item
        dst = out_cache / item
        if src.exists() and not dst.exists():
            dst.symlink_to(src)

    sec_out = out_cache / "sections"
    sec_out.mkdir(parents=True, exist_ok=True)
    n_base = 0
    for p in sorted((base_cache / "sections").glob("*.npz")):
        dst = sec_out / p.name
        if not dst.exists():
            dst.symlink_to(p)
        n_base += 1

    n_canon = 0
    for p in sorted(canon_npz_dir.glob("canon__*.npz")):
        dst = sec_out / p.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(p)
        n_canon += 1

    print(f"Augmented cache {out_cache}: {n_base} base sections + {n_canon} canonical basins", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5-dir", type=Path, default=None, help="Directory with completed cb2_*.h5 files")
    ap.add_argument("--manifest", type=Path, default=None, help="canonical_basins_t2.csv")
    ap.add_argument("--out-npz", type=Path, required=True, help="Output directory for canon__*.npz files")
    ap.add_argument("--stride", type=float, default=5.0)
    ap.add_argument("--scale", type=float, default=OUTCROP_SCALE)
    ap.add_argument("--window-s", type=float, default=LABEL_WINDOW_S)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--base-cache", type=Path, default=None, help="Optional base cache to symlink into --out-cache")
    ap.add_argument("--out-cache", type=Path, default=None, help="Optional augmented cache output path")
    args = ap.parse_args()

    args.out_npz.mkdir(parents=True, exist_ok=True)
    if args.h5_dir is not None and args.manifest is not None:
        rows = {r["sample_id"]: r for r in csv.DictReader(args.manifest.open())}
        tasks: list[tuple[Path, dict[str, str]]] = []
        for p in sorted(args.h5_dir.glob("*.h5")):
            sid = p.stem
            if sid in rows:
                tasks.append((p, rows[sid]))
        if not tasks:
            raise SystemExit(f"No matching H5 files found in {args.h5_dir}")
        print(f"Packing {len(tasks)} canonical basins at stride={args.stride:g} m...", flush=True)
        fn = partial(_pack_one, out_dir=args.out_npz, scale=args.scale, stride_m=args.stride, window_s=args.window_s)
        if args.workers <= 1:
            for h5_p, row in tasks:
                print(fn(h5_p, row), flush=True)
        else:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
                for msg in pool.map(_unpack_call, [(fn, h5_p, row) for h5_p, row in tasks]):
                    print(msg, flush=True)

    if args.base_cache is not None and args.out_cache is not None:
        build_augmented_cache(args.base_cache, args.out_npz, args.out_cache)


def _unpack_call(item):
    fn, h5_p, row = item
    return fn(h5_p, row)


if __name__ == "__main__":
    main()
