#!/usr/bin/env python3
"""Part 2 external real cross-section OpenSees solve at f2 = 10.0 Hz, dt = 0.01 s.

Supports --site {ti, nice, nice_pey} without mutating legacy savio_{ti,nice,nice_pey}.py.
Preserves each site's exact rock threshold, sample_id, and grid validation checks,
clamps rayleigh_f1_hz <= 3.0 Hz, sets rayleigh_f2_hz = args.f2_hz (default 10.0 Hz),
and sets row["dt_s"] = args.dt_s (default 0.01 s) before calling simulate_fields(...).

Usage (Savio):
    BASIN_SOLVER=Mumps python savio_external_f2_10hz.py \
        --site ti --grid ti_center_vs.npz --out-dir "$SCRATCH/vardomain/ext_f2_10hz/ti" \
        --f2-hz 10.0 --dt-s 0.01 --duration-s 100.0
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CASE_DIR = REPO_ROOT / "experiments" / "case7a"
CASE_DIR = Path(os.environ.get("CASE_DIR", str(DEFAULT_CASE_DIR)))
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from case7_crops import qvs_xi, soil_quarter_wave_hz  # noqa: E402

SITE_SPECS = {
    "ti": {
        "sample_id": "ti_center",
        "rock_vs": 760.0,
        "soil_vs_max": 760.0,
        "rock_op": ">",
    },
    "nice": {
        "sample_id": "nice",
        "rock_vs": 1399.0,  # VS_ROCK - 1.0 = 1400.0 - 1.0
        "soil_vs_max": 300.0,
        "rock_op": ">=",
    },
    "nice_pey": {
        "sample_id": "nice_pey",
        "rock_vs": 999.0,  # VS_ROCK - 1.0 = 1000.0 - 1.0
        "soil_vs_max": 999.0,
        "rock_op": ">=",
        "expected_shape": (79, 1500),
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def prepare_external_row_and_fields(
    site: str,
    grid_path: Path,
    *,
    f2_hz: float = 10.0,
    dt_s: float = 0.01,
    duration_s: float = 100.0,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Load an external cross-section grid, validate site-specific invariants, and build row."""
    if site not in SITE_SPECS:
        raise ValueError(f"Unsupported site {site!r}; expected one of {tuple(SITE_SPECS)}")
    spec = SITE_SPECS[site]
    blob = np.load(grid_path)
    vs = np.asarray(blob["vs"], dtype=np.float64)

    if not np.isfinite(vs).all():
        raise SystemExit(f"{site}: grid {grid_path} has non-finite Vs cells")

    thr = float(spec["rock_vs"])
    if site == "nice_pey":
        expected_shape = spec["expected_shape"]
        if vs.ndim != 2 or vs.shape != expected_shape:
            raise SystemExit(f"expected the {expected_shape[0]} x {expected_shape[1]} basin window, got {vs.shape}")
        if not np.all(vs[:, 0] >= thr) or not np.all(vs[:, -1] >= thr):
            raise SystemExit("crop edges must be bedrock so the pads are a half-space")

    rock = (vs > thr) if spec["rock_op"] == ">" else (vs >= thr)
    soil = ~rock
    if not soil.any() or not rock.any():
        raise SystemExit(f"{site}: mesh needs both soil and bedrock")

    soil_vs_max = float(spec["soil_vs_max"])
    soil_cols = (vs <= soil_vs_max) if site != "nice_pey" else soil
    deepest = int(np.argmax(soil_cols.sum(axis=0)))
    f0 = float(soil_quarter_wave_hz(vs[:, deepest], soil_vs_max))
    f1 = min(max(0.2, f0), 3.0)
    xi_soil, xi_rock = qvs_xi(vs, rock)
    zeta = np.where(rock, xi_rock, xi_soil)

    row = {
        "sample_id": spec["sample_id"],
        "source_sha256": _sha256(grid_path),
        "lx_m": float(vs.shape[1]),
        "depth_m": float(vs.shape[0]),
        "soil_thickness_m": float(soil_cols[:, deepest].sum()),
        "damping_family": "qvs",
        "zeta_soil": float(xi_soil),
        "zeta_rock": float(xi_rock),
        "rayleigh_f1_hz": float(f1),
        "rayleigh_f2_hz": float(f2_hz),
        "motion_freq_hz": 3.0,
        "f0_hz": f0,
        "dt_s": float(dt_s),
        "duration_s": float(duration_s),
        "density_kg_m3": 2000.0,
    }
    return row, vs, zeta, rock


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site", choices=tuple(SITE_SPECS), required=True)
    ap.add_argument("--grid", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--f2-hz", type=float, default=10.0)
    ap.add_argument("--dt-s", type=float, default=0.01)
    ap.add_argument("--duration-s", type=float, default=100.0)
    args = ap.parse_args()

    solver = os.environ.get("BASIN_SOLVER", "")
    if solver != "Mumps":
        raise SystemExit(f"BASIN_SOLVER must be Mumps, got {solver!r}. UmfPack OOMs on this wheel.")

    from run_basin_ensemble import _preload_opensees_libs  # noqa: E402
    from run_sections import simulate_fields  # noqa: E402

    threads = os.environ.get("OMP_NUM_THREADS", "1")
    print(f"site {args.site} solver {solver} OMP_NUM_THREADS {threads}", flush=True)
    _preload_opensees_libs()

    row, vs, zeta, rock = prepare_external_row_and_fields(
        args.site,
        args.grid,
        f2_hz=float(args.f2_hz),
        dt_s=float(args.dt_s),
        duration_s=float(args.duration_s),
    )
    print(
        f"sample_id={row['sample_id']} mesh {vs.shape[0]} x {vs.shape[1]} interior, pads 500 m, "
        f"f1={row['rayleigh_f1_hz']:.3f} Hz, f2={row['rayleigh_f2_hz']:.3f} Hz, "
        f"dt={row['dt_s']:.4f} s, duration={row['duration_s']:.1f} s, "
        f"Vs {vs.min():.0f}-{vs.max():.0f}",
        flush=True,
    )
    dest = simulate_fields(
        vs,
        zeta,
        rock.astype(np.float64),
        row,
        args.out_dir,
        duration_s=float(args.duration_s),
        dt_s=float(args.dt_s),
        pad_m=500.0,
    )
    print(f"wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
