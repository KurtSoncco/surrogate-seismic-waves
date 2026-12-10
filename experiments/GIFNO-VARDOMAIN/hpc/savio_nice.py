"""One Nice OpenSees solve. The neural-operator score stays off Savio.

The mesh is the 2000 m interior plus 500 m free-field pads, 75 m deep.
UmfPack on this wheel is umfpack_di and returns out-of-memory on a wide
mesh even when the node has the RAM. Mumps factored the larger 3000 x 250
mesh. This job uses Mumps and the node's OpenMP threads. It does not split
the mesh: one linear system is one factorization.

    BASIN_SOLVER=Mumps python savio_nice.py --grid nice_vs.npz --out-dir "$SCRATCH/vardomain/nice"
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

CASE_DIR = Path(os.environ["CASE_DIR"])
if str(CASE_DIR) not in sys.path:
    sys.path.insert(0, str(CASE_DIR))

from case7_crops import qvs_xi, soil_quarter_wave_hz  # noqa: E402
from run_basin_ensemble import _preload_opensees_libs  # noqa: E402
from run_sections import simulate_fields  # noqa: E402

VS_SOIL = 300.0
VS_ROCK = 1400.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grid", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--duration-s", type=float, default=100.0, help="Record duration in seconds (default 100 s to suppress low-band truncation leakage)")
    args = ap.parse_args()
    solver = os.environ.get("BASIN_SOLVER", "")
    if solver != "Mumps":
        raise SystemExit(f"BASIN_SOLVER must be Mumps, got {solver!r}. UmfPack OOMs on this wheel.")
    threads = os.environ.get("OMP_NUM_THREADS", "1")
    print(f"solver {solver} OMP_NUM_THREADS {threads}", flush=True)
    _preload_opensees_libs()
    blob = np.load(args.grid)
    vs = np.asarray(blob["vs"], dtype=np.float64)
    rock = vs >= VS_ROCK - 1.0
    deepest = int(np.argmax((vs <= VS_SOIL).sum(axis=0)))
    f0 = soil_quarter_wave_hz(vs[:, deepest], VS_SOIL)
    f1 = max(0.2, f0)
    xi_soil, xi_rock = qvs_xi(vs, rock)
    zeta = np.where(rock, xi_rock, xi_soil)
    row = {
        "sample_id": "nice",
        "source_sha256": _sha256(args.grid),
        "lx_m": float(vs.shape[1]),
        "depth_m": float(vs.shape[0]),
        "soil_thickness_m": float((vs[:, deepest] <= VS_SOIL).sum()),
        "damping_family": "qvs",
        "zeta_soil": float(xi_soil),
        "zeta_rock": float(xi_rock),
        "rayleigh_f1_hz": f1,
        "rayleigh_f2_hz": 3.0 * f1,
        "motion_freq_hz": 3.0,
        "f0_hz": f0,
        "duration_s": float(args.duration_s),
        "density_kg_m3": 2000.0,
    }
    print(
        f"mesh {vs.shape[0]} x {vs.shape[1]} interior, pads 500 m, f1 {f1:.3f} Hz, duration {args.duration_s:.1f} s",
        flush=True,
    )
    dest = simulate_fields(vs, zeta, rock.astype(np.float64), row, args.out_dir, duration_s=float(args.duration_s), pad_m=500.0)
    print(f"wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
