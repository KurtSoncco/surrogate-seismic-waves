"""Treasure Island center window, one OpenSees solve. The operator score stays off Savio.

The interior is the 2000 m of the Case 7 section centered at x = 0
(local columns 1000:3000 of the 1 m grid, x from -1000 m to 1000 m),
150 m deep, plus 500 m free-field pads. Rock is Vs above 760 m/s.
UmfPack on this wheel is umfpack_di and returns out-of-memory on a wide
mesh. This job uses Mumps. One linear system is one factorization.

    BASIN_SOLVER=Mumps python savio_ti.py --grid ti_center_vs.npz --out-dir "$SCRATCH/vardomain/ti"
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

ROCK_VS = 760.0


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
    rock = vs > ROCK_VS
    deepest = int(np.argmax((vs <= ROCK_VS).sum(axis=0)))
    f0 = soil_quarter_wave_hz(vs[:, deepest], ROCK_VS)
    f1 = max(0.2, f0)
    xi_soil, xi_rock = qvs_xi(vs, rock)
    zeta = np.where(rock, xi_rock, xi_soil)
    row = {
        "sample_id": "ti_center",
        "source_sha256": _sha256(args.grid),
        "lx_m": float(vs.shape[1]),
        "depth_m": float(vs.shape[0]),
        "soil_thickness_m": float((vs[:, deepest] <= ROCK_VS).sum()),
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
        f"mesh {vs.shape[0]} x {vs.shape[1]} interior, pads 500 m, f1 {f1:.3f} Hz, "
        f"Vs {vs.min():.0f}-{vs.max():.0f}, duration {args.duration_s:.1f} s",
        flush=True,
    )
    dest = simulate_fields(vs, zeta, rock.astype(np.float64), row, args.out_dir, duration_s=float(args.duration_s), pad_m=500.0)
    print(f"wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
