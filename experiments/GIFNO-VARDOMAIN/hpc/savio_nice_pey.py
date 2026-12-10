"""Peyrusse Figure 12 on the 1 m case mesh. The score stays off Savio.

The interior is the basin window 250–1750 m on the 1 m case mesh: 1500 m
by 79 m, free surface on row 0. Both edges are bedrock. Pads repeat that
edge column for 500 m, so the OpenSees mesh is 2500 x 79.
Bedrock is the Table 3 half-space, Vs 1000. Soil is every slower cell.
UmfPack on this wheel is umfpack_di and returns out-of-memory on a wide
mesh. This job uses Mumps. It does not split the mesh.

    BASIN_SOLVER=Mumps python savio_nice_pey.py --grid section_1m.npz --out-dir "$SCRATCH/vardomain/nice_pey"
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

VS_ROCK = 1000.0
# Bedrock is stored as exactly 1000. Soil in this section is at most 330.
SOIL_VS_MAX = VS_ROCK - 1.0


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
    if vs.ndim != 2 or vs.shape != (79, 1500):
        raise SystemExit(f"expected the 79 x 1500 basin window, got {vs.shape}")
    if not np.all(vs[:, 0] >= SOIL_VS_MAX) or not np.all(vs[:, -1] >= SOIL_VS_MAX):
        raise SystemExit("crop edges must be bedrock so the pads are a half-space")
    if not np.isfinite(vs).all():
        raise SystemExit("the case mesh has empty cells")
    rock = vs >= SOIL_VS_MAX
    soil = ~rock
    if not soil.any() or not rock.any():
        raise SystemExit("the mesh needs both soil and bedrock")
    deepest = int(np.argmax(soil.sum(axis=0)))
    x_m = np.asarray(blob["x_m"], dtype=np.float64) if "x_m" in blob.files else np.arange(vs.shape[1]) + 0.5
    f0 = soil_quarter_wave_hz(vs[:, deepest], SOIL_VS_MAX)
    f1 = max(0.2, f0)
    xi_soil, xi_rock = qvs_xi(vs, rock)
    zeta = np.where(rock, xi_rock, xi_soil)
    row = {
        "sample_id": "nice_pey",
        "source_sha256": _sha256(args.grid),
        "lx_m": float(vs.shape[1]),
        "depth_m": float(vs.shape[0]),
        "soil_thickness_m": float(soil[:, deepest].sum()),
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
        f"mesh {vs.shape[0]} x {vs.shape[1]} interior, pads 500 m, "
        f"deepest soil {row['soil_thickness_m']:.0f} m at x {x_m[deepest]:.0f} m, "
        f"f1 {f1:.3f} Hz, zeta soil {xi_soil:.6f} rock {xi_rock:.6f}, duration {args.duration_s:.1f} s",
        flush=True,
    )
    dest = simulate_fields(vs, zeta, rock.astype(np.float64), row, args.out_dir, duration_s=float(args.duration_s), pad_m=500.0)
    print(f"wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
