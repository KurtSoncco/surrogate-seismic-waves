"""Steep flat-bottom basin, built so a 1D column misses the edge diffraction.

The flanks are 20 m of soil. A 300 m basin drops to 120 m through edges
about 20 m wide, centered at x = 1000 m. Soil is 300 m/s and the elastic
half-space is 1400 m/s. The free surface is flat. At 1 Hz the soil
wavelength is 300 m, so those edges are sharp on the scale a column cannot
see. Depth 150 m leaves 30 m of rock under the basin floor.

    python -m external.steep_basin
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from external.eligibility import classify_section

VS_SOIL_MPS = 300.0
VS_ROCK_MPS = 1400.0
WIDTH_M = 2000.0
DEPTH_M = 150.0
DX_M = 1.0
DZ_M = 1.0
FLANK_M = 20.0
BASIN_M = 120.0
EDGE_M = 20.0
BASIN_LEFT_M = 850.0
BASIN_RIGHT_M = 1150.0

HERE = Path(__file__).resolve().parent
GRID_PATH = HERE / "grids" / "steep_vs.npz"
META_PATH = HERE / "grids" / "steep_section.json"
ENVELOPE_PATH = HERE.parent / "analysis" / "preregistration" / "local_floors.json"


def sediment_thickness_m(x_m: np.ndarray) -> np.ndarray:
    x = np.asarray(x_m, dtype=np.float64)
    extra = BASIN_M - FLANK_M
    left = 0.5 * (1.0 + np.tanh((x - BASIN_LEFT_M) / EDGE_M))
    right = 0.5 * (1.0 + np.tanh((BASIN_RIGHT_M - x) / EDGE_M))
    return FLANK_M + extra * left * right


def vs_grid() -> dict[str, np.ndarray]:
    x_m = (np.arange(int(WIDTH_M / DX_M)) + 0.5) * DX_M
    z_m = (np.arange(int(DEPTH_M / DZ_M)) + 0.5) * DZ_M
    thickness = sediment_thickness_m(x_m)
    soil = z_m[:, None] <= thickness[None, :]
    vs = np.where(soil, VS_SOIL_MPS, VS_ROCK_MPS).astype(np.float32)
    return {
        "vs": vs,
        "x_m": x_m.astype(np.float64),
        "z_m": z_m.astype(np.float64),
        "thickness_m": thickness.astype(np.float64),
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def write_grid(grid_path: Path = GRID_PATH, meta_path: Path = META_PATH) -> dict:
    grid = vs_grid()
    grid_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(grid_path, vs=grid["vs"], x_m=grid["x_m"], z_m=grid["z_m"], thickness_m=grid["thickness_m"])
    vs = grid["vs"]
    meta = {
        "width_m": float(vs.shape[1] * DX_M),
        "depth_m": float(vs.shape[0] * DZ_M),
        "encoder_cells": int(vs.shape[0]),
        "flat_surface": True,
        "elastic_half_space": True,
        "vs_min": float(vs.min()),
        "vs_max": float(vs.max()),
        "impedance_ratio": float(VS_ROCK_MPS / VS_SOIL_MPS),
    }
    envelope = json.loads(ENVELOPE_PATH.read_text())["envelope"]
    decision = classify_section(meta, envelope)
    record = {
        "geology_id": "steep",
        "source": "constructed steep basin; not a published city profile",
        "flank_m": FLANK_M,
        "basin_m": BASIN_M,
        "basin_x_m": [BASIN_LEFT_M, BASIN_RIGHT_M],
        "edge_m": EDGE_M,
        "vs_soil_mps": VS_SOIL_MPS,
        "vs_rock_mps": VS_ROCK_MPS,
        "grid_sha256": file_sha256(grid_path),
        "meta": meta,
        "eligibility": decision,
        "solve": "not run",
    }
    meta_path.write_text(json.dumps(record, indent=2) + "\n")
    return record


def main() -> None:
    record = write_grid()
    thickness = sediment_thickness_m((np.arange(int(WIDTH_M)) + 0.5))
    print(json.dumps({
        "eligibility": record["eligibility"],
        "grid_sha256": record["grid_sha256"],
        "thickness_min_m": float(thickness.min()),
        "thickness_max_m": float(thickness.max()),
    }, indent=2))


if __name__ == "__main__":
    main()
