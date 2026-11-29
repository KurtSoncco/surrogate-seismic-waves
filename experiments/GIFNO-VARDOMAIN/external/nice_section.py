"""Flat-surface Vs grid for the Nice city basin.

The interface is the two-cosine profile in Semblat, Paolucci, and Duval,
C. R. Geoscience 335 (2003), doi:10.1016/S1631-0713(03)00058-0. The amplitudes
h1 = 64 m and h2 = 32 m are the values printed with those formulas in the
IFSTTAR restatement of the same note. Soil is 300 m/s and the elastic
half-space is 1400 m/s, the pair used for the antiplane (SH) analysis.

The 2014 Nice domain is 2100 m by 75 m and has topography. This grid keeps
the basin bottom, flattens the free surface, and stores the centered 2000 m
of the sediment. Row 0 is the ground surface. Nothing here starts a solve.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from external.eligibility import classify_section

# Western limb: (h1 + 1) cos(2.7e-3 x + 1.55), h1 = 64 m.
WEST_AMPLITUDE_M = 65.0
WEST_WAVENUMBER = 2.7e-3
WEST_PHASE = 1.55
# Eastern limb: (h2 + 2) cos(2.8e-3 x - 1.3), h2 = 32 m.
EAST_AMPLITUDE_M = 34.0
EAST_WAVENUMBER = 2.8e-3
EAST_PHASE = -1.3

VS_SOIL_MPS = 300.0
VS_ROCK_MPS = 1400.0
RHO_SOIL = 2000.0
RHO_ROCK = 2300.0

WIDTH_M = 2000.0
DEPTH_M = 75.0
DX_M = 1.0
DZ_M = 1.0

HERE = Path(__file__).resolve().parent
GRID_PATH = HERE / "grids" / "nice_vs.npz"
META_PATH = HERE / "grids" / "nice_section.json"
ENVELOPE_PATH = HERE.parent / "analysis" / "preregistration" / "local_floors.json"


def _lobe(x: np.ndarray, wavenumber: float, phase: float, amplitude: float) -> np.ndarray:
    """Sediment thickness on the principal positive cosine, else zero."""
    argument = wavenumber * np.asarray(x, dtype=np.float64) + phase
    thickness = amplitude * np.cos(argument)
    return np.where(np.abs(argument) < 0.5 * np.pi, thickness, 0.0)


def _west(x: np.ndarray) -> np.ndarray:
    return _lobe(x, WEST_WAVENUMBER, WEST_PHASE, WEST_AMPLITUDE_M)


def _east(x: np.ndarray) -> np.ndarray:
    return _lobe(x, EAST_WAVENUMBER, EAST_PHASE, EAST_AMPLITUDE_M)


def _lobe_bounds(wavenumber: float, phase: float) -> tuple[float, float]:
    half_pi = 0.5 * np.pi
    return (-half_pi - phase) / wavenumber, (half_pi - phase) / wavenumber


def junction_x_m() -> float:
    """Where the two positive limbs meet. The thickness is continuous there."""
    west = _lobe_bounds(WEST_WAVENUMBER, WEST_PHASE)
    east = _lobe_bounds(EAST_WAVENUMBER, EAST_PHASE)
    lo = max(west[0], east[0])
    hi = min(west[1], east[1])
    if not lo < hi:
        raise RuntimeError("the Nice cosine limbs do not overlap")
    if float(_west(lo) - _east(lo)) <= 0.0 or float(_west(hi) - _east(hi)) >= 0.0:
        raise RuntimeError("the Nice limbs do not cross inside their overlap")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(_west(mid) - _east(mid)) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def sediment_thickness_m(x: np.ndarray) -> np.ndarray:
    """Piecewise cosine. West of the junction uses the deep limb."""
    x = np.asarray(x, dtype=np.float64)
    join = junction_x_m()
    return np.where(x <= join, _west(x), _east(x))


def sediment_span_m() -> tuple[float, float]:
    west = _lobe_bounds(WEST_WAVENUMBER, WEST_PHASE)
    east = _lobe_bounds(EAST_WAVENUMBER, EAST_PHASE)
    return west[0], east[1]


def crop_origin_m() -> float:
    """Left edge of the centered 2000 m interior of the sediment span."""
    left, right = sediment_span_m()
    span = right - left
    if span < WIDTH_M:
        raise RuntimeError(f"Nice sediment span {span:.1f} m is shorter than {WIDTH_M:.0f} m")
    return left + 0.5 * (span - WIDTH_M)


def vs_grid() -> dict[str, np.ndarray]:
    """Vs with shape (depth, x). Cell centers, surface at row 0, z positive down."""
    origin = crop_origin_m()
    x_m = origin + (np.arange(int(WIDTH_M / DX_M)) + 0.5) * DX_M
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


def section_meta(grid: dict[str, np.ndarray]) -> dict:
    """Metadata classify_section reads. Impedance matches the frozen envelope: Vs ratio."""
    vs = grid["vs"]
    return {
        "width_m": float(vs.shape[1] * DX_M),
        "depth_m": float(vs.shape[0] * DZ_M),
        "encoder_cells": int(vs.shape[0]),
        "flat_surface": True,
        "elastic_half_space": True,
        "vs_min": float(vs.min()),
        "vs_max": float(vs.max()),
        "impedance_ratio": float(VS_ROCK_MPS / VS_SOIL_MPS),
    }


def load_envelope(path: Path = ENVELOPE_PATH) -> dict:
    return json.loads(path.read_text())["envelope"]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def write_grid(grid_path: Path = GRID_PATH, meta_path: Path = META_PATH) -> dict:
    grid = vs_grid()
    grid_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(grid_path, vs=grid["vs"], x_m=grid["x_m"], z_m=grid["z_m"], thickness_m=grid["thickness_m"])
    envelope = load_envelope()
    meta = section_meta(grid)
    decision = classify_section(meta, envelope)
    left, right = sediment_span_m()
    record = {
        "geology_id": "nice",
        "source": "Semblat, Paolucci, Duval, C. R. Geoscience 335 (2003), doi:10.1016/S1631-0713(03)00058-0",
        "amplitudes": "h1=64 m and h2=32 m, IFSTTAR BLPC restatement of the same formulas",
        "omitted": "Peyrusse et al. GJI 2014 topography is not in this grid; the free surface is flat",
        "sediment_span_m": [left, right],
        "crop_origin_m": crop_origin_m(),
        "junction_x_m": junction_x_m(),
        "vs_soil_mps": VS_SOIL_MPS,
        "vs_rock_mps": VS_ROCK_MPS,
        "acoustic_impedance_ratio": (RHO_ROCK * VS_ROCK_MPS) / (RHO_SOIL * VS_SOIL_MPS),
        "grid_sha256": file_sha256(grid_path),
        "meta": meta,
        "eligibility": decision,
        "solve": "not run",
    }
    meta_path.write_text(json.dumps(record, indent=2) + "\n")
    return record


def main() -> None:
    record = write_grid()
    print(json.dumps({"eligibility": record["eligibility"], "grid_sha256": record["grid_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
