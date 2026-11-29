"""1 m case mesh for the Peyrusse Figure 12 section.

Case sections are 1 m cells with the free surface on row 0. Each column
here is the solid printed under that station, starting at the topographic
surface. A shorter column is extended downward with the bedrock. The
printed hill and basin surface are level on this mesh.

Nothing here starts a solve.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from external.digitize_pey_fig12 import (
    BEDROCK,
    BEDROCK_RHO,
    BEDROCK_VP,
    BEDROCK_VS,
    ENVELOPE_PATH,
    H5_PATH,
    MEDIA_VS,
    OUT,
    STATIONS,
)
from external.eligibility import classify_section

DX_M = 1.0
MESH_PATH = OUT / "section_1m.npz"
PNG_PATH = OUT / "section_1m.png"
JSON_PATH = OUT / "section_1m.json"


def case_mesh(source: Path = H5_PATH) -> dict[str, np.ndarray]:
    """Return the rectangular 1 m mesh. Row 0 is the free surface."""
    with h5py.File(source, "r") as handle:
        vs = np.asarray(handle["vs"][:], dtype=np.float32)
        vp = np.asarray(handle["vp"][:], dtype=np.float32)
        rho = np.asarray(handle["rho"][:], dtype=np.float32)
        media = np.asarray(handle["media"][:], dtype=np.uint8)
        x_m = np.asarray(handle["x_m"][:], dtype=np.float64)
        surface_z = np.asarray(handle["surface_z_m"][:], dtype=np.float64)
    if vs.shape != media.shape or x_m.size != media.shape[1]:
        raise RuntimeError("Peyrusse arrays do not share one grid")
    if not np.allclose(np.diff(x_m), DX_M):
        raise RuntimeError("source columns are not 1 m")
    solid = media != 0
    # The left spine of the printed figure leaves the first metre empty.
    # That metre takes the next column, the same edge repeat the pads use.
    empty = np.flatnonzero(solid.sum(axis=0) == 0)
    if empty.size and (int(empty[0]) != 0 or int(empty[-1]) >= 2):
        raise RuntimeError(f"interior metres have no solid cells: {x_m[empty][:5]}")
    for i in empty:
        donor = int(i) + 1
        while donor < media.shape[1] and not np.any(solid[:, donor]):
            donor += 1
        if donor >= media.shape[1]:
            raise RuntimeError("no solid column to copy onto the empty edge")
        media[:, i] = media[:, donor]
        vs[:, i] = vs[:, donor]
        vp[:, i] = vp[:, donor]
        rho[:, i] = rho[:, donor]
        surface_z[i] = surface_z[donor]
        solid[:, i] = solid[:, donor]
    n_solid = solid.sum(axis=0)
    for i in range(media.shape[1]):
        first = int(np.argmax(solid[:, i]))
        if not np.all(solid[first:, i]):
            raise RuntimeError(f"air remains below the free surface at x={x_m[i]:.1f} m")
    nz = int(n_solid.max())
    out_vs = np.full((nz, media.shape[1]), BEDROCK_VS, dtype=np.float32)
    out_vp = np.full_like(out_vs, BEDROCK_VP)
    out_rho = np.full_like(out_vs, BEDROCK_RHO)
    out_media = np.full((nz, media.shape[1]), BEDROCK, dtype=np.uint8)
    for i in range(media.shape[1]):
        rows = np.flatnonzero(solid[:, i])
        n = rows.size
        out_vs[:n, i] = vs[rows, i]
        out_vp[:n, i] = vp[rows, i]
        out_rho[:n, i] = rho[rows, i]
        out_media[:n, i] = media[rows, i]
    if not np.isfinite(out_vs).all():
        raise RuntimeError("the 1 m mesh still has empty cells")
    z_m = (np.arange(nz, dtype=np.float64) + 0.5) * DX_M
    soil = out_media != BEDROCK
    thickness = np.zeros(media.shape[1], dtype=np.float64)
    for i in range(media.shape[1]):
        beds = np.flatnonzero(~soil[:, i])
        thickness[i] = float(beds[0]) if beds.size else float(nz)
    return {
        "vs": out_vs,
        "vp": out_vp,
        "rho": out_rho,
        "media": out_media,
        "x_m": x_m,
        "z_m": z_m,
        "thickness_m": thickness,
        "surface_z_m": surface_z,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _record(mesh: dict[str, np.ndarray]) -> dict:
    vs = mesh["vs"]
    meta = {
        "width_m": float(vs.shape[1] * DX_M),
        "depth_m": float(vs.shape[0] * DX_M),
        "encoder_cells": int(vs.shape[0]),
        "flat_surface": True,
        "elastic_half_space": True,
        "vs_min": float(vs.min()),
        "vs_max": float(vs.max()),
        "impedance_ratio": float(vs.max() / vs.min()),
    }
    envelope = json.loads(ENVELOPE_PATH.read_text())["envelope"]
    return {
        "geology_id": "nice_pey",
        "mesh_m": DX_M,
        "row_0": "free surface",
        "z_positive": "down",
        "source": "Peyrusse et al. 2014 Figure 12, columns started at the printed surface",
        "derived_from": "nice_pey.h5",
        "solve": "not run",
        "flat_surface": True,
        "stations_m": {name: x for name, x in STATIONS},
        "sediment_thickness_m": {
            "min": float(mesh["thickness_m"].min()),
            "max": float(mesh["thickness_m"].max()),
            "at_x_m": float(mesh["x_m"][int(np.argmax(mesh["thickness_m"]))]),
        },
        "printed_surface_z_m": {
            "min": float(np.min(mesh["surface_z_m"])),
            "max": float(np.max(mesh["surface_z_m"])),
        },
        "grid_sha256": _sha256(MESH_PATH),
        "meta": meta,
        "eligibility": classify_section(meta, envelope),
    }


def _write_png(path: Path, mesh: dict[str, np.ndarray], note: str | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    media = mesh["media"]
    nz = media.shape[0]
    display = np.zeros(media.shape, dtype=np.int16)
    swatch = {
        1: np.array([238, 154, 240]) / 255.0,
        4: np.array([254, 176, 10]) / 255.0,
        5: np.array([246, 246, 10]) / 255.0,
        6: np.array([145, 251, 20]) / 255.0,
        8: np.array([1, 251, 195]) / 255.0,
    }
    colors = np.zeros((12, 3))
    colors[11] = np.array([88, 88, 168]) / 255.0
    for code, rgb in swatch.items():
        colors[code] = rgb
        display[media == code] = code
    display[media == BEDROCK] = 11
    depth = float(nz * DX_M)
    x_left = float(mesh["x_m"][0] - 0.5 * DX_M)
    x_right = float(mesh["x_m"][-1] + 0.5 * DX_M)
    stations = [(name, x) for name, x in STATIONS if x_left <= x < x_right]
    fig, ax = plt.subplots(figsize=(12.5, 3.4))
    ax.imshow(
        display,
        cmap=ListedColormap(np.clip(colors, 0.0, 1.0)),
        vmin=-0.5,
        vmax=11.5,
        interpolation="nearest",
        origin="upper",
        extent=(x_left, x_right, depth, 0.0),
        aspect=5.0,
    )
    for name, x in stations:
        ax.plot([x, x], [0.0, min(8.0, depth)], color="black", linewidth=0.6)
    top = ax.secondary_xaxis("top")
    top.set_xticks([x for _, x in stations])
    top.set_xticklabels([name for name, _ in stations])
    top.tick_params(length=3, labelsize=8)
    ax.set_xlim(x_left, x_right)
    ax.set_ylim(depth, 0.0)
    ax.set_xlabel("Distance along profile (m)")
    ax.set_ylabel("Depth below the free surface (m), vertical scale ×5")
    ax.set_title("Peyrusse Figure 12, 1 m case mesh")
    present = [code for code in (1, 4, 5, 6, 8) if np.any(media == code)]
    handles = [
        Patch(facecolor=swatch[code], edgecolor="0.4", label=f"{code}   Vs {MEDIA_VS[code]:.0f}")
        for code in present
    ]
    handles.append(Patch(facecolor=colors[11], edgecolor="0.4", label="bedrock   Vs 1000"))
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.55),
        ncol=6,
        frameon=False,
        fontsize=8,
    )
    fig.text(
        0.125,
        0.02,
        note
        or "1 m cells. Row 0 is the free surface. Each column starts at the printed topography.",
        fontsize=7,
        color="0.25",
    )
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_section() -> dict:
    mesh = case_mesh()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MESH_PATH, **mesh)
    _write_png(PNG_PATH, mesh)
    record = _record(mesh)
    JSON_PATH.write_text(json.dumps(record, indent=2) + "\n")
    return record


CROP_X0_M = 250.0
CROP_X1_M = 1750.0
CROP_MESH_PATH = OUT / "section_1500.npz"
CROP_PNG_PATH = OUT / "section_1500.png"
CROP_JSON_PATH = OUT / "section_1500.json"


def crop_window(x0: float = CROP_X0_M, x1: float = CROP_X1_M) -> dict[str, np.ndarray]:
    """Keep [x0, x1) of the 1 m mesh. Both ends have to be bedrock."""
    full = np.load(MESH_PATH)
    x = np.asarray(full["x_m"])
    chosen = (x >= x0) & (x < x1)
    if int(chosen.sum()) != int(round(x1 - x0)):
        raise RuntimeError(f"crop {x0:.0f}–{x1:.0f} m is {int(chosen.sum())} columns")
    mesh: dict[str, np.ndarray] = {}
    for key in full.files:
        arr = np.asarray(full[key])
        if arr.ndim == 2:
            mesh[key] = arr[:, chosen]
        elif arr.shape == x.shape:
            mesh[key] = arr[chosen]
        else:
            mesh[key] = arr
    vs = mesh["vs"]
    if not np.all(vs[:, 0] >= 999.0) or not np.all(vs[:, -1] >= 999.0):
        raise RuntimeError("crop edges are not bedrock")
    return mesh


def write_crop() -> dict:
    mesh = crop_window()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CROP_MESH_PATH, **mesh)
    _write_png(
        CROP_PNG_PATH,
        mesh,
        note="1 m cells, profile 250–1750 m. Both edges are bedrock. Row 0 is the free surface.",
    )
    vs = mesh["vs"]
    meta = {
        "width_m": float(vs.shape[1] * DX_M),
        "depth_m": float(vs.shape[0] * DX_M),
        "encoder_cells": int(vs.shape[0]),
        "flat_surface": True,
        "elastic_half_space": True,
        "vs_min": float(vs.min()),
        "vs_max": float(vs.max()),
        "impedance_ratio": float(vs.max() / vs.min()),
    }
    envelope = json.loads(ENVELOPE_PATH.read_text())["envelope"]
    record = {
        "geology_id": "nice_pey",
        "mesh_m": DX_M,
        "profile_x_m": [CROP_X0_M, CROP_X1_M],
        "derived_from": "section_1m.npz",
        "row_0": "free surface",
        "z_positive": "down",
        "solve": "not run",
        "flat_surface": True,
        "stations_m": {name: x for name, x in STATIONS if CROP_X0_M <= x < CROP_X1_M},
        "sediment_thickness_m": {
            "min": float(mesh["thickness_m"].min()),
            "max": float(mesh["thickness_m"].max()),
            "at_x_m": float(mesh["x_m"][int(np.argmax(mesh["thickness_m"]))]),
        },
        "grid_sha256": _sha256(CROP_MESH_PATH),
        "meta": meta,
        "eligibility": classify_section(meta, envelope),
    }
    CROP_JSON_PATH.write_text(json.dumps(record, indent=2) + "\n")
    return record


def main() -> None:
    record = write_section()
    mesh = np.load(MESH_PATH)
    print(
        f"mesh {mesh['vs'].shape}  dx {DX_M:.0f} m  "
        f"depth {mesh['vs'].shape[0] * DX_M:.0f} m  "
        f"thickness {record['sediment_thickness_m']['min']:.0f}"
        f"–{record['sediment_thickness_m']['max']:.0f} m"
    )
    print(f"eligibility {record['eligibility']['tier']}: {record['eligibility']['reasons']}")
    print(PNG_PATH)


if __name__ == "__main__":
    main()
