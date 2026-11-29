"""Digitize Peyrusse et al. (2014) Figure 12 into a 1 m Vs grid.

The source is the printed cross-section, not the Cerema 10 m volume.
Pixels inside the axes are painted with the nearest colour-bar sample.
Table 3 supplies Vs, Vp, and density. The dark bedrock fill is the
half-space, Vs 1000 m/s. Air above the free surface is left empty.

Nothing here starts a solve.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, median_filter

from external.eligibility import classify_section

HERE = Path(__file__).resolve().parent
FIGURE = HERE / "grids" / "pey_page11_img0_2677x571.png"
OUT = HERE / "grids" / "nice_pey"
PNG_PATH = OUT / "nice_pey.png"
H5_PATH = OUT / "nice_pey.h5"
NPZ_PATH = OUT / "nice_pey_vs.npz"
JSON_PATH = OUT / "nice_pey.json"
ENVELOPE_PATH = HERE.parent / "analysis" / "preregistration" / "local_floors.json"

# Axis spines measured on the extracted figure (pixel index of the black line).
X_SPINE_0 = 181
X_SPINE_2100 = 2381
Y_SPINE_0 = 105
Y_SPINE_80 = 441
WIDTH_M = 2100.0
DEPTH_M = 80.0

# Colour bar, media 10 at the top through media 1 at the bottom.
CBAR_Y0 = 66
CBAR_Y1 = 476
CBAR_X0 = 2548
CBAR_X1 = 2580

# Table 3. Media 4 and 9 are stated to be absent from the 2-D profile.
# Vp follows Vs at Poisson's ratio 0.4, which is how the paper filled the table.
MEDIA_VS = {
    1: 180.0,
    2: 290.0,
    3: 200.0,
    4: 330.0,
    5: 250.0,
    6: 300.0,
    7: 220.0,
    8: 290.0,
    9: 300.0,
}
MEDIA_VP = {
    1: 440.0,
    2: 710.0,
    3: 489.0,
    4: 808.0,
    5: 612.0,
    6: 734.0,
    7: 538.0,
    8: 710.0,
    9: 734.0,
}
MEDIA_RHO = {
    1: 1900.0,
    2: 1900.0,
    3: 1700.0,
    4: 2100.0,
    5: 1800.0,
    6: 2100.0,
    7: 1800.0,
    8: 2000.0,
    9: 2000.0,
}
BEDROCK_VS = 1000.0
BEDROCK_VP = 2449.0
BEDROCK_RHO = 2100.0
BEDROCK = 255

# Ticks that meet the top spine. Left to right: R1, R2, NLIB, R3.
STATIONS = (
    ("R1", 239.6),
    ("R2", 780.8),
    ("NLIB", 1250.5),
    ("R3", 1502.5),
)

AIR = 0


def _colorbar_colors(image: np.ndarray) -> np.ndarray:
    """Ten RGB samples, index 0 is media 10 and index 9 is media 1."""
    span = (CBAR_Y1 - CBAR_Y0) / 10.0
    colors = []
    for i in range(10):
        y_a = int(CBAR_Y0 + i * span) + 6
        y_b = int(CBAR_Y0 + (i + 1) * span) - 6
        colors.append(image[y_a:y_b, CBAR_X0:CBAR_X1].mean(axis=(0, 1)))
    return np.stack(colors)


def _classify_pixels(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return media labels on the interior and the row where rock begins.

    Labels: 0 air, 1-10 colour-bar media, 255 bedrock.
    """
    plot = image[Y_SPINE_0 + 1 : Y_SPINE_80, X_SPINE_0 + 1 : X_SPINE_2100]
    colors = _colorbar_colors(image)
    # Lower-left of the frame is the extended bedrock flat, away from the basin.
    bedrock_rgb = np.median(plot[-80:, :200].reshape(-1, 3), axis=0)

    peak = plot.max(axis=2)
    sat = peak - plot.min(axis=2)
    pale = (sat < 22.0) & (plot.mean(axis=2) > 165.0)
    dark = peak < 55.0

    distance_bar = np.linalg.norm(plot[:, :, None, :] - colors[None, None, :, :], axis=3)
    distance_rock = np.linalg.norm(plot - bedrock_rgb, axis=2)
    nearest = distance_bar.argmin(axis=2)
    # Colour 10 is the dark end of the bar. Black contacts land there, and
    # Table 3 has no tenth medium, so those pixels are contours to be filled.
    line = dark | (nearest == 0)
    media = (10 - nearest).astype(np.int16)
    media = np.where(distance_rock < distance_bar.min(axis=2), BEDROCK, media)
    media = np.where(pale, AIR, media)
    media = np.where(line & ~pale, np.int16(-1), media)

    # Station arrows are black ink in the air. Ground is the first run of
    # coloured pixels, so the arrow is not read as a hill.
    surface = np.zeros(media.shape[1], dtype=np.int32)
    ground = ~pale & ~dark
    for x in range(media.shape[1]):
        column = ground[:, x]
        found = int(np.argmax(column)) if np.any(column) else 0
        for y in range(media.shape[0] - 8):
            if not column[y]:
                continue
            if np.mean(column[y : y + 8]) > 0.6:
                found = y
                break
        surface[x] = found
    surface = median_filter(surface, size=21)
    for x in range(media.shape[1]):
        media[: int(surface[x]), x] = AIR

    # Contours take the neighbouring rock colour. Marks above the surface stay air.
    below = np.ones(media.shape, dtype=bool)
    for x in range(media.shape[1]):
        below[: int(surface[x]), x] = False
    unknown = (media < 0) & below
    nearest_px = distance_transform_edt(unknown, return_distances=False, return_indices=True)
    filled = media[nearest_px[0], nearest_px[1]]
    filled = np.where(below, filled, AIR)
    filled = np.where(filled < 0, BEDROCK, filled)
    return filled, surface


def _majority_grid(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Majority label on each 1 m cell. x and z are cell centres, z positive down."""
    n_z, n_x = labels.shape
    rows = np.arange(n_z)[:, None] + (Y_SPINE_0 + 1) + 0.5
    cols = np.arange(n_x)[None, :] + (X_SPINE_0 + 1) + 0.5
    x_m = (cols - X_SPINE_0) / (X_SPINE_2100 - X_SPINE_0) * WIDTH_M
    z_m = (rows - Y_SPINE_0) / (Y_SPINE_80 - Y_SPINE_0) * DEPTH_M
    ix = np.broadcast_to(
        np.clip(np.floor(x_m).astype(np.int32), 0, int(WIDTH_M) - 1), labels.shape
    ).copy()
    iz = np.broadcast_to(
        np.clip(np.floor(z_m).astype(np.int32), 0, int(DEPTH_M) - 1), labels.shape
    ).copy()
    z_m = np.broadcast_to(z_m, labels.shape)

    # Remap bedrock to a dense index for the vote, then back.
    code = labels.astype(np.int32)
    code = np.where(code == BEDROCK, 11, code)
    counts = np.zeros((int(DEPTH_M) * int(WIDTH_M), 12), dtype=np.int32)
    flat = (iz * int(WIDTH_M) + ix).ravel()
    np.add.at(counts, (flat, code.ravel()), 1)
    voted = counts.argmax(axis=1).reshape(int(DEPTH_M), int(WIDTH_M))
    voted = np.where(voted == 11, BEDROCK, voted).astype(np.uint8)

    surface_z = np.full(int(WIDTH_M), np.inf, dtype=np.float64)
    rock = labels != AIR
    np.minimum.at(surface_z, ix[rock], z_m[rock])
    surface_z[np.isinf(surface_z)] = np.nan
    # Cells whose centre is above that surface are air, even if a pixel voted otherwise.
    z_center = (np.arange(int(DEPTH_M)) + 0.5)[:, None]
    above = z_center < surface_z[None, :]
    voted = np.where(above, AIR, voted)
    x_center = np.arange(int(WIDTH_M), dtype=np.float64) + 0.5
    z_center_1d = np.arange(int(DEPTH_M), dtype=np.float64) + 0.5
    return voted, x_center, z_center_1d, surface_z


def _properties(media: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vs = np.full(media.shape, np.nan, dtype=np.float32)
    vp = np.full(media.shape, np.nan, dtype=np.float32)
    rho = np.full(media.shape, np.nan, dtype=np.float32)
    for code, value in MEDIA_VS.items():
        vs[media == code] = value
        vp[media == code] = MEDIA_VP[code]
        rho[media == code] = MEDIA_RHO[code]
    vs[media == BEDROCK] = BEDROCK_VS
    vp[media == BEDROCK] = BEDROCK_VP
    rho[media == BEDROCK] = BEDROCK_RHO
    return vs, vp, rho


def _drop_fringe(media: np.ndarray) -> np.ndarray:
    """Give isolated colour-bar specks, and bedrock islands, to their neighbour.

    Media 2, 3, and 7 occur only as a few cells on colour contacts. Bedrock
    islands are the same contacts read as the dark fill. The half-space is
    the one large bedrock body and is left as drawn.
    """
    from scipy.ndimage import label

    media = media.copy()
    speck = np.isin(media, (2, 3, 7))
    if np.any(speck):
        nearest = distance_transform_edt(speck, return_distances=False, return_indices=True)
        media = np.where(speck, media[nearest[0], nearest[1]], media)
    bedrock = media == BEDROCK
    bodies, n_bodies = label(bedrock)
    if n_bodies > 1:
        sizes = np.bincount(bodies.ravel())
        sizes[0] = 0
        half_space = int(np.argmax(sizes))
        island = (bodies != 0) & (bodies != half_space)
        nearest = distance_transform_edt(island, return_distances=False, return_indices=True)
        media = np.where(island, media[nearest[0], nearest[1]], media)
    return media


def _write_h5(
    path: Path,
    media: np.ndarray,
    vs: np.ndarray,
    vp: np.ndarray,
    rho: np.ndarray,
    x_m: np.ndarray,
    z_m: np.ndarray,
    surface_z: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = np.array([name.encode("ascii") for name, _ in STATIONS])
    station_x = np.array([x for _, x in STATIONS], dtype=np.float64)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("vs", data=vs, compression="gzip")
        handle.create_dataset("vp", data=vp, compression="gzip")
        handle.create_dataset("rho", data=rho, compression="gzip")
        handle.create_dataset("media", data=media, compression="gzip")
        handle.create_dataset("x_m", data=x_m)
        handle.create_dataset("z_m", data=z_m)
        handle.create_dataset("surface_z_m", data=surface_z)
        handle.create_dataset("station_name", data=names)
        handle.create_dataset("station_x_m", data=station_x)
        handle.attrs["source"] = (
            "Peyrusse, Glinsky, Gélis, and Lanteri, Geophys. J. Int. 199, 315, 2014"
        )
        handle.attrs["doi"] = "10.1093/gji/ggu256"
        handle.attrs["digitized_from"] = "Figure 12"
        handle.attrs["parent_model"] = "Cerema 3-D Nice model, Bertrand et al. 2007, 10 m grid"
        handle.attrs["solve"] = "not run"
        handle.attrs["flat_surface"] = False
        handle.attrs["z_positive"] = "down"
        handle.attrs["axis_width_m"] = WIDTH_M
        handle.attrs["axis_depth_m"] = DEPTH_M
        handle.attrs["paper_calculation_depth_m"] = 75.0
        handle.attrs["cell_m"] = 1.0
        handle.attrs["air"] = "media 0, vs NaN"
        handle.attrs["bedrock"] = "media 255, Vs 1000, Vp 2449, rho 2100"
        handle.attrs["media_note"] = (
            "Colour bar is the media index. Vs, Vp, and rho are Table 3. "
            "Media 9 is absent. Media 2, 3, and 7 occur only as contact specks "
            "and were assigned to the neighbouring colour. Media 4 is present "
            "as a body on the eastern side of the basin, although the caption "
            "says it is absent from the 2-D profile. Colour 10 is the dark end "
            "of the bar and falls on the black contacts, so it is not a medium."
        )
        handle.attrs["damping"] = (
            "Paper uses Qp = Vp/10 and Qs = Vs/10 with a generalized Maxwell body. "
            "This file does not set Rayleigh zeta."
        )


def _write_png(
    path: Path,
    media: np.ndarray,
    surface_z: np.ndarray,
    colors: np.ndarray,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    # Index 0 air, then media 1..10, then bedrock in the last slot of a 12-entry map.
    display = np.zeros(media.shape, dtype=np.int16)
    display[media == AIR] = 0
    for code in range(1, 11):
        display[media == code] = code
    display[media == BEDROCK] = 11

    swatches = np.zeros((12, 3), dtype=np.float64)
    swatches[0] = (1.0, 1.0, 1.0)
    # colors[0] is media 10, colors[9] is media 1
    for code in range(1, 11):
        swatches[code] = colors[10 - code] / 255.0
    swatches[11] = (88.0 / 255.0, 88.0 / 255.0, 168.0 / 255.0)
    cmap = ListedColormap(np.clip(swatches, 0.0, 1.0))

    fig, ax = plt.subplots(figsize=(12.5, 3.4))
    ax.imshow(
        display,
        cmap=cmap,
        vmin=-0.5,
        vmax=11.5,
        interpolation="nearest",
        origin="upper",
        extent=(0.0, WIDTH_M, DEPTH_M, 0.0),
        aspect=5.0,
    )
    ax.plot(np.arange(surface_z.size) + 0.5, surface_z, color="black", linewidth=0.6)
    for name, x in STATIONS:
        z_top = float(surface_z[int(np.clip(round(x), 0, surface_z.size - 1))])
        ax.plot([x, x], [0.0, z_top], color="black", linewidth=0.6)
    top = ax.secondary_xaxis("top")
    top.set_xticks([x for _, x in STATIONS])
    top.set_xticklabels([name for name, _ in STATIONS])
    top.tick_params(length=3, labelsize=8)
    ax.set_xlim(0.0, WIDTH_M)
    ax.set_ylim(DEPTH_M, 0.0)
    ax.set_xlabel("Distance along profile (m)")
    ax.set_ylabel("Depth (m), vertical scale ×5")
    ax.set_title(
        "Peyrusse et al. (2014) Figure 12, digitized from the printed section"
    )
    present = [code for code in range(1, 11) if np.any(media == code)]
    handles = [
        Patch(
            facecolor=swatches[code],
            edgecolor="0.4",
            label=f"{code}   Vs {MEDIA_VS[code]:.0f}",
        )
        for code in present
        if code in MEDIA_VS
    ]
    handles.append(
        Patch(facecolor=swatches[11], edgecolor="0.4", label="bedrock   Vs 1000")
    )
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.55),
        ncol=min(6, len(handles)),
        frameon=False,
        fontsize=8,
    )
    fig.text(
        0.125,
        0.02,
        "Digitized Vs model, 1 m cells. No OpenSees solve. "
        "The figure axis runs to 80 m; the paper states a 75 m calculation depth. "
        "The free surface is the printed topography.",
        fontsize=7,
        color="0.25",
    )
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _record(
    media: np.ndarray,
    vs: np.ndarray,
    x_m: np.ndarray,
    surface_z: np.ndarray,
) -> dict:
    soil = (media != AIR) & (media != BEDROCK)
    thickness = soil.sum(axis=0).astype(np.int32)
    soil_x = x_m[thickness > 0]
    finite = vs[np.isfinite(vs)]
    meta = {
        "width_m": WIDTH_M,
        "depth_m": DEPTH_M,
        "encoder_cells": int(DEPTH_M),
        "flat_surface": False,
        "elastic_half_space": True,
        "vs_min": float(finite.min()),
        "vs_max": float(finite.max()),
        "impedance_ratio": float(BEDROCK_VS / MEDIA_VS[1]),
    }
    envelope = json.loads(ENVELOPE_PATH.read_text())["envelope"]
    flank = (x_m < 200.0) | (x_m > 1900.0)
    return {
        "geology_id": "nice_pey",
        "source": "Peyrusse, Glinsky, Gélis, and Lanteri, Geophys. J. Int. 199, 315, 2014",
        "doi": "10.1093/gji/ggu256",
        "digitized_from": "Figure 12",
        "parent_model": "Cerema 3-D Nice model, Bertrand et al. 2007, 10 m grid",
        "figure": "nice_pey.png",
        "grid": "nice_pey_vs.npz",
        "h5": "nice_pey.h5",
        "solve": "not run",
        "flat_surface": False,
        "z_positive": "down",
        "cell_m": 1.0,
        "axis_width_m": WIDTH_M,
        "axis_depth_m": DEPTH_M,
        "paper_calculation_depth_m": 75.0,
        "vertical_scale_on_figure": 5,
        "media": {
            str(code): {"vs": MEDIA_VS[code], "vp": MEDIA_VP[code], "rho": MEDIA_RHO[code]}
            for code in sorted(MEDIA_VS)
            if np.any(media == code)
        },
        "bedrock": {"media": BEDROCK, "vs": BEDROCK_VS, "vp": BEDROCK_VP, "rho": BEDROCK_RHO},
        "media_absent_as_beds": [2, 3, 7, 9],
        "stations_m": {name: x for name, x in STATIONS},
        "surface_z_m": {
            "min": float(np.nanmin(surface_z)),
            "median_flanks": float(np.nanmedian(surface_z[flank])),
            "max": float(np.nanmax(surface_z)),
        },
        "sediment_span_m": [float(soil_x[0]), float(soil_x[-1])],
        "soil_thickness_m": {
            "max": int(thickness.max()),
            "at_x_m": float(x_m[int(np.argmax(thickness))]),
        },
        "damping": "Paper uses Qp = Vp/10 and Qs = Vs/10. This folder does not set Rayleigh zeta.",
        "grid_sha256": _sha256(NPZ_PATH),
        "meta": meta,
        "eligibility": classify_section(meta, envelope),
    }


def main() -> None:
    image = np.asarray(Image.open(FIGURE).convert("RGB")).astype(np.float64)
    labels, _surface_row = _classify_pixels(image)
    media, x_m, z_m, surface_z = _majority_grid(labels)
    media = _drop_fringe(media)
    vs, vp, rho = _properties(media)
    OUT.mkdir(parents=True, exist_ok=True)
    names = np.array([name for name, _ in STATIONS])
    station_x = np.array([x for _, x in STATIONS], dtype=np.float64)
    np.savez_compressed(
        NPZ_PATH,
        vs=vs,
        vp=vp,
        rho=rho,
        media=media,
        x_m=x_m,
        z_m=z_m,
        surface_z_m=surface_z,
        station_name=names,
        station_x_m=station_x,
    )
    _write_h5(H5_PATH, media, vs, vp, rho, x_m, z_m, surface_z)
    _write_png(PNG_PATH, media, surface_z, _colorbar_colors(image))
    record = _record(media, vs, x_m, surface_z)
    JSON_PATH.write_text(json.dumps(record, indent=2) + "\n")

    print(f"grid {media.shape} surface {np.nanmin(surface_z):.2f}–{np.nanmax(surface_z):.2f} m")
    print(f"eligibility {record['eligibility']['tier']}: {record['eligibility']['reasons']}")
    print(OUT)


if __name__ == "__main__":
    main()
