"""Same Nice figures for any padded OpenSees H5: g maps, and the three |TF| fields.

    python -m external.section_figures H5 OUT_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm, TwoSlopeNorm

from encoding import encode, query_columns
from external.run_nice import (
    BANDS,
    SCALE,
    STRIDE_M,
    _band_l1,
    _interior,
    _load_fp32,
    _pearson,
)
from labels import seiskit_input_acceleration, tf_over_input
from dense_labels import _ttf
from plot_results import WINDOW_S
from section_1d import RHO, rayleigh_xi_target, surface_over_outcrop


def _edges(coord: np.ndarray, log: bool = False) -> np.ndarray:
    edge = np.empty(coord.size + 1)
    if log:
        edge[1:-1] = np.sqrt(coord[:-1] * coord[1:])
        edge[0] = coord[0] ** 2 / edge[1]
        edge[-1] = coord[-1] ** 2 / edge[-2]
    else:
        edge[1:-1] = 0.5 * (coord[:-1] + coord[1:])
        edge[0] = coord[0] - (edge[1] - coord[0])
        edge[-1] = coord[-1] + (coord[-1] - edge[-2])
    return edge


def forward(h5: Path) -> dict:
    mesh = _interior(h5)
    dt = float(mesh["time"][1] - mesh["time"][0])
    freq, raw = tf_over_input(
        mesh["acc"],
        seiskit_input_acceleration(mesh["motion"], 0.5, mesh["time"], mesh["ricker"]),
        dt,
        _ttf(),
        window_s=WINDOW_S,
    )
    truth = raw / SCALE
    column = np.empty_like(truth)
    for j in range(truth.shape[0]):
        xi = np.stack([rayleigh_xi_target(freq, z, mesh["f1"], mesh["f2"]) for z in mesh["zeta"][:, j]])
        column[j] = surface_over_outcrop(freq, mesh["vs"][:, j], dz=1.0, xi=xi, rho=RHO)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_fp32(device)
    vs, zeta = mesh["vs_section"], mesh["zeta_section"]
    enc = torch.from_numpy(encode("metric", vs, zeta, vs.shape[0], f1_hz=mesh["f1"], f2_hz=mesh["f2"])).unsqueeze(0)
    query = torch.tensor(query_columns("metric", mesh["x_local_m"], vs.shape[1]), dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        g_pred = model(enc.to(device), query.to(device)).float().cpu().numpy()[0]
    pred = column * np.exp(g_pred)
    g_true = np.log(np.maximum(truth, 1e-6)) - np.log(np.maximum(column, 1e-6))
    return {
        "freq": freq,
        "x_m": mesh["x_local_m"],
        "tf_opensees": truth,
        "tf_column": column,
        "tf_operator": pred,
        "g_pred": g_pred,
        "g_true": g_true,
        "vs": vs,
        "f1": mesh["f1"],
        "f2": mesh["f2"],
        "device": str(device),
    }


def _metrics(pack: dict) -> dict:
    freq = pack["freq"]
    log_p = np.log(np.maximum(pack["tf_operator"], 1e-6))
    log_t = np.log(np.maximum(pack["tf_opensees"], 1e-6))
    log_c = np.log(np.maximum(pack["tf_column"], 1e-6))
    bands = {}
    for name, lo, hi in BANDS:
        band = (freq >= lo) & (freq <= hi)
        bands[name] = {
            "operator_log_l1": _band_l1(log_p, log_t, freq, lo, hi),
            "column_log_l1": _band_l1(log_c, log_t, freq, lo, hi),
            "pearson_operator": _pearson(log_p[:, band], log_t[:, band]),
            "pearson_column": _pearson(log_c[:, band], log_t[:, band]),
        }
    return {
        "dtype": "float32",
        "device": pack["device"],
        "n_stations": int(pack["x_m"].size),
        "stride_m": STRIDE_M,
        "f1_hz": pack["f1"],
        "f2_hz": pack["f2"],
        "bands": bands,
        "comparison": "P128n128 |TF| = |TF_column| exp(g) against OpenSees surface/outcrop",
    }


def _g_figure(path: Path, pack: dict) -> None:
    freq, x = pack["freq"], pack["x_m"]
    vs = pack["vs"]
    f_edge, x_edge = _edges(freq, log=True), _edges(x)
    band = (freq >= 0.4) & (freq <= 2.5)
    col_err = np.mean(np.abs(pack["g_true"][:, band]), axis=1)
    op_err = np.mean(
        np.abs(np.log(np.maximum(pack["tf_operator"][:, band], 1e-6)) - np.log(np.maximum(pack["tf_opensees"][:, band], 1e-6))),
        axis=1,
    )
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.8), gridspec_kw={"height_ratios": [1.45, 1.0], "hspace": 0.42, "wspace": 0.28})
    norm = TwoSlopeNorm(vmin=-0.8, vcenter=0.0, vmax=0.8)
    for ax, field, title in ((axes[0, 0], pack["g_true"], "OpenSees g"), (axes[0, 1], pack["g_pred"], "Operator g")):
        im = ax.pcolormesh(x_edge, f_edge, np.asarray(field).T, norm=norm, cmap="RdBu_r", shading="flat")
        ax.set_yscale("log")
        ax.set_ylim(0.2, 10)
        ax.set_xlim(0, x[-1])
        ax.axhline(0.4, color="0.25", lw=0.7, ls=":")
        ax.axhline(2.5, color="0.25", lw=0.7, ls=":")
        ax.set_title(title)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("Hz")
    cbar = fig.colorbar(im, ax=axes[0, :], fraction=0.025, pad=0.02)
    cbar.set_label("g = log|TF| − log|TF column|")
    ax = axes[1, 0]
    ax.plot(x, col_err, color="black", lw=1.6, label="column")
    ax.plot(x, op_err, color="#D55E00", lw=1.6, label="operator")
    ax.set_xlim(0, x[-1])
    ax.set_xlabel("x (m)")
    ax.set_ylabel("mean |log| error, 0.4–2.5 Hz")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Error against OpenSees")
    ax = axes[1, 1]
    z_edge = np.arange(vs.shape[0] + 1)
    x_vs = np.linspace(0, x[-1] + (x[1] - x[0]) if x.size > 1 else 1.0, vs.shape[1] + 1)
    vs_im = ax.pcolormesh(x_vs, z_edge, vs, norm=LogNorm(vmin=max(vs.min(), 1.0), vmax=vs.max()), cmap="cividis", shading="flat")
    ax.set_ylim(vs.shape[0], 0)
    ax.set_xlim(0, x[-1])
    ax.set_xlabel("x (m)")
    ax.set_ylabel("depth (m)")
    ax.set_title("Submitted Vs section")
    fig.colorbar(vs_im, ax=ax, fraction=0.046, pad=0.04).set_label("Vs (m/s)")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _tf_figure(path: Path, pack: dict) -> None:
    freq, x = pack["freq"], pack["x_m"]
    f_edge, x_edge = _edges(freq, log=True), _edges(x)
    fields = ((pack["tf_opensees"], "OpenSees"), (pack["tf_column"], "1D column"), (pack["tf_operator"], "Operator"))
    norm = LogNorm(vmin=0.2, vmax=6.0)
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.2), sharey=True, constrained_layout=True)
    for ax, (field, title) in zip(axes, fields):
        im = ax.pcolormesh(x_edge, f_edge, np.maximum(field, 1e-3).T, norm=norm, cmap="magma", shading="flat")
        ax.set_yscale("log")
        ax.set_ylim(0.2, 10)
        ax.set_xlim(0, x[-1])
        ax.axhline(0.4, color="white", lw=0.6, ls=":", alpha=0.8)
        ax.axhline(2.5, color="white", lw=0.6, ls=":", alpha=0.8)
        ax.set_title(title)
        ax.set_xlabel("x (m)")
    axes[0].set_ylabel("Hz")
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02).set_label("|TF|")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    h5 = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    pack = forward(h5)
    record = _metrics(pack)
    np.savez(
        out / "score.npz",
        freq=pack["freq"],
        x_m=pack["x_m"],
        tf_opensees=pack["tf_opensees"],
        tf_column=pack["tf_column"],
        tf_operator=pack["tf_operator"],
        g_pred=pack["g_pred"],
        g_true=pack["g_true"],
    )
    (out / "score.json").write_text(json.dumps(record, indent=2) + "\n")
    _g_figure(out / "g_and_column.png", pack)
    _tf_figure(out / "tf_three.png", pack)
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
