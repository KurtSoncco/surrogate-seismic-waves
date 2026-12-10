"""OpenSees on the Nice grid, scored with P128n128.

The network returns only g. The surface spectrum it is scored on is
|TF| = |TF_column| exp(g). The comparison is that spectrum against the
OpenSees surface / outcrop label. The column by itself is not a result.

    python -m external.run_nice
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

HERE = Path(__file__).resolve().parent
VARDOMAIN = HERE.parent
REPO = VARDOMAIN.parents[1]
CASE7A = REPO / "experiments" / "case7a"
CKPT = REPO / "checkpoints" / "vardomain" / "v2_ablations" / "P128n128"
for path in (str(VARDOMAIN), str(CASE7A)):
    if path not in sys.path:
        sys.path.insert(0, path)

from case7_crops import qvs_xi, soil_quarter_wave_hz  # noqa: E402
from dense_labels import _ttf  # noqa: E402
from encoding import encode, query_columns  # noqa: E402
from labels import seiskit_input_acceleration, tf_over_input  # noqa: E402
from model import load_vardomain_state, model_from_config  # noqa: E402
from external.nice_section import (  # noqa: E402
    DX_M,
    VS_ROCK_MPS,
    VS_SOIL_MPS,
    file_sha256,
    vs_grid,
)
from plot_results import SCALE, WINDOW_S  # noqa: E402
from run_sections import PAD_M, simulate_fields  # noqa: E402
from section_1d import RHO, rayleigh_xi_target, surface_over_outcrop  # noqa: E402
from section_generator import MOTION_FREQ_HZ, RAYLEIGH_F2_OVER_F1  # noqa: E402

OUT = HERE / "grids" / "nice_run"
STRIDE_M = 20
BANDS = (("0.4-2.5", 0.4, 2.5), ("2.5-10", 2.5, 10.0), ("0.1-10", 0.1, 10.0))


def _row(vs: np.ndarray, *, duration_s: float = 100.0) -> dict:
    rock_vs = VS_SOIL_MPS
    deepest = int(np.argmax((vs <= rock_vs).sum(axis=0)))
    f0 = soil_quarter_wave_hz(vs[:, deepest], rock_vs)
    f1 = max(0.2, f0)
    return {
        "sample_id": "nice",
        "source_sha256": file_sha256(HERE / "grids" / "nice_vs.npz"),
        "lx_m": float(vs.shape[1] * DX_M),
        "depth_m": float(vs.shape[0] * DX_M),
        "soil_thickness_m": float((vs[:, deepest] <= rock_vs).sum() * DX_M),
        "damping_family": "qvs",
        "zeta_soil": 0.05,
        "zeta_rock": 0.005,
        "rayleigh_f1_hz": f1,
        "rayleigh_f2_hz": RAYLEIGH_F2_OVER_F1 * f1,
        "motion_freq_hz": MOTION_FREQ_HZ,
        "f0_hz": f0,
        "deepest_x_m": float(deepest * DX_M),
        "duration_s": float(duration_s),
        "density_kg_m3": 2000.0,
    }


def _solve(vs: np.ndarray, row: dict, *, duration_s: float = 100.0) -> Path:
    rock = vs >= VS_ROCK_MPS - 1.0
    xi_soil, xi_rock = qvs_xi(vs, rock)
    zeta = np.where(rock, xi_rock, xi_soil).astype(np.float64)
    return simulate_fields(vs, zeta, rock.astype(np.float64), row, OUT, duration_s=float(duration_s), pad_m=PAD_M)


def _load_fp32(device: torch.device):
    ck = torch.load(CKPT / "best_model.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    pca_mean = pca_components = None
    if cfg.get("depth_pca"):
        pca_mean = np.load(CKPT / "pca_mean.npy")
        pca_components = np.load(CKPT / "pca_components.npy")
    model = model_from_config(
        cfg, np.load(CKPT / "pod_modes.npy"), np.load(CKPT / "pod_mean.npy"), pca_mean, pca_components,
    )
    load_vardomain_state(model, ck["state_dict"])
    model.to(device).eval()
    return model


def _interior(path: Path) -> dict:
    import h5py
    from applied_damping import applied_zeta

    with h5py.File(path, "r") as handle:
        params = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in handle["params"].attrs.items()}
        surface = handle["recorders/accel/surface"]
        x_nodes = np.asarray(surface.attrs["x_m"], dtype=np.float64)
        pad = float(params["pad_m"])
        interior = float(params["lx_interior_m"])
        keep = (x_nodes >= pad - 1e-6) & (x_nodes < pad + interior - 1e-6)
        nodes = np.flatnonzero(keep)
        step = max(1, int(round(STRIDE_M / float(handle["grid"].attrs["dx"]))))
        nodes = nodes[::step]
        acc = np.asarray(surface[:, nodes], dtype=np.float64)
        vs_full = np.asarray(handle["Vs_realization_2D"][:], dtype=np.float64)
        zeta_full = applied_zeta(handle)
        time = np.asarray(handle["recorders/accel/time"][:], dtype=np.float64)
        dx = float(handle["grid"].attrs["dx"])
    # Element columns are one shorter than surface nodes. Use the node on the left.
    cols = np.minimum(nodes, vs_full.shape[1] - 1)
    return {
        "x_local_m": x_nodes[nodes] - pad,
        "acc": acc,
        "time": time,
        "vs": vs_full[:, cols],
        "zeta": zeta_full[:, cols],
        "vs_section": vs_full[:, int(round(pad / dx)) : int(round((pad + interior) / dx))],
        "zeta_section": zeta_full[:, int(round(pad / dx)) : int(round((pad + interior) / dx))],
        "f1": float(params["damping_freq_first"]),
        "f2": float(params["damping_freq_second"]),
        "motion": float(handle_motion(path)),
        "ricker": str(params.get("ricker_is", "acceleration")),
    }


def handle_motion(path: Path) -> float:
    import h5py

    with h5py.File(path, "r") as handle:
        return float(handle["grid"].attrs["motion_freq"])


def _band_l1(a: np.ndarray, b: np.ndarray, freq: np.ndarray, lo: float, hi: float) -> float:
    band = (freq >= lo) & (freq <= hi)
    return float(np.mean(np.abs(a[:, band] - b[:, band])))


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel() - a.ravel().mean()
    b = b.ravel() - b.ravel().mean()
    den = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return float(np.sum(a * b) / den) if den else 0.0


def score(h5: Path) -> dict:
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
    tf_column = np.empty_like(truth)
    for j in range(truth.shape[0]):
        xi = np.stack([rayleigh_xi_target(freq, z, mesh["f1"], mesh["f2"]) for z in mesh["zeta"][:, j]])
        tf_column[j] = surface_over_outcrop(freq, mesh["vs"][:, j], dz=1.0, xi=xi, rho=RHO)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_fp32(device)
    vs, zeta = mesh["vs_section"], mesh["zeta_section"]
    enc = torch.from_numpy(encode("metric", vs, zeta, vs.shape[0], f1_hz=mesh["f1"], f2_hz=mesh["f2"])).unsqueeze(0)
    query = torch.tensor(query_columns("metric", mesh["x_local_m"], vs.shape[1]), dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        g_pred = model(enc.to(device), query.to(device)).float().cpu().numpy()[0]
    pred = tf_column * np.exp(g_pred)
    g_true = np.log(np.maximum(truth, 1e-6)) - np.log(np.maximum(tf_column, 1e-6))
    log_p = np.log(np.maximum(pred, 1e-6))
    log_t = np.log(np.maximum(truth, 1e-6))
    bands = {}
    for name, lo, hi in BANDS:
        band = (freq >= lo) & (freq <= hi)
        bands[name] = {
            "log_l1": _band_l1(log_p, log_t, freq, lo, hi),
            "pearson_log": _pearson(log_p[:, band], log_t[:, band]),
            "g_l1": _band_l1(g_pred, g_true, freq, lo, hi),
        }
    record = {
        "checkpoint": str(CKPT),
        "dtype": "float32",
        "device": str(device),
        "n_stations": int(truth.shape[0]),
        "stride_m": STRIDE_M,
        "f1_hz": mesh["f1"],
        "f2_hz": mesh["f2"],
        "bands": bands,
        "comparison": "P128n128 |TF| = |TF_column| exp(g) against OpenSees surface/outcrop",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT / "nice_score.npz",
        freq=freq,
        x_m=mesh["x_local_m"],
        tf_opensees=truth,
        tf_operator=pred,
        g_pred=g_pred,
        g_true=g_true,
    )
    (OUT / "nice_score.json").write_text(json.dumps(record, indent=2) + "\n")
    _figure(freq, mesh["x_local_m"], truth, pred, g_pred, g_true)
    return record


def _figure(freq, x, truth, pred, g_pred, g_true) -> None:
    # Local x of the 65 m peak, the saddle, and the 34 m peak on this crop.
    wanted = (491.0, 1036.0, 1529.0)
    rows = [int(np.argmin(np.abs(x - w))) for w in wanted]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for row, name in zip(rows, ("west 65 m", "saddle", "east 34 m")):
        axes[0].loglog(freq, np.maximum(truth[row], 1e-3), lw=1.4, label=f"OpenSees {name}")
        axes[0].loglog(freq, np.maximum(pred[row], 1e-3), lw=1.2, ls="--", label=f"operator {name}")
    axes[0].set_xlim(0.1, 10)
    axes[0].set_xlabel("Hz")
    axes[0].set_ylabel("|TF|")
    axes[0].legend(fontsize=6, frameon=False, ncol=2)
    band = (freq >= 0.4) & (freq <= 2.5)
    axes[1].plot(x, np.mean(np.abs(g_true[:, band]), axis=1), color="black", lw=1.4, label="|g| OpenSees")
    axes[1].plot(x, np.mean(np.abs(g_pred[:, band]), axis=1), color="#D55E00", lw=1.4, label="|g| operator")
    axes[1].set_xlabel("x (m)")
    axes[1].set_ylabel("mean |g|, 0.4–2.5 Hz")
    axes[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "nice_opensees_vs_operator.png", dpi=140)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    grid = vs_grid()
    row = _row(grid["vs"])
    dest = OUT / "h5" / "nice.h5"
    from run_sections import h5_ok

    if not h5_ok(dest):
        print(json.dumps({k: row[k] for k in ("f0_hz", "rayleigh_f1_hz", "rayleigh_f2_hz", "deepest_x_m")}), flush=True)
        wrote = _solve(grid["vs"], row)
        print(f"wrote {wrote}", flush=True)
    record = score(dest if dest.is_file() else OUT / "h5" / "nice.h5")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
