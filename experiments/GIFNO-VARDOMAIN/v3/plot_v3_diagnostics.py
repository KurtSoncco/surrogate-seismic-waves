#!/usr/bin/env python3
"""Generate publication-grade diagnostic figures of g(x, f) and |TF_2D(x, f)| for SeisOperatorV3.

Produces paired figures (`<site>_g.png` and `<site>_tf2d.png`) for:
  - External real basins: Treasure Island (`ti`), Semblat Nice (`nice`), Peyrusse Nice (`nice_pey`)
  - Representative `manifold:val` sections (deep trough + strong lateral contrast)

Usage:
    .venv/bin/python experiments/GIFNO-VARDOMAIN/v3/plot_v3_diagnostics.py \
        --ckpt checkpoints/vardomain/v3_operator/tier1_a2a_warped_s0/best_model.pt \
        --cache data/vardomain/cache \
        --out-dir checkpoints/vardomain/v3_operator/tier1_a2a_warped_s0/figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm, TwoSlopeNorm

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
CASE7A_DIR = VARDOMAIN_DIR.parents[1] / "experiments" / "case7a"
for p in (str(VARDOMAIN_DIR), str(CASE7A_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from case7_crops import qvs_xi  # noqa: E402
from data import Cache, eval_records  # noqa: E402
from section_1d import RHO, outcrop_tf_rayleigh, rayleigh_coefficients  # noqa: E402
from v3.eval_v3 import _pearson, load_v3_checkpoint  # noqa: E402
from v3.physics_invariants import VS_REF_MPS, ZETA_REF  # noqa: E402
from v3.train_v3 import FastV3Dataset, collate_v3  # noqa: E402


def _edges(coord: np.ndarray, log: bool = False) -> np.ndarray:
    coord = np.asarray(coord, dtype=np.float64)
    edge = np.empty(coord.size + 1, dtype=np.float64)
    if log:
        edge[1:-1] = np.sqrt(coord[:-1] * coord[1:])
        edge[0] = coord[0] ** 2 / edge[1]
        edge[-1] = coord[-1] ** 2 / edge[-2]
    else:
        edge[1:-1] = 0.5 * (coord[:-1] + coord[1:])
        edge[0] = coord[0] - (edge[1] - coord[0])
        edge[-1] = coord[-1] + (coord[-1] - edge[-2])
    return edge


@torch.no_grad()
def predict_external(
    model,
    name: str,
    label: str,
    grid_path: Path,
    score_npz_path: Path,
    score_json_path: Path,
    rock_vs_cut: float,
    device: torch.device,
) -> dict:
    grid_blob = np.load(grid_path)
    vs = np.asarray(grid_blob["vs"], dtype=np.float64)
    rock = vs >= float(rock_vs_cut)
    xi_soil, xi_rock = qvs_xi(vs, rock)
    zeta = np.where(rock, xi_rock, xi_soil).astype(np.float64)

    meta = json.loads(score_json_path.read_text())
    f1, f2 = float(meta["f1_hz"]), float(meta["f2_hz"])
    sc = np.load(score_npz_path)
    freq = np.asarray(sc["freq"], dtype=np.float64)
    x_m = np.asarray(sc["x_m"], dtype=np.float64)
    tf_true = np.asarray(sc["tf_opensees"], dtype=np.float64)
    g_true = np.asarray(sc["g_true"], dtype=np.float64)
    g_p128 = np.asarray(sc["g_pred"], dtype=np.float64)

    log_true = np.log(np.maximum(tf_true, 1e-6))
    log_col = log_true - g_true
    tf_col = np.exp(log_col)
    tf_p128 = np.exp(log_col + g_p128)

    pad_m = 512
    nz, nx = vs.shape
    lv_np = np.pad(np.log(np.maximum(vs, 1.0) / VS_REF_MPS).astype(np.float32), ((0, 0), (pad_m, pad_m)), mode="edge")
    lz_np = np.pad(np.log(np.maximum(zeta, 1e-6) / ZETA_REF).astype(np.float32), ((0, 0), (pad_m, pad_m)), mode="edge")
    h_pad = ((nz + 15) // 16) * 16
    w_pad = ((lv_np.shape[1] + 15) // 16) * 16
    pl = (w_pad - lv_np.shape[1]) // 2
    pr = w_pad - lv_np.shape[1] - pl
    lv_t = torch.nn.functional.pad(torch.from_numpy(lv_np).unsqueeze(0).unsqueeze(0), (pl, pr, 0, h_pad - nz), mode="replicate")[0].to(device)
    lz_t = torch.nn.functional.pad(torch.from_numpy(lz_np).unsqueeze(0).unsqueeze(0), (pl, pr, 0, h_pad - nz), mode="replicate")[0].to(device)
    rm_t = torch.zeros(1, h_pad, w_pad, device=device, dtype=torch.float32)
    rm_t[:, :nz, :] = 1.0
    lf1_t = torch.tensor([float(np.log(max(f1, 1e-6)))], device=device, dtype=torch.float32)
    lf2_t = torch.tensor([float(np.log(max(f2, 1e-6)))], device=device, dtype=torch.float32)
    query = torch.tensor(x_m + float(pad_m + pl), dtype=torch.float32, device=device).unsqueeze(0)

    prior_t = torch.from_numpy(log_col.astype(np.float32)).unsqueeze(0).to(device)
    freq_t = torch.from_numpy(freq.astype(np.float32)).to(device)
    prior_c_t = None
    if model.readout_kind == "complex":
        cols = np.clip(np.round(x_m).astype(np.int64), 0, nx - 1)
        tf1d_c = np.empty((cols.size, freq.size), dtype=np.complex64)
        for j, col in enumerate(cols):
            a0, a1 = rayleigh_coefficients(zeta[:, col], f1, f2)
            tf1d_c[j] = outcrop_tf_rayleigh(freq, vs[:, col], a0, a1, dz=1.0, rho=RHO).astype(np.complex64)
        prior_c_t = torch.from_numpy(np.stack([tf1d_c.real, tf1d_c.imag], axis=-1).astype(np.float32)).unsqueeze(0).to(device)

    out = model.forward_fields(lv_t, lz_t, rm_t, lf1_t, lf2_t, query, prior_t, freq_t, prior_complex=prior_c_t)
    g_v3 = out["g_pred"][0].float().cpu().numpy()
    tf_v3 = np.exp(log_col + g_v3)

    return {
        "name": name,
        "label": label,
        "freq": freq,
        "x_m": x_m,
        "vs": vs,
        "tf_true": tf_true,
        "tf_col": tf_col,
        "tf_v3": tf_v3,
        "tf_p128": tf_p128,
        "g_true": g_true,
        "g_v3": g_v3,
        "g_p128": g_p128,
    }


@torch.no_grad()
def predict_manifold_samples(model, cache: Cache, device: torch.device, max_samples: int = 2) -> list[dict]:
    recs = [r for r in eval_records(cache, "val", families=(), positions=1) if r["kind"] == "section"]
    # Pick highest-variance g_true sections (preferring a trough and a non-trough if available)
    ds = FastV3Dataset(cache, recs, 0, jitter=False, return_complex=(model.readout_kind == "complex"))
    freq = np.asarray(cache.freq, dtype=np.float64)
    freq_t = torch.as_tensor(cache.freq, dtype=torch.float32, device=device)
    scored = []
    for idx, rec in enumerate(recs):
        item = ds[idx]
        g_true = (item["target"] - item["prior"]).numpy()
        std_g = float(np.std(g_true)) if g_true.size > 0 else 0.0
        scored.append((std_g, idx, rec))
    scored.sort(key=lambda t: t[0], reverse=True)

    chosen = []
    seen_feat = set()
    for _, idx, rec in scored:
        sec = cache.sections[int(rec["index"])]
        feat = str(getattr(sec, "feature", getattr(sec, "family", "section")))
        if feat not in seen_feat or len(chosen) < max_samples:
            chosen.append((idx, rec, feat, sec))
            seen_feat.add(feat)
        if len(chosen) >= max_samples:
            break

    packs = []
    for idx, rec, feat, sec in chosen:
        item = ds[idx]
        batch = collate_v3([item])
        lv = batch["log_vs"].to(device)
        lz = batch["log_zeta"].to(device)
        rm = batch["row_mask"].to(device)
        lf1 = batch["log_f1"].to(device)
        lf2 = batch["log_f2"].to(device)
        query = batch["query"].to(device)
        prior = batch["prior"].to(device)
        prior_c = batch["prior_c"].to(device) if batch["prior_c"] is not None else None

        out = model.forward_fields(lv, lz, rm, lf1, lf2, query, prior, freq_t, prior_complex=prior_c)
        valid = batch["valid"][0].numpy()
        g_v3 = out["g_pred"][0].float().cpu().numpy()[valid]
        log_col = batch["prior"][0].numpy()[valid]
        log_true = batch["target"][0].numpy()[valid]
        g_true = log_true - log_col

        vs = np.asarray(sec.vs, dtype=np.float64)
        # Reconstruct exact station x coordinates (query - pad_m)
        x_m = batch["query"][0].numpy()[valid] - float(ds.pad_m)
        sid = str(getattr(sec, "sample_id", f"sec_{rec['index']}"))
        packs.append({
            "name": f"manifold_{sid}",
            "label": f"Manifold Val: {sid} ({feat}, Lx={vs.shape[1]} m)",
            "freq": freq,
            "x_m": x_m,
            "vs": vs,
            "tf_true": np.exp(log_true),
            "tf_col": np.exp(log_col),
            "tf_v3": np.exp(log_col + g_v3),
            "tf_p128": None,
            "g_true": g_true,
            "g_v3": g_v3,
            "g_p128": None,
        })
    return packs


def _stats(tf_pred: np.ndarray, tf_true: np.ndarray, freq: np.ndarray, lo: float, hi: float) -> tuple[float, float]:
    m = (freq >= lo) & (freq <= hi)
    lp = np.log(np.maximum(tf_pred[:, m], 1e-6))
    lt = np.log(np.maximum(tf_true[:, m], 1e-6))
    return float(np.mean(np.abs(lp - lt))), _pearson(lp, lt)


def plot_g_figure(pack: dict, out_path: Path, model_tag: str = "v3 Arm A2a") -> None:
    freq, x, vs = pack["freq"], pack["x_m"], pack["vs"]
    f_edge, x_edge = _edges(freq, log=True), _edges(x)
    has_p128 = pack["g_p128"] is not None

    mid_v3_l1, mid_v3_r = _stats(pack["tf_v3"], pack["tf_true"], freq, 0.4, 2.5)
    ov_v3_l1, ov_v3_r = _stats(pack["tf_v3"], pack["tf_true"], freq, 0.1, 10.0)
    mid_col_l1, _ = _stats(pack["tf_col"], pack["tf_true"], freq, 0.4, 2.5)

    fig, axes = plt.subplots(
        2, 3, figsize=(14.5, 7.6),
        gridspec_kw={"height_ratios": [1.35, 1.0], "hspace": 0.38, "wspace": 0.28},
    )
    fig.suptitle(
        f"{pack['label']} — 2D Amplification Factor g(x, f) = log|TF_2D| − log|TF_1D|   "
        f"({model_tag}: mid L1={mid_v3_l1:.4f}, r={mid_v3_r:.3f}; overall L1={ov_v3_l1:.4f}, r={ov_v3_r:.3f})",
        fontsize=11.5, fontweight="bold", y=0.98,
    )

    norm_g = TwoSlopeNorm(vmin=-0.8, vcenter=0.0, vmax=0.8)
    panels = [
        (axes[0, 0], pack["g_true"], "OpenSees Truth g(x, f)"),
        (axes[0, 1], pack["g_v3"], f"{model_tag} Predicted g(x, f)"),
    ]
    if has_p128:
        mid_p_l1, mid_p_r = _stats(pack["tf_p128"], pack["tf_true"], freq, 0.4, 2.5)
        panels.append((axes[0, 2], pack["g_p128"], f"Frozen P128n128 g (mid L1={mid_p_l1:.4f}, r={mid_p_r:.3f})"))
    else:
        panels.append((axes[0, 2], pack["g_v3"] - pack["g_true"], f"Error: {model_tag} − OpenSees"))

    for ax, field, title in panels:
        im = ax.pcolormesh(x_edge, f_edge, np.asarray(field).T, norm=norm_g, cmap="RdBu_r", shading="flat")
        ax.set_yscale("log")
        ax.set_ylim(0.15, 10.0)
        ax.set_xlim(x[0], x[-1])
        ax.axhline(0.4, color="0.2", lw=0.7, ls=":")
        ax.axhline(2.5, color="0.2", lw=0.7, ls=":")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("Frequency (Hz)")
    cbar = fig.colorbar(im, ax=axes[0, :], fraction=0.018, pad=0.015)
    cbar.set_label("g = log|TF_2D| − log|TF_1D|")

    # Bottom-left: spatial mid-band error along x
    band = (freq >= 0.4) & (freq <= 2.5)
    log_t = np.log(np.maximum(pack["tf_true"], 1e-6))
    log_c = np.log(np.maximum(pack["tf_col"], 1e-6))
    log_v = np.log(np.maximum(pack["tf_v3"], 1e-6))

    ax = axes[1, 0]
    ax.plot(x, np.mean(np.abs(log_c[:, band] - log_t[:, band]), axis=1), color="black", lw=1.4, ls=":", label=f"1D column ({mid_col_l1:.4f})")
    if has_p128:
        log_p = np.log(np.maximum(pack["tf_p128"], 1e-6))
        mid_p_l1, _ = _stats(pack["tf_p128"], pack["tf_true"], freq, 0.4, 2.5)
        ax.plot(x, np.mean(np.abs(log_p[:, band] - log_t[:, band]), axis=1), color="#0072B2", lw=1.3, ls="--", label=f"P128n128 ({mid_p_l1:.4f})")
    ax.plot(x, np.mean(np.abs(log_v[:, band] - log_t[:, band]), axis=1), color="#D55E00", lw=1.7, label=f"{model_tag} ({mid_v3_l1:.4f})")
    ax.set_xlim(x[0], x[-1])
    ax.set_xlabel("x (m)")
    ax.set_ylabel("Mean |log|TF| err|, 0.4–2.5 Hz")
    ax.set_title("Spatial Mid-Band Error Profile", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    # Bottom-middle: frequency-resolved error curve
    ax = axes[1, 1]
    ax.semilogx(freq, np.mean(np.abs(log_c - log_t), axis=0), color="black", lw=1.4, ls=":", label="1D column")
    if has_p128:
        ax.semilogx(freq, np.mean(np.abs(log_p - log_t), axis=0), color="#0072B2", lw=1.3, ls="--", label="P128n128")
    ax.semilogx(freq, np.mean(np.abs(log_v - log_t), axis=0), color="#D55E00", lw=1.7, label=model_tag)
    ax.axvline(0.4, color="0.4", lw=0.7, ls=":")
    ax.axvline(2.5, color="0.4", lw=0.7, ls=":")
    ax.set_xlim(0.15, 10.0)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Station-Mean |log|TF| err|")
    ax.set_title("Error vs Frequency (All Stations)", fontsize=10)
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Bottom-right: Vs section
    ax = axes[1, 2]
    z_edge = np.arange(vs.shape[0] + 1)
    x_vs = np.linspace(x[0], x[-1], vs.shape[1] + 1)
    vs_im = ax.pcolormesh(x_vs, z_edge, vs, norm=LogNorm(vmin=max(float(vs.min()), 50.0), vmax=float(vs.max())), cmap="cividis", shading="flat")
    ax.set_ylim(vs.shape[0], 0)
    ax.set_xlim(x[0], x[-1])
    ax.set_xlabel("x (m)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("Shear-Wave Velocity Section Vs(x, z)", fontsize=10)
    fig.colorbar(vs_im, ax=ax, fraction=0.046, pad=0.03).set_label("Vs (m/s)")

    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_tf2d_figure(pack: dict, out_path: Path, model_tag: str = "v3 Arm A2a") -> None:
    freq, x = pack["freq"], pack["x_m"]
    f_edge, x_edge = _edges(freq, log=True), _edges(x)
    has_p128 = pack["tf_p128"] is not None

    n_cols = 4 if has_p128 else 3
    fig = plt.figure(figsize=(3.9 * n_cols + 0.8, 7.6))
    gs = fig.add_gridspec(2, n_cols, height_ratios=[1.3, 1.0], hspace=0.40, wspace=0.26)
    fig.suptitle(
        f"{pack['label']} — 2D Surface/Outcrop Transfer Function |TF_2D(x, f)| & Station Spectra",
        fontsize=11.5, fontweight="bold", y=0.98,
    )

    fields = [
        (pack["tf_true"], "OpenSees Truth |TF_2D|"),
        (pack["tf_col"], "1D Column Baseline |TF_1D|"),
        (pack["tf_v3"], f"{model_tag} |TF_2D|"),
    ]
    if has_p128:
        fields.append((pack["tf_p128"], "Frozen P128n128 |TF_2D|"))

    # Choose 3 interesting station indices: left basin edge/flank (~22%), peak |g| or center (~50%), right slope (~72%)
    g_energy = np.mean(np.abs(pack["g_true"]), axis=1)
    idx_peak = int(np.argmax(g_energy))
    idx_left = max(0, int(0.22 * (x.size - 1)))
    idx_right = min(x.size - 1, int(0.75 * (x.size - 1)))
    station_idxs = sorted({idx_left, idx_peak, idx_right})
    while len(station_idxs) < 3:
        station_idxs.append(min(x.size - 1, station_idxs[-1] + max(1, x.size // 5)))
    station_idxs = station_idxs[:3]

    norm_tf = LogNorm(vmin=0.2, vmax=6.0)
    top_axes = []
    for c, (field, title) in enumerate(fields):
        ax = fig.add_subplot(gs[0, c], sharey=top_axes[0] if top_axes else None)
        top_axes.append(ax)
        im = ax.pcolormesh(x_edge, f_edge, np.maximum(field, 1e-3).T, norm=norm_tf, cmap="magma", shading="flat")
        ax.set_yscale("log")
        ax.set_ylim(0.15, 10.0)
        ax.set_xlim(x[0], x[-1])
        ax.axhline(0.4, color="white", lw=0.6, ls=":", alpha=0.8)
        ax.axhline(2.5, color="white", lw=0.6, ls=":", alpha=0.8)
        for s_i, st in enumerate(station_idxs):
            ax.axvline(x[st], color="#56B4E9", lw=0.8, ls="--", alpha=0.85)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("x (m)")
        if c == 0:
            ax.set_ylabel("Frequency (Hz)")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
    cbar = fig.colorbar(im, ax=top_axes, fraction=0.018, pad=0.015)
    cbar.set_label("|TF(x, f)|")

    # Bottom row: 3 station spectra spanning the full width
    bot_gs = gs[1, :].subgridspec(1, 3, wspace=0.25)
    for k, st in enumerate(station_idxs):
        ax = fig.add_subplot(bot_gs[0, k])
        ax.semilogx(freq, pack["tf_true"][st], color="black", lw=2.0, label="OpenSees truth")
        ax.semilogx(freq, pack["tf_col"][st], color="0.45", lw=1.3, ls=":", label="1D column")
        if has_p128:
            ax.semilogx(freq, pack["tf_p128"][st], color="#0072B2", lw=1.3, ls="--", label="P128n128")
        ax.semilogx(freq, pack["tf_v3"][st], color="#D55E00", lw=1.8, label=model_tag)
        ax.axvspan(0.4, 2.5, color="0.93", alpha=0.55, zorder=0)
        ax.set_xlim(0.15, 10.0)
        ymax = max(float(np.max(pack["tf_true"][st])), float(np.max(pack["tf_v3"][st])), float(np.max(pack["tf_col"][st])))
        ax.set_ylim(0.0, min(max(ymax * 1.15, 2.5), 14.0))
        tag = " (max 2D |g|)" if st == idx_peak else ""
        ax.set_title(f"Station x = {x[st]:.0f} m{tag}", fontsize=9.8)
        ax.set_xlabel("Frequency (Hz)")
        if k == 0:
            ax.set_ylabel("|TF(f)|")
        ax.grid(alpha=0.25, which="both")
        if k == 0:
            ax.legend(frameon=False, fontsize=8, loc="upper right")

    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tag", type=str, default="v3 Arm A2a")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_v3_checkpoint(args.ckpt, device)
    cache = Cache(args.cache, include_troughs=True)

    ext_root = VARDOMAIN_DIR / "external" / "grids"
    ext_specs = (
        ("ti", "Treasure Island (Zero-Shot External)", ext_root / "ti_center_vs.npz", ext_root / "ti_run" / "score.npz", ext_root / "ti_run" / "score.json", 760.0),
        ("nice", "Semblat Nice Basin (Zero-Shot External)", ext_root / "nice_vs.npz", ext_root / "nice_run" / "nice_score.npz", ext_root / "nice_run" / "nice_score.json", 1399.0),
        ("nice_pey", "Peyrusse Nice Basin — H=0 Flank Diagnostic", ext_root / "nice_pey" / "section_1500.npz", ext_root / "nice_pey" / "run" / "score.npz", ext_root / "nice_pey" / "run" / "score.json", 999.0),
    )

    packs: list[dict] = []
    for name, label, gp, sp, jp, cut in ext_specs:
        if gp.is_file() and sp.is_file() and jp.is_file():
            packs.append(predict_external(model, name, label, gp, sp, jp, cut, device))

    packs.extend(predict_manifold_samples(model, cache, device, max_samples=2))

    written = []
    for pack in packs:
        g_path = args.out_dir / f"{pack['name']}_g.png"
        tf_path = args.out_dir / f"{pack['name']}_tf2d.png"
        plot_g_figure(pack, g_path, model_tag=args.tag)
        plot_tf2d_figure(pack, tf_path, model_tag=args.tag)
        written.extend([str(g_path), str(tf_path)])
        print(f"wrote {g_path.name} and {tf_path.name}", flush=True)

    (args.out_dir / "manifest.json").write_text(json.dumps({"ckpt": str(args.ckpt), "figures": written}, indent=2) + "\n")


if __name__ == "__main__":
    main()
