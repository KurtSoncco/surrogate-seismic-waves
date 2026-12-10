#!/usr/bin/env python3
"""Part 1 Experiments: 2D TF Heatmaps, Center-Station SoP (Toro/Passeri/Pretell/Dmult),
Width (<500 / 500 / >500 m) & CoV (CoV=0 vs High CoV) Stratification, and Latent-Space Coverage.

Strictly follows NOMENCLATURE.md:
  - TF-only scope (|TF(f)| and |TF(x, f)|; no Sa).
  - Delta_TF(x, f) = ln(|TF_2D(x, f)| / |TF_1D(x, f)|) at co-located x.
  - eps_Delta(x, f) = Delta_TF_hat - Delta_TF.
  - Crameri 2D colormaps (batlow, lajolla, vik, broc) & Okabe-Ito 1D palette.
  - 190 mm double-column width, 600 DPI PNG + vector PDF (fonttype=42), no suptitles.
"""

from __future__ import annotations

import argparse
import csv
import sys
import warnings
from pathlib import Path

import cmcrameri.cm as cmc
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import anderson_ksamp, kendalltau, spearmanr
from sklearn.manifold import TSNE, trustworthiness
import torch
from torch.utils.data import DataLoader

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
REPO = VARDOMAIN_DIR.parents[1]
CASE7A_DIR = REPO / "experiments" / "case7a"
for _p in (str(VARDOMAIN_DIR), str(CASE7A_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data import Cache, eval_records  # noqa: E402
from v3.eval_expanded_suite import CENTER_STATION, konno_ohmachi_matrix  # noqa: E402
from v3.eval_v3 import BANDS, _pearson, load_v3_checkpoint  # noqa: E402
from v3.physics_invariants import resolved_frequency_mask  # noqa: E402
from v3.plot_v3_diagnostics import _edges  # noqa: E402
from v3.train_v3 import FastV3Dataset, collate_v3  # noqa: E402

BOX_PART1_ROOT = Path("/mnt/box/GIG Lab - UC Berkeley/Projects/Neural Operator/sdee_paper/part_1")
SCRATCH_PART1_OUT = VARDOMAIN_DIR / "analysis" / "part1_scratch"

MM_TO_IN = 1.0 / 25.4
W_DOUBLE = 190.0 * MM_TO_IN

# Okabe-Ito palette + distinct linestyles/markers per NOMENCLATURE.md
STYLE_1D: dict[str, tuple[str, str, str | None, float]] = {
    "2D OpenSees FE": ("#000000", "-", None, 1.3),
    "1D Elastic Col": ("#7F7F7F", "--", None, 0.9),
    "toro": ("#E69F00", "-.", None, 0.9),
    "passeri": ("#CC79A7", ":", None, 0.95),
    "pretell_500m": ("#009E73", "-", "^", 0.85),
    "pretell_200m": ("#56B4E9", "-", None, 0.85),
    "pretell_1000m": ("#00664B", "-", None, 0.85),
    "dmult_3x": ("#882255", (0, (3, 1, 1, 1)), "D", 0.9),
    "dmult_6x": ("#AA4499", (0, (1, 1)), "d", 0.9),
    "GSR-ResNO (IID-500m)": ("#332288", "--", "v", 1.05),
    "GSR-ResNO (IID-500+pads)": ("#44AA99", "--", "P", 1.05),
    "GSR-ResNO (IID-LocalScale)": ("#0072B2", "-", "o", 1.20),
    "GSR-ResNO (S0+IID-500m)": ("#D55E00", "-", "s", 1.2),
    "GSR-ResNO (S0+IID-500m lowLR)": ("#CC79A7", "-.", "D", 1.05),
    "GSR-ResNO-FM (S3)": ("#D55E00", "-", "s", 1.15),
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.1,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str, *, pad_inches: float = 0.04) -> None:
    import shutil
    import tempfile
    fig_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        for ext in ("png", "pdf"):
            tmp_p = Path(td) / f"{stem}.{ext}"
            fig.savefig(tmp_p, dpi=600, bbox_inches="tight", pad_inches=pad_inches)
            shutil.copyfile(tmp_p, fig_dir / f"{stem}.{ext}")
    plt.close(fig)
    print(f"Saved {stem}.png and {stem}.pdf", flush=True)


def _despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _add_panel_label(ax: plt.Axes, label: str, x: float = -0.14, y: float = 1.04) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=9.0, fontweight="bold", va="bottom", ha="left")


def _tex_escape(val: object) -> str:
    s = str(val).replace("\\_", "_").replace("\\%", "%")
    return s.replace("_", "\\_").replace("%", "\\%")


def _save_csv_tex(rows: list[dict], stem: Path) -> None:
    if not rows:
        return
    stem.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with open(stem.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    lines = ["\\begin{tabular}{" + "l" * 2 + "r" * max(0, len(cols) - 2) + "}", "\\hline"]
    lines.append(" & ".join(_tex_escape(c) for c in cols) + " \\\\")
    lines.append("\\hline")
    for r in rows:
        lines.append(" & ".join(_tex_escape(r[c]) for c in cols) + " \\\\")
    lines.extend(["\\hline", "\\end{tabular}"])
    stem.with_suffix(".tex").write_text("\n".join(lines) + "\n")


def _spearman_safe(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    val = spearmanr(a, b).statistic
    return float(val) if np.isfinite(val) else float("nan")


def _lins_ccc(a: np.ndarray, b: np.ndarray) -> float:
    """Lin's (1989) Concordance Correlation Coefficient (penalizes scale & shift bias + shape)."""
    if a.size < 3:
        return float("nan")
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    mx, my = float(np.mean(x)), float(np.mean(y))
    vx, vy = float(np.var(x)), float(np.var(y))
    cov = float(np.mean((x - mx) * (y - my)))
    return float(2.0 * cov / max(vx + vy + (mx - my) ** 2, 1e-12))


def _kendall_safe(a: np.ndarray, b: np.ndarray, max_pts: int = 4000) -> float:
    if a.size < 3:
        return float("nan")
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.size > max_pts:
        step = max(1, x.size // max_pts)
        x, y = x[::step], y[::step]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    val = kendalltau(x, y).statistic
    return float(val) if np.isfinite(val) else float("nan")


def _twonn_intrinsic_dim(z: np.ndarray, discard_frac: float = 0.10) -> float:
    """TwoNN intrinsic dimension estimator (Ansuini et al., NeurIPS 2019, arXiv:1905.12784v2)."""
    z = np.asarray(z, dtype=np.float64)
    if z.shape[0] < 10:
        return float("nan")
    dists = np.linalg.norm(z[:, None, :] - z[None, :, :], axis=-1)
    np.fill_diagonal(dists, np.inf)
    part = np.partition(dists, 2, axis=1)
    r1 = np.maximum(part[:, 0], 1e-12)
    r2 = np.maximum(part[:, 1], r1 + 1e-12)
    mu = np.sort(r2 / r1)
    n_keep = max(5, int(round((1.0 - discard_frac) * mu.size)))
    mu_k = mu[:n_keep]
    emp_cdf = (np.arange(1, n_keep + 1, dtype=np.float64) - 0.5) / float(mu.size)
    x_ln = np.log(mu_k)
    y_ln = -np.log(np.maximum(1.0 - emp_cdf, 1e-12))
    denom = float(np.dot(x_ln, x_ln))
    return float(np.dot(x_ln, y_ln) / max(denom, 1e-12))


def _anderson_stat(pred_tf: np.ndarray, true_tf: np.ndarray) -> float:
    """Two-sample Anderson-Darling A^2 statistic (lower = closer spectral amplitude distribution)."""
    if pred_tf.size < 8 or true_tf.size < 8:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = anderson_ksamp([pred_tf.ravel()[:4000], true_tf.ravel()[:4000]])
            return float(res.statistic)
        except Exception:
            return float("nan")


def _compute_tf_metrics(
    log_pred: np.ndarray,
    log_true: np.ndarray,
    log_col: np.ndarray,
    freq: np.ndarray,
    f_mask: np.ndarray,
) -> dict[str, dict[str, float]]:
    """TF-only metrics per frequency band + overall (0.1-10 Hz)."""
    out: dict[str, dict[str, float]] = {}
    for bname, lo, hi in BANDS:
        bm = ((freq >= lo) & (freq <= hi))[None, :] & f_mask
        if not np.any(bm):
            continue
        err_p = np.abs(log_pred - log_true)
        err_c = np.abs(log_col - log_true)
        w = bm.astype(np.float64)
        denom = np.maximum(w.sum(axis=1), 1.0)
        valid_rec = w.sum(axis=1) > 0
        rec_p = ((err_p * w).sum(axis=1) / denom)[valid_rec]
        rec_c = ((err_c * w).sum(axis=1) / denom)[valid_rec]

        pred_l1 = float(np.mean(rec_p))
        col_l1 = float(np.mean(rec_c))
        skill = float(1.0 - pred_l1 / max(col_l1, 1e-12))
        harm_rate = float(np.mean(rec_p > rec_c))
        p95_harm = float(np.percentile(rec_p - rec_c, 95)) if rec_p.size else 0.0
        bias = float(np.mean((log_pred - log_true)[bm]))
        rmse = float(np.sqrt(np.mean(((log_pred - log_true)[bm]) ** 2)))

        tf_p = np.exp(log_pred[bm])
        tf_t = np.exp(log_true[bm])
        r = _pearson(tf_p, tf_t)
        rho = _spearman_safe(tf_p, tf_t)
        tau = _kendall_safe(tf_p, tf_t)
        ccc = _lins_ccc(log_pred[bm], log_true[bm])
        ad2 = _anderson_stat(tf_p, tf_t)
        out[bname] = {
            "e_l1": pred_l1,
            "e_l1_1d": col_l1,
            "skill": skill,
            "harm_rate": harm_rate,
            "p95_harm": p95_harm,
            "bias": bias,
            "rmse": rmse,
            "pearson": r,
            "spearman": rho,
            "kendall_tau": tau,
            "lins_ccc": ccc,
            "anderson_a2": ad2,
        }
    return out


def _detect_fundamental_peak(
    log_tf: np.ndarray,
    freq: np.ndarray,
    valid_mask: np.ndarray,
    f0_nom: float | None = None,
) -> tuple[float, float] | None:
    """Detect the fundamental resonance peak f0 using nominal-anchored windowing and scipy.signal.find_peaks.

    When nominal f0 = Vs1 / (4*H) is available, restricts search to [max(0.15, 0.5*f0_nom), min(8.0, 1.8*f0_nom)]
    to prevent harmonic mode-hopping onto 3*f0 or 5*f0. Uses prominence-filtered local peak detection first,
    falling back to unconstrained local peaks and finally window argmax if no interior local peak exists.
    """
    if f0_nom is not None and np.isfinite(f0_nom) and f0_nom > 0.0:
        lo = max(0.15, 0.5 * float(f0_nom))
        hi = min(8.0, 1.8 * float(f0_nom))
    else:
        lo, hi = 0.2, 8.0
    m = valid_mask & (freq >= lo) & (freq <= hi)
    if not np.any(m):
        m = valid_mask & (freq >= 0.15) & (freq <= 8.0)
    if not np.any(m):
        return None
    f_sub = freq[m]
    y_sub = log_tf[m]
    peaks, _ = find_peaks(y_sub, prominence=0.05)
    if peaks.size == 0:
        peaks, _ = find_peaks(y_sub)
    if peaks.size > 0:
        best_idx = int(peaks[int(np.argmax(y_sub[peaks]))])
    else:
        best_idx = int(np.argmax(y_sub))
    return float(f_sub[best_idx]), float(y_sub[best_idx])


def _peak_f0_diagnostics(
    log_pred: np.ndarray,
    log_true: np.ndarray,
    freq: np.ndarray,
    f_mask: np.ndarray,
    f0_nom_arr: np.ndarray | None = None,
) -> dict[str, float]:
    rel_f0_shifts, amp_ratios = [], []
    for i in range(log_true.shape[0]):
        f0_nom_i = float(f0_nom_arr[i]) if (f0_nom_arr is not None and i < f0_nom_arr.size) else None
        pt = _detect_fundamental_peak(log_true[i], freq, f_mask[i], f0_nom=f0_nom_i)
        pp = _detect_fundamental_peak(log_pred[i], freq, f_mask[i], f0_nom=f0_nom_i)
        if pt is None or pp is None:
            continue
        f0_t, yt = pt
        f0_p, yp = pp
        rel_f0_shifts.append((f0_p - f0_t) / max(f0_t, 1e-6))
        amp_ratios.append(float(np.exp(yp - yt)))
    return {
        "mean_rel_f0_shift": float(np.mean(rel_f0_shifts)) if rel_f0_shifts else float("nan"),
        "abs_rel_f0_shift": float(np.mean(np.abs(rel_f0_shifts))) if rel_f0_shifts else float("nan"),
        "mean_peak_amp_ratio": float(np.mean(amp_ratios)) if amp_ratios else float("nan"),
    }


@torch.no_grad()
def _predict_model_on_records(
    model: torch.nn.Module,
    cache: Cache,
    records: list[dict],
    device: torch.device,
    *,
    batch_size: int = 8,
    ppw_min: float = 10.0,
) -> dict[str, np.ndarray]:
    ds = FastV3Dataset(cache, records, seed=0, jitter=False, return_complex=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_v3, num_workers=0)
    freq_hz = torch.as_tensor(cache.freq, dtype=torch.float32, device=device)

    preds_all, trues_all, priors_all, masks_all, valids_all = [], [], [], [], []
    model.eval()
    for batch in loader:
        lv = batch["log_vs"].to(device)
        lz = batch["log_zeta"].to(device)
        rm = batch["row_mask"].to(device)
        lf1 = batch["log_f1"].to(device)
        lf2 = batch["log_f2"].to(device)
        query = batch["query"].to(device)
        prior = batch["prior"].to(device)
        target = batch["target"].to(device)
        valid = batch["valid"].to(device)

        out = model.forward_fields(lv, lz, rm, lf1, lf2, query, prior, freq_hz)
        f_res = resolved_frequency_mask(out["f_res_hz"] * (10.0 / float(ppw_min)), freq_hz)
        preds_all.append(out["log_tf_pred"].float().cpu().numpy())
        trues_all.append(target.cpu().numpy())
        priors_all.append(prior.cpu().numpy())
        masks_all.append(f_res.cpu().numpy())
        valids_all.append(valid.cpu().numpy())

    max_k = max(p.shape[1] for p in preds_all)
    def _pad_k(arrs: list[np.ndarray], fill: float | bool = 0.0) -> np.ndarray:
        out_list = []
        for a in arrs:
            if a.shape[1] < max_k:
                pad_w = [(0, 0), (0, max_k - a.shape[1])] + [(0, 0)] * (a.ndim - 2)
                a = np.pad(a, pad_w, mode="constant", constant_values=fill)
            out_list.append(a)
        return np.concatenate(out_list, axis=0)

    return {
        "log_pred": _pad_k(preds_all, 0.0),
        "log_true": _pad_k(trues_all, 0.0),
        "log_prior": _pad_k(priors_all, 0.0),
        "f_mask": _pad_k(masks_all, False),
        "valid": _pad_k(valids_all, False),
    }


@torch.no_grad()
def _extract_latent_embeddings(
    model: torch.nn.Module,
    cache: Cache,
    records: list[dict],
    device: torch.device,
    *,
    batch_size: int = 8,
    max_records: int = 128,
) -> np.ndarray:
    recs = records[:max_records]
    ds = FastV3Dataset(cache, recs, seed=0, jitter=False, return_complex=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_v3, num_workers=0)
    embs = []
    model.eval()
    for batch in loader:
        lv = batch["log_vs"].to(device)
        lz = batch["log_zeta"].to(device)
        rm = batch["row_mask"].to(device)
        lf1 = batch["log_f1"].to(device)
        lf2 = batch["log_f2"].to(device)
        lat, _, _, _ = model.encode_fields(lv, lz, rm, lf1, lf2)  # (B, C, W)
        w_mask = (rm.sum(dim=1, keepdim=True) > 0).float()
        denom = w_mask.sum(dim=-1).clamp_min(1.0)
        mean = (lat * w_mask).sum(dim=-1) / denom
        var = (((lat - mean.unsqueeze(-1)) ** 2) * w_mask).sum(dim=-1) / denom
        std = torch.sqrt(var.clamp_min(1e-8))
        embs.append(torch.cat([mean, std], dim=-1).cpu().numpy())
    return np.concatenate(embs, axis=0)


def _load_cov_for_runs(runs: np.ndarray, h5_dir: Path) -> np.ndarray:
    covs = np.empty(runs.size, dtype=np.float64)
    for i, r in enumerate(runs):
        with h5py.File(h5_dir / f"run_{int(r)}.h5", "r") as h:
            covs[i] = float(h["params"].attrs["CoV"])
    return covs


@torch.no_grad()
def _predict_model_on_width_gen_files(
    model: torch.nn.Module,
    npz_paths: list[Path],
    freq: np.ndarray,
    device: torch.device,
    *,
    pad_m: int = 384,
    margin_m: float = 5.0,
    ppw_min: float = 10.0,
) -> dict[str, np.ndarray]:
    """Evaluate a V3/V4 operator on clean f2 == 10.0 Hz 2-layer horizontal width_gen_p1 .npz files."""
    from v3.physics_invariants import VS_REF_MPS, ZETA_REF

    f_t = torch.as_tensor(freq, dtype=torch.float32, device=device)
    preds_all, trues_all, priors_all, masks_all = [], [], [], []
    model.eval()
    for p in npz_paths:
        d = np.load(p)
        f1 = float(d["f1_hz"])
        f2 = float(d["f2_hz"])
        if abs(f2 - 10.0) > 1e-2:
            raise ValueError(f"Refusing f2 != 10.0 Hz file in Part 1 horizontal Track 2: {p} (f2={f2})")
        vs = np.asarray(d["vs"], dtype=np.float64)
        zeta = np.asarray(d["zeta"], dtype=np.float64)
        w_m = int(vs.shape[1])
        x_m = np.asarray(d["x_m"], dtype=np.float64)
        keep = (x_m >= margin_m) & (x_m <= float(w_m) - margin_m)
        xk = x_m[keep]
        lt = np.asarray(d["log_tf"], dtype=np.float32)[keep]
        lc = np.asarray(d["log_tf1d"], dtype=np.float32)[keep]

        lv_p = np.pad(np.log(np.maximum(vs, 1.0) / VS_REF_MPS).astype(np.float32), ((0, 0), (pad_m, pad_m)), mode="edge")
        lz_p = np.pad(np.log(np.maximum(zeta, 1e-6) / ZETA_REF).astype(np.float32), ((0, 0), (pad_m, pad_m)), mode="edge")
        rm_p = np.ones_like(lv_p, dtype=np.float32)
        out = model.forward_fields(
            torch.as_tensor(lv_p[None], device=device),
            torch.as_tensor(lz_p[None], device=device),
            torch.as_tensor(rm_p[None], device=device),
            torch.tensor([float(np.log(max(f1, 1e-3)))], dtype=torch.float32, device=device),
            torch.tensor([float(np.log(max(f2, 1e-3)))], dtype=torch.float32, device=device),
            torch.as_tensor((xk + float(pad_m))[None], dtype=torch.float32, device=device),
            torch.as_tensor(lc[None], device=device),
            f_t,
        )
        f_res = resolved_frequency_mask(out["f_res_hz"] * (10.0 / float(ppw_min)), f_t)[0].cpu().numpy()
        preds_all.append(out["log_tf_pred"][0].float().cpu().numpy())
        trues_all.append(lt)
        priors_all.append(lc)
        masks_all.append(f_res)

    return {
        "log_pred": np.concatenate(preds_all, axis=0),
        "log_true": np.concatenate(trues_all, axis=0),
        "log_prior": np.concatenate(priors_all, axis=0),
        "f_mask": np.concatenate(masks_all, axis=0),
    }


@torch.no_grad()
def _extract_latent_embeddings_width_gen(
    model: torch.nn.Module,
    npz_paths: list[Path],
    device: torch.device,
    *,
    pad_m: int = 384,
) -> np.ndarray:
    """Extract active-interior (mean, std) surface latent embeddings on clean f2 == 10.0 Hz width_gen_p1 domains."""
    from v3.physics_invariants import VS_REF_MPS, ZETA_REF

    embs = []
    model.eval()
    for p in npz_paths:
        d = np.load(p)
        f1 = float(d["f1_hz"])
        f2 = float(d["f2_hz"])
        if abs(f2 - 10.0) > 1e-2:
            raise ValueError(f"Refusing f2 != 10.0 Hz file in Part 1 latent coverage: {p} (f2={f2})")
        vs = np.asarray(d["vs"], dtype=np.float64)
        zeta = np.asarray(d["zeta"], dtype=np.float64)
        lv_p = np.pad(np.log(np.maximum(vs, 1.0) / VS_REF_MPS).astype(np.float32), ((0, 0), (pad_m, pad_m)), mode="edge")
        lz_p = np.pad(np.log(np.maximum(zeta, 1e-6) / ZETA_REF).astype(np.float32), ((0, 0), (pad_m, pad_m)), mode="edge")
        rm_p = np.ones_like(lv_p, dtype=np.float32)
        lat, _, _, _ = model.encode_fields(
            torch.as_tensor(lv_p[None], device=device),
            torch.as_tensor(lz_p[None], device=device),
            torch.as_tensor(rm_p[None], device=device),
            torch.tensor([float(np.log(max(f1, 1e-3)))], dtype=torch.float32, device=device),
            torch.tensor([float(np.log(max(f2, 1e-3)))], dtype=torch.float32, device=device),
        )
        mean = lat.mean(dim=-1)
        std = torch.sqrt(lat.var(dim=-1, unbiased=False).clamp_min(1e-8))
        embs.append(torch.cat([mean, std], dim=-1).cpu().numpy())
    return np.concatenate(embs, axis=0)


def _plot_fig1_tf2d_comparison(
    ref_model: tuple[str, torch.nn.Module],
    primary_model: tuple[str, torch.nn.Module],
    cache: Cache,
    device: torch.device,
    fig_dir: Path,
    *,
    width_gen_dir: Path | None = None,
) -> None:
    """2D TF Heatmap comparison strictly on pure f2 == 10.0 Hz 2-layer horizontal domains across widths (100, 500, 1500 m)."""
    iid_500 = [r for r in eval_records(cache, "test", families=("iid",), widths=(500,), positions=1) if r["kind"] == "run" and r["width"] == 500]
    wdir = (REPO / "data" / "vardomain" / "width_gen_p1") if width_gen_dir is None else Path(width_gen_dir)
    wg_100 = sorted(wdir.glob("canon__wg_m*_w0100m.npz"))
    wg_1500 = sorted(wdir.glob("canon__wg_m*_w1500m.npz"))

    chosen: list[tuple[str, str, object]] = []
    if wg_100:
        chosen.append(("Horiz (100 m)", "wg", wg_100[1]))
    chosen.append(("IID Horiz (500 m, mid)", "run", iid_500[len(iid_500) // 2]))
    chosen.append(("IID Horiz (500 m, alt)", "run", iid_500[(3 * len(iid_500)) // 4]))
    if wg_1500:
        chosen.append(("Horiz (1500 m)", "wg", wg_1500[1]))
    else:
        chosen.append(("IID Horiz (500 m, hi)", "run", iid_500[len(iid_500) // 4]))

    freq = np.asarray(cache.freq, dtype=np.float64)
    f_edges = _edges(freq)

    fig = plt.figure(figsize=(W_DOUBLE, 260 * MM_TO_IN))
    gs = fig.add_gridspec(
        5, 7,
        height_ratios=[1.0, 1.0, 1.0, 1.0, 0.07],
        width_ratios=[1.05, 0.28, 1.0, 1.0, 1.0, 1.0, 1.0],
        wspace=0.20, hspace=0.72,
    )
    labels = "abcdefghijklmnopqrstuvwx"
    li = 0

    norm_vs = plt.Normalize(vmin=100.0, vmax=1200.0)
    norm_tf = LogNorm(vmin=0.2, vmax=12.0)
    vlim_eps = 0.8
    vlim_lin = 2.5
    im_vs_ref = im_tf_ref = im_eps_ref = im_lin_ref = None

    for row_i, (rname, rkind, ritem) in enumerate(chosen[:4]):
        if rkind == "run":
            rec = ritem
            camp, j = cache.campaign(int(rec["index"]))
            assert abs(float(camp.f2[j]) - 10.0) < 1e-2, f"Expected f2==10Hz, got {camp.f2[j]}"
            n_act = int(camp.n_active[j])
            w = int(rec["width"])
            start = int(rec["start"])
            from data import IID_STRIP0, resample_columns
            src = np.arange(w, dtype=np.float64) + (start - IID_STRIP0)
            vs = resample_columns(np.asarray(camp.vs[j, :n_act], dtype=np.float64), src)
            x_m = (IID_STRIP0 + np.asarray(camp.rec_x, dtype=np.float64) - start)
            p_ref = _predict_model_on_records(ref_model[1], cache, [rec], device, batch_size=1)
            p_pri = _predict_model_on_records(primary_model[1], cache, [rec], device, batch_size=1)
            v_mask = p_ref["valid"][0]
            lt_2d = p_ref["log_true"][0, v_mask]
            lp_ref = p_ref["log_pred"][0, v_mask]
            lp_pri = p_pri["log_pred"][0, v_mask]
        else:
            npz_p = Path(ritem)
            d = np.load(npz_p)
            vs = np.asarray(d["vs"], dtype=np.float64)
            n_act = int(vs.shape[0])
            w_m = int(vs.shape[1])
            x_all = np.asarray(d["x_m"], dtype=np.float64)
            keep = (x_all >= 5.0) & (x_all <= float(w_m) - 5.0)
            x_m = x_all[keep]
            p_ref = _predict_model_on_width_gen_files(ref_model[1], [npz_p], freq, device)
            p_pri = _predict_model_on_width_gen_files(primary_model[1], [npz_p], freq, device)
            lt_2d = p_ref["log_true"]
            lp_ref = p_ref["log_pred"]
            lp_pri = p_pri["log_pred"]

        x_edges = _edges(x_m)
        z_edges = np.arange(n_act + 1, dtype=np.float64)

        tf2d_fe = np.exp(lt_2d)
        tf2d_mul = np.exp(lp_pri)
        eps_iid = lp_ref - lt_2d
        eps_mul = lp_pri - lt_2d
        err_tf_lin = tf2d_mul - tf2d_fe
        multi_model = primary_model
        if x_edges.size != tf2d_fe.shape[0] + 1:
            x_edges = np.arange(tf2d_fe.shape[0] + 1, dtype=np.float64)

        def _short_op(name: str) -> str:
            return name.replace("GSR-ResNO ", "").replace("(", "").replace(")", "")

        # Col 0: Vs(x, z) with batlow
        ax0 = fig.add_subplot(gs[row_i, 0])
        im0 = ax0.pcolormesh(np.arange(vs.shape[1] + 1), z_edges, vs, cmap=cmc.batlow, norm=norm_vs, shading="flat", rasterized=True)
        im_vs_ref = im0
        ax0.invert_yaxis()
        ax0.set_title(f"{rname}\n$V_s(x, z)$", fontsize=6.5, pad=2)
        ax0.set_xlabel("$x$ (m)", fontsize=6.5)
        ax0.set_ylabel("Depth $z$ (m)", fontsize=6.5)
        ax0.tick_params(labelsize=6.5)
        _add_panel_label(ax0, f"({labels[li]})", x=-0.12, y=1.24)
        li += 1

        # Col 1-2 -> gs cols 2-3: |TF| FE vs Primary IID model with lajolla (LogNorm)
        for ci, (ttl, arr) in enumerate([("2D FE\n$|\\mathrm{TF}_{2\\mathrm{D}}|$", tf2d_fe),
                                         (f"{_short_op(multi_model[0])}\n$\\widehat{{|\\mathrm{{TF}}|}}$", tf2d_mul)]):
            ax = fig.add_subplot(gs[row_i, 2 + ci])
            im = ax.pcolormesh(x_edges, f_edges, arr.T, cmap=cmc.lajolla, norm=norm_tf, shading="flat", rasterized=True)
            im_tf_ref = im
            ax.set_yscale("log")
            ax.set_ylim(0.1, 10.0)
            ax.set_title(ttl, fontsize=6.5, pad=2)
            ax.set_xlabel("$x$ (m)", fontsize=6.5)
            if ci == 0:
                ax.set_ylabel("$f$ (Hz)", fontsize=6.5, labelpad=1)
            else:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=6.5)
            _add_panel_label(ax, f"({labels[li]})", x=-0.10, y=1.24)
            li += 1

        # Col 3-4 -> gs cols 4-5: Delta_TF error eps_Delta(x, f) for Reference vs Primary IID model with broc
        for ci, (ttl, arr) in enumerate([(f"{_short_op(ref_model[0])}\n$\\varepsilon_\\Delta$ (log err)", eps_iid),
                                         (f"{_short_op(multi_model[0])}\n$\\varepsilon_\\Delta$ (log err)", eps_mul)]):
            ax = fig.add_subplot(gs[row_i, 4 + ci])
            im = ax.pcolormesh(x_edges, f_edges, arr.T, cmap=cmc.broc, vmin=-vlim_eps, vmax=vlim_eps, shading="flat", rasterized=True)
            im_eps_ref = im
            ax.set_yscale("log")
            ax.set_ylim(0.1, 10.0)
            ax.set_title(ttl, fontsize=6.5, pad=2)
            ax.set_xlabel("$x$ (m)", fontsize=6.5)
            ax.set_yticklabels([])
            ax.tick_params(labelsize=6.5)
            _add_panel_label(ax, f"({labels[li]})", x=-0.10, y=1.24)
            li += 1

        # Col 5 -> gs col 6: Linear |TF| error (TF_hat - TF_2D)
        ax5 = fig.add_subplot(gs[row_i, 6])
        im5 = ax5.pcolormesh(x_edges, f_edges, err_tf_lin.T, cmap=cmc.vik, vmin=-vlim_lin, vmax=vlim_lin, shading="flat", rasterized=True)
        im_lin_ref = im5
        ax5.set_yscale("log")
        ax5.set_ylim(0.1, 10.0)
        ax5.set_title(f"{_short_op(multi_model[0])}\n$\\widehat{{|\\mathrm{{TF}}|}}-|\\mathrm{{TF}}_{{2\\mathrm{{D}}}}|$", fontsize=6.5, pad=2)
        ax5.set_xlabel("$x$ (m)", fontsize=6.5)
        ax5.set_yticklabels([])
        ax5.tick_params(labelsize=6.5)
        _add_panel_label(ax5, f"({labels[li]})", x=-0.10, y=1.24)
        li += 1

    # Shared horizontal colorbars in row 4
    cax0 = fig.add_subplot(gs[4, 0])
    cb0 = fig.colorbar(im_vs_ref, cax=cax0, orientation="horizontal")
    cb0.set_label("$V_s$ (m/s)", fontsize=6.5)
    cb0.ax.tick_params(labelsize=6.5)

    cax_tf = fig.add_subplot(gs[4, 2:4])
    cb_tf = fig.colorbar(im_tf_ref, cax=cax_tf, orientation="horizontal")
    cb_tf.set_label("$|\\mathrm{TF}|$", fontsize=6.5)
    cb_tf.ax.tick_params(labelsize=6.5)

    cax_er = fig.add_subplot(gs[4, 4:6])
    cb_er = fig.colorbar(im_eps_ref, cax=cax_er, orientation="horizontal")
    cb_er.set_label("$\\varepsilon_\\Delta$ (log err)", fontsize=6.5)
    cb_er.ax.tick_params(labelsize=6.5)

    cax5 = fig.add_subplot(gs[4, 6])
    cb5 = fig.colorbar(im_lin_ref, cax=cax5, orientation="horizontal")
    cb5.set_label("$\\widehat{|\\mathrm{TF}|}-|\\mathrm{TF}_{2\\mathrm{D}}|$", fontsize=6.5)
    cb5.ax.tick_params(labelsize=6.5)

    _save_fig(fig, fig_dir, "fig_p1_01_iid_vs_multidomain_tf2d")


def _plot_fig2a_skill_comparison(
    track1_rows: list[dict],
    fig_dir: Path,
    *,
    ci_center_rows: list[dict] | None = None,
) -> None:
    """Single-idea figure: Center-station Skill S (Mid, High, Overall) on horizontal IID with 95% bootstrap CIs."""
    methods_order = [m for m in [
        "dmult_6x", "dmult_3x", "toro", "passeri", "pretell_500m",
        "GSR-ResNO (S0+IID-500m lowLR)", "GSR-ResNO (S0+IID-500m)",
        "GSR-ResNO (IID-500m)", "GSR-ResNO (IID-500+pads)", "GSR-ResNO (IID-LocalScale)",
    ] if any(r["method"] == m and r["split"] == "iid" for r in track1_rows)]

    ci_map: dict[tuple[str, str], tuple[float, float]] = {}
    if ci_center_rows:
        for cr in ci_center_rows:
            if cr.get("unit") == "record" and cr.get("stratum") == "all" and cr.get("metric") == "skill":
                ci_map[(str(cr["method"]), str(cr["band"]))] = (float(cr["ci_low"]), float(cr["ci_high"]))

    fig, ax = plt.subplots(figsize=(W_DOUBLE, 112 * MM_TO_IN))
    y = np.arange(len(methods_order))
    h = 0.25
    for i, m in enumerate(methods_order):
        col = STYLE_1D.get(m, ("#555555", "-", None, 1.0))[0]
        mid_s = next((r["skill"] for r in track1_rows if r["split"] == "iid" and r["method"] == m and r["band"] == "mid"), 0.0)
        hi_s = next((r["skill"] for r in track1_rows if r["split"] == "iid" and r["method"] == m and r["band"] == "high"), 0.0)
        all_s = next((r["skill"] for r in track1_rows if r["split"] == "iid" and r["method"] == m and r["band"] == "overall"), 0.0)

        def _err(val: float, band: str):
            c = ci_map.get((m, band))
            if not c:
                return None
            return [[max(0.0, val - c[0])], [max(0.0, c[1] - val)]]

        ax.barh(i + h, mid_s, xerr=_err(mid_s, "mid"), height=h, color=col, alpha=0.95, capsize=1.6, error_kw={"elinewidth": 0.7, "ecolor": "#1E293B"}, label="Mid (0.4\u20132.5 Hz)" if i == 0 else None)
        ax.barh(i, hi_s, xerr=_err(hi_s, "high"), height=h, color=col, alpha=0.55, hatch="//", edgecolor=col, capsize=1.6, error_kw={"elinewidth": 0.7, "ecolor": "#1E293B"}, label="High (2.5\u201310 Hz)" if i == 0 else None)
        ax.barh(i - h, all_s, xerr=_err(all_s, "overall"), height=h, color=col, alpha=0.28, edgecolor=col, lw=0.8, capsize=1.6, error_kw={"elinewidth": 0.7, "ecolor": "#1E293B"}, label="Overall (0.1\u201310 Hz)" if i == 0 else None)
        best_x = max(mid_s, hi_s, all_s, 0.0)
        if (m, "mid") in ci_map:
            best_x = max(best_x, ci_map[(m, "mid")][1])
        ax.text(best_x + 0.06, i, f"{mid_s:+.2f} / {hi_s:+.2f}", va="center", ha="left", fontsize=6.5)

    ax.axvline(0.0, color="#000000", lw=0.8)
    ax.set_yticks(y, methods_order)
    ax.set_xlim(-5.7, 1.55)
    ax.set_xlabel("Skill $S = 1 - \\mathcal{E}_{L_1,\\mathrm{model}}/\\mathcal{E}_{L_1,1\\mathrm{D}}$ (IID center, $N=720$, 95% CI)")
    ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.42), frameon=False, ncol=1, fontsize=6.5)
    _despine(ax)
    _save_fig(fig, fig_dir, "fig_p1_02a_skill_comparison")


def _plot_fig2b_harm_rate_and_severity(
    track1_rows: list[dict],
    harm_diffs_iid: dict[str, dict[str, np.ndarray]],
    fig_dir: Path,
) -> None:
    """Single-idea figure: (a) Harm rate (%) and (b) Harm/benefit magnitude distribution vs 1D column."""
    methods_order = [m for m in [
        "dmult_6x", "dmult_3x", "toro", "passeri", "pretell_500m",
        "GSR-ResNO (S0+IID-500m lowLR)", "GSR-ResNO (S0+IID-500m)",
        "GSR-ResNO (IID-500m)", "GSR-ResNO (IID-500+pads)", "GSR-ResNO (IID-LocalScale)",
    ] if any(r["method"] == m and r["split"] == "iid" for r in track1_rows)]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(W_DOUBLE, 106 * MM_TO_IN), sharey=True)
    y = np.arange(len(methods_order))
    for i, m in enumerate(methods_order):
        col = STYLE_1D.get(m, ("#555555", "-", None, 1.0))[0]
        hr_mid = 100.0 * next((r["harm_rate"] for r in track1_rows if r["split"] == "iid" and r["method"] == m and r["band"] == "mid"), 0.0)
        hr_hi = 100.0 * next((r["harm_rate"] for r in track1_rows if r["split"] == "iid" and r["method"] == m and r["band"] == "high"), 0.0)
        ax0.barh(i + 0.16, hr_mid, height=0.30, color=col, alpha=0.95, label="Mid" if i == 0 else None)
        ax0.barh(i - 0.16, hr_hi, height=0.30, color=col, alpha=0.45, hatch="//", edgecolor=col, label="High" if i == 0 else None)

        d = harm_diffs_iid.get(m, {}).get("mid", np.zeros(1))
        q05, q25, q50, q75, q95 = np.percentile(d, [5, 25, 50, 75, 95])
        ax1.plot([q05, q95], [i, i], color=col, lw=1.0)
        ax1.barh(i, q75 - q25, left=q25, height=0.42, color=col, alpha=0.65, edgecolor=col)
        ax1.plot(q50, i, "o", color="#000000", markersize=3.0)

    ax0.set_yticks(y, methods_order)
    ax0.set_xlim(0, 105)
    ax0.set_xlabel("Harm rate (%) [$\\mathcal{E}_{L_1,\\mathrm{model}} > \\mathcal{E}_{L_1,1\\mathrm{D}}$]")
    ax0.legend(loc="upper right", frameon=False, fontsize=6.5)
    _despine(ax0)
    _add_panel_label(ax0, "(a)", x=-0.38)

    ax1.axvline(0.0, color="#000000", ls="--", lw=0.8)
    ax1.set_xlabel("$\\mathcal{E}_{L_1,\\mathrm{model}} - \\mathcal{E}_{L_1,1\\mathrm{D}}$ (Mid; $<0$ improves 1D)")
    _despine(ax1)
    _add_panel_label(ax1, "(b)", x=-0.08)
    _save_fig(fig, fig_dir, "fig_p1_02b_harm_rate_and_severity")


def _plot_fig2c_spectral_bias_vs_freq(
    tfdiff_curves: dict[str, dict[str, np.ndarray]],
    tfdiff_iqr: dict[str, tuple[np.ndarray, np.ndarray]],
    freq: np.ndarray,
    fig_dir: Path,
) -> None:
    """Single-idea figure: Signed spectral bias eps_Delta(f) across frequency on horizontal IID."""
    fig, ax = plt.subplots(figsize=(W_DOUBLE, 84 * MM_TO_IN))
    for m, curve in tfdiff_curves.get("iid", {}).items():
        col, ls, mk, lw = STYLE_1D.get(m, ("#555555", "-", None, 1.0))
        markevery = max(1, len(freq) // 14) if mk is not None else None
        ax.plot(freq, curve, color=col, ls=ls, lw=lw, marker=mk, markersize=2.6, markevery=markevery, label=m)
        if m in tfdiff_iqr:
            q25, q75 = tfdiff_iqr[m]
            ax.fill_between(freq, q25, q75, color=col, alpha=0.14, lw=0)
    ax.axhline(0.0, color="#000000", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 10.0)
    ax.set_xlabel("Frequency $f$ (Hz)")
    ax.set_ylabel("Mean $\\varepsilon_\\Delta(f) = \\ln(\\widehat{|\\mathrm{TF}|}/|\\mathrm{TF}_{2\\mathrm{D}}|)$")
    ax.legend(loc="lower left", frameon=False, ncol=3, fontsize=6.5)
    _despine(ax)
    _save_fig(fig, fig_dir, "fig_p1_02c_spectral_bias_vs_freq")


def _plot_fig5_cov_sensitivity(
    cov_arr: np.ndarray,
    rec_err_iid: dict[str, dict[str, np.ndarray]],
    col_err_iid: dict[str, np.ndarray],
    fig_dir: Path,
) -> None:
    """Analysis A: Skill S across CoV bins (plus exact CoV=0 gate check) on horizontal IID."""
    bins = np.quantile(cov_arr, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    centers = 0.5 * (bins[:-1] + bins[1:])
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(W_DOUBLE, 78 * MM_TO_IN), sharex=True, sharey=True)
    for b_idx, (ax, band, ttl) in enumerate([(ax0, "mid", "Mid (0.4-2.5 Hz)"), (ax1, "high", "High (2.5-10 Hz)")]):
        for m, bdict in rec_err_iid.items():
            if band not in bdict:
                continue
            sk_vals = []
            for bi in range(len(centers)):
                sel = (cov_arr >= bins[bi] - 1e-9) & (cov_arr <= bins[bi + 1] + 1e-9)
                ep = float(np.mean(bdict[band][sel]))
                ec = float(np.mean(col_err_iid[band][sel]))
                sk_vals.append(1.0 - ep / max(ec, 1e-12))
            col, ls, mk, lw = STYLE_1D.get(m, ("#555555", "-", None, 1.0))
            ax.plot(centers, sk_vals, color=col, ls=ls, lw=lw, marker=mk or "o", markersize=3.2, label=m)
        ax.axhline(0.0, color="#7F7F7F", ls="--", lw=0.7)
        ax.set_title(ttl)
        ax.set_xlabel("$\\mathrm{CoV}_{V_s}$")
        if b_idx == 0:
            ax.set_ylabel("Skill $S$ vs. 1D col")
        _despine(ax)
        _add_panel_label(ax, f"({'ab'[b_idx]})", x=-0.14)
    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=5, frameon=False, fontsize=6.5)
    _save_fig(fig, fig_dir, "fig_p1_05_cov_sensitivity")


def _plot_fig6_f0_and_peak_amp(
    f0_stats: dict[str, tuple[np.ndarray, np.ndarray]],
    fig_dir: Path,
) -> None:
    """Analysis B: Fundamental peak f0 relative error and peak amplification ratio distributions."""
    methods = list(f0_stats.keys())
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(W_DOUBLE, 84 * MM_TO_IN), sharey=True)
    y = np.arange(len(methods))
    for i, m in enumerate(methods):
        col = STYLE_1D.get(m, ("#555555", "-", None, 1.0))[0]
        df0, amp_r = f0_stats[m]
        for ax, vals in [(ax0, df0 * 100.0), (ax1, amp_r)]:
            q05, q25, q50, q75, q95 = np.percentile(vals, [5, 25, 50, 75, 95])
            ax.plot([q05, q95], [i, i], color=col, lw=1.0)
            ax.barh(i, q75 - q25, left=q25, height=0.45, color=col, alpha=0.65, edgecolor=col)
            ax.plot(q50, i, "o", color="#000000", markersize=3.0)
    ax0.axvline(0.0, color="#000000", ls="--", lw=0.8)
    ax0.set_yticks(y, methods)
    ax0.set_xlabel("$\\Delta f_0 / f_0$ (%) [0 = exact peak freq]")
    _despine(ax0)
    _add_panel_label(ax0, "(a)", x=-0.38)

    ax1.axvline(1.0, color="#000000", ls="--", lw=0.8)
    ax1.set_xlabel("Peak ratio $\\widehat{|\\mathrm{TF}(f_0)|} / |\\mathrm{TF}_{2\\mathrm{D}}(f_0)|$")
    _despine(ax1)
    _add_panel_label(ax1, "(b)", x=-0.08)
    _save_fig(fig, fig_dir, "fig_p1_06_f0_and_peak_amp")


def _plot_fig7_spatial_coherence(
    loaded_models: list[tuple[str, torch.nn.Module]],
    cache: Cache,
    device: torch.device,
    fig_dir: Path,
    *,
    batch_size: int = 8,
) -> None:
    """Analysis C: 2D cross-station correlation rho(dx, f) and spatial log-std sigma_ln(f) on IID."""
    recs = [r for r in eval_records(cache, "test", families=("iid",), widths=(500,), positions=1) if r["kind"] == "run" and r["width"] == 500]
    freq = np.asarray(cache.freq, dtype=np.float64)
    # Station spacing is 15 m across 21 stations; compute rho(dx) in Mid & High bands
    lags_idx = np.arange(1, 15)  # 15 m to 210 m
    dx_m = lags_idx * 15.0
    mid_m = (freq >= 0.4) & (freq <= 2.5)
    hi_m = (freq >= 2.5) & (freq <= 10.0)

    def _rho_and_std(log_tf: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # log_tf: (N, K, F) -> subtract per-station mean across runs
        anom = log_tf - np.mean(log_tf, axis=0, keepdims=True)
        sigma_spatial = np.mean(np.std(log_tf, axis=1), axis=0)  # (F,)
        rho_mid, rho_hi = [], []
        for lag in lags_idx:
            a_m = anom[:, :-lag, :][:, :, mid_m].ravel()
            b_m = anom[:, lag:, :][:, :, mid_m].ravel()
            rho_mid.append(float(np.corrcoef(a_m, b_m)[0, 1]))
            a_h = anom[:, :-lag, :][:, :, hi_m].ravel()
            b_h = anom[:, lag:, :][:, :, hi_m].ravel()
            rho_hi.append(float(np.corrcoef(a_h, b_h)[0, 1]))
        return np.array(rho_mid), np.array(rho_hi), sigma_spatial

    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(W_DOUBLE, 78 * MM_TO_IN))
    fig.subplots_adjust(wspace=0.32)
    ref_done = False
    for lbl, model in loaded_models:
        pred = _predict_model_on_records(model, cache, recs, device, batch_size=batch_size)
        if not ref_done:
            rm, rh, ss = _rho_and_std(pred["log_true"])
            ax0.plot(dx_m, rm, color="#000000", lw=1.4, label="2D OpenSees FE")
            ax1.plot(dx_m, rh, color="#000000", lw=1.4, label="2D OpenSees FE")
            ax2.semilogx(freq, ss, color="#000000", lw=1.4, label="2D OpenSees FE")
            ref_done = True
        rm, rh, ss = _rho_and_std(pred["log_pred"])
        col, ls, mk, lw = STYLE_1D.get(lbl, ("#555555", "-", None, 1.0))
        ax0.plot(dx_m, rm, color=col, ls=ls, lw=lw, label=lbl)
        ax1.plot(dx_m, rh, color=col, ls=ls, lw=lw, label=lbl)
        ax2.semilogx(freq, ss, color=col, ls=ls, lw=lw, label=lbl)

    for ax, ttl in [(ax0, "Mid (0.4-2.5 Hz)"), (ax1, "High (2.5-10 Hz)")]:
        ax.set_title(ttl)
        ax.set_xlabel("Station lag $\\Delta x$ (m)")
        ax.set_ylim(-0.05, 1.0)
        _despine(ax)
    ax0.set_ylabel("Cross-station $\\rho(\\Delta x)$")
    _add_panel_label(ax0, "(a)", x=-0.18)
    _add_panel_label(ax1, "(b)", x=-0.14)

    ax2.set_title("Spatial variability")
    ax2.set_xlabel("Frequency $f$ (Hz)")
    ax2.set_ylabel("Within-site $\\sigma_{\\ln,\\mathrm{spatial}}(f)$")
    ax2.set_xlim(0.1, 10.0)
    _despine(ax2)
    _add_panel_label(ax2, "(c)", x=-0.18)

    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=5, frameon=False, fontsize=6.5)
    _save_fig(fig, fig_dir, "fig_p1_07_spatial_coherence")


def _plot_fig5b_rh_ahv_sensitivity(
    rh_arr: np.ndarray,
    ahv_arr: np.ndarray,
    rec_err_iid: dict[str, dict[str, np.ndarray]],
    col_err_iid: dict[str, np.ndarray],
    fig_dir: Path,
) -> None:
    """Skill S across horizontal correlation length rH and anisotropy aHV quintiles on horizontal IID."""
    fig, axes = plt.subplots(2, 2, figsize=(W_DOUBLE, 128 * MM_TO_IN), sharey="row")
    fig.subplots_adjust(hspace=0.38, wspace=0.20)
    configs = [
        (axes[0, 0], rh_arr, "mid", "$r_H$ (m)", "Mid (0.4-2.5 Hz) vs. $r_H$", "(a)"),
        (axes[0, 1], rh_arr, "high", "$r_H$ (m)", "High (2.5-10 Hz) vs. $r_H$", "(b)"),
        (axes[1, 0], ahv_arr, "mid", "$a_{HV} = r_H / r_V$", "Mid (0.4-2.5 Hz) vs. $a_{HV}$", "(c)"),
        (axes[1, 1], ahv_arr, "high", "$a_{HV} = r_H / r_V$", "High (2.5-10 Hz) vs. $a_{HV}$", "(d)"),
    ]
    for ax, p_arr, band, xlbl, ttl, plbl in configs:
        bins = np.quantile(p_arr, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        centers = 0.5 * (bins[:-1] + bins[1:])
        for m, bdict in rec_err_iid.items():
            if m == "dmult_6x" or band not in bdict:
                continue
            sk_vals = []
            for bi in range(len(centers)):
                sel = (p_arr >= bins[bi] - 1e-9) & (p_arr <= bins[bi + 1] + 1e-9)
                ep = float(np.mean(bdict[band][sel]))
                ec = float(np.mean(col_err_iid[band][sel]))
                sk_vals.append(1.0 - ep / max(ec, 1e-12))
            col, ls, mk, lw = STYLE_1D.get(m, ("#555555", "-", None, 1.0))
            ax.plot(centers, sk_vals, color=col, ls=ls, lw=lw, marker=mk or "o", markersize=3.0, label=m)
        ax.axhline(0.0, color="#7F7F7F", ls="--", lw=0.7)
        ax.set_title(ttl)
        ax.set_xlabel(xlbl)
        if plbl in ("(a)", "(c)"):
            ax.set_ylabel("Skill $S$ vs. 1D col")
        _despine(ax)
        _add_panel_label(ax, plbl, x=-0.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=4, frameon=False, fontsize=6.5)
    _save_fig(fig, fig_dir, "fig_p1_05b_rh_ahv_sensitivity")


def _plot_fig8_corr_vs_l1_misfit(
    track1_rows: list[dict],
    fig_dir: Path,
) -> None:
    """Analysis E: Scale-blind Pearson r vs. Scale-aware Lin's CCC vs. Skill S on IID center station."""
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(W_DOUBLE, 78 * MM_TO_IN), sharey=True)
    offsets: dict[str, tuple[tuple[int, int], str]] = {
        "GSR-ResNO (IID-LocalScale)": ((-8, 12), "right"),
        "GSR-ResNO (IID-500+pads)": ((-8, 3), "right"),
        "GSR-ResNO (IID-500m)": ((-8, -6), "right"),
        "GSR-ResNO (S0+IID-500m)": ((-8, -15), "right"),
        "GSR-ResNO (S0+IID-500m lowLR)": ((-8, -24), "right"),
        "pretell_500m": ((-6, -15), "right"),
        "passeri": ((5, 4), "left"),
        "toro": ((5, -6), "left"),
    }
    for r in track1_rows:
        if r["split"] != "iid" or r["band"] != "mid":
            continue
        m = str(r["method"])
        col, _ls, mk, _lw = STYLE_1D.get(m, ("#555555", "-", "o", 1.0))
        short_m = (
            m.replace("GSR-ResNO (IID-500+pads)", "GSR-ResNO (IID-500+pads)")
            .replace("GSR-ResNO ", "GSR-ResNO ")
        )
        xy_off, ha_align = offsets.get(m, ((5, 3), "left"))
        pr_v, ccc_v, sk_v = float(r["pearson"]), float(r["lins_ccc"]), float(r["skill"])
        ax0.scatter(pr_v, sk_v, color=col, marker=mk or "o", s=38, zorder=3)
        ax0.annotate(short_m, (pr_v, sk_v), fontsize=6.5, xytext=xy_off, textcoords="offset points", ha=ha_align)
        ax1.scatter(ccc_v, sk_v, color=col, marker=mk or "o", s=38, zorder=3)
        ax1.annotate(short_m, (ccc_v, sk_v), fontsize=6.5, xytext=xy_off, textcoords="offset points", ha=ha_align)
    for idx, (ax, xlbl, ttl) in enumerate([
        (ax0, "Pearson $r$ (linear $|\\mathrm{TF}|$, scale-blind)", "Mid: Pearson $r$ vs. Skill $S$"),
        (ax1, "Lin's CCC ($\\ln|\\mathrm{TF}|$, amplitude + shape)", "Mid: Lin's CCC vs. Skill $S$"),
    ]):
        ax.axhline(0.0, color="#7F7F7F", ls="--", lw=0.7)
        ax.set_ylim(-2.9, 1.30)
        if idx == 0:
            ax.set_xlim(0.77, 1.018)
        else:
            ax.set_xlim(0.39, 1.035)
        ax.set_title(ttl, pad=8)
        ax.set_xlabel(xlbl)
        if idx == 0:
            ax.set_ylabel("Skill $S$ (log-$L_1$ vs. 1D col)")
        _despine(ax)
        _add_panel_label(ax, f"({'ab'[idx]})", x=-0.14)
    _save_fig(fig, fig_dir, "fig_p1_08_corr_vs_l1_misfit")


def _plot_fig4_tf_vs_freq_sop_models(
    case_panels: list[tuple[str, dict[str, np.ndarray]]],
    freq: np.ndarray,
    fig_dir: Path,
) -> None:
    """1x3 horizontal IID (true W=500 m variable strip) center-station |TF(f)| vs frequency."""
    fig, axes = plt.subplots(1, 3, figsize=(W_DOUBLE, 84 * MM_TO_IN), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.14)
    for idx, (subtitle, curves) in enumerate(case_panels):
        ax = axes[idx]
        for mname, arr in curves.items():
            col, ls, mk, lw = STYLE_1D.get(mname, ("#555555", "-", None, 1.0))
            markevery = max(1, len(freq) // 14) if mk is not None else None
            ax.loglog(freq, np.clip(arr, 1e-3, None), color=col, ls=ls, lw=lw,
                      marker=mk, markersize=2.5, markevery=markevery, label=mname)
        ax.set_xlim(0.1, 10.0)
        ax.set_ylim(0.15, 25.0)
        ax.set_title(subtitle, fontsize=6.5, pad=4)
        ax.set_xlabel("Frequency $f$ (Hz)")
        if idx == 0:
            ax.set_ylabel("$|\\mathrm{TF}(f)|$")
        _despine(ax)
        _add_panel_label(ax, f"({'abc'[idx]})", x=-0.10, y=1.18)
    handles, labels_leg = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="upper center", bbox_to_anchor=(0.5, 1.25),
               ncol=5, frameon=False, fontsize=6.5, handlelength=2.0, columnspacing=1.0)
    _save_fig(fig, fig_dir, "fig_p1_04_tf_vs_freq_sop_models")


def parse_models(items: list[str]) -> list[tuple[str, Path]]:
    out = []
    for it in items:
        if "=" not in it:
            raise ValueError(f"Expected label=path, got {it!r}")
        lbl, p = it.split("=", 1)
        out.append((lbl.strip(), Path(p.strip())))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", required=True, help="label=/path/to/best_model.pt")
    ap.add_argument("--cache", type=Path, default=REPO / "data" / "vardomain" / "cache_t2")
    ap.add_argument("--h5-dir", type=Path, default=REPO / "data" / "gifno_h5")
    ap.add_argument("--sop-dir", type=Path, default=REPO / "checkpoints" / "vardomain" / "v3_operator" / "sop_sdee_n100_dmult_v2")
    ap.add_argument("--out-dir", type=Path, default=SCRATCH_PART1_OUT)
    ap.add_argument("--allow-direct-box-write", action="store_true", help="Allow direct write into canonical sdee_paper/part_1 (reserved for build_part1_sdee_assets.py)")
    ap.add_argument("--ci-center-csv", type=Path, default=VARDOMAIN_DIR / "analysis" / "part1_ci" / "bootstrap_ci_track1_center.csv")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-latent", type=int, default=128)
    ap.add_argument("--only-tf-freq", action="store_true", help="Only generate fig_p1_04_tf_vs_freq_sop_models")
    ap.add_argument("--skip-track1", action="store_true", help="Skip Track 1 sweep when only updating Track 2 or 3D t-SNE")
    ap.add_argument("--skip-track2", action="store_true", help="Skip slow Track 2 full-grid sweep when already computed")
    ap.add_argument("--width-gen-dir", type=Path, default=REPO / "data" / "vardomain" / "width_gen_p1")
    ap.add_argument("--horizontal-only", action="store_true", default=True, help="Scope strictly to f2=10Hz 2-layer horizontal IID domains")
    args = ap.parse_args()

    if args.out_dir.resolve() == BOX_PART1_ROOT.resolve() and not args.allow_direct_box_write:
        raise SystemExit(
            f"Refusing direct overwrite of canonical {BOX_PART1_ROOT}; "
            "run v3/build_part1_sdee_assets.py or pass --out-dir <scratch>."
        )

    ci_center_rows: list[dict] | None = None
    if args.ci_center_csv is not None and args.ci_center_csv.is_file():
        ci_center_rows = list(csv.DictReader(args.ci_center_csv.open()))

    out_dir = args.out_dir
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = Cache(args.cache, include_troughs=True)
    freq = np.asarray(cache.freq, dtype=np.float64)
    W20 = konno_ohmachi_matrix(freq, b=20.0)
    W40 = konno_ohmachi_matrix(freq, b=40.0)

    loaded_models: list[tuple[str, torch.nn.Module]] = []
    for lbl, ckpt in parse_models(args.models):
        m, _ = load_v3_checkpoint(ckpt, device)
        loaded_models.append((lbl, m))

    if args.only_tf_freq:
        recs_500 = [r for r in eval_records(cache, "test", families=("iid",), widths=(500,), positions=1) if r["kind"] == "run" and r["width"] == 500]
        runs_arr = np.array([int(r["index"]) for r in recs_500], dtype=np.int64)
        cov_arr = _load_cov_for_runs(runs_arr, args.h5_dir)
        order = np.argsort(cov_arr)
        pick_indices = [int(order[int(0.15 * len(order))]), int(order[int(0.50 * len(order))]), int(order[int(0.85 * len(order))])]
        sop_data = np.load(args.sop_dir / "sop_synthetic_iid.npz")

        pick_recs = [recs_500[i] for i in pick_indices]
        model_preds = {lbl: _predict_model_on_records(m, cache, pick_recs, device, batch_size=3)["log_pred"][:, CENTER_STATION, :] for lbl, m in loaded_models}
        case_panels = []
        for k, idx in enumerate(pick_indices):
            run_id = int(runs_arr[idx])
            with h5py.File(args.h5_dir / f"run_{run_id}.h5", "r") as h:
                p = h["params"].attrs
                vs1, vs2 = float(p["Vs1"]), float(p["Vs2"])
                H = float(p["H_discretized"] if "H_discretized" in p else p["H"])
                cov, ahv, rh = float(p["CoV"]), float(p["aHV"]), float(p["rH"])
            sub = f"$V_{{s1}}$={vs1:.0f}, $V_{{s2}}$={vs2:.0f} m/s, $H$={H:.0f} m\nCoV={cov:.2f}, $a_{{HV}}$={ahv:.1f}, $r_H$={rh:.1f} m"
            curves = {
                "2D OpenSees FE": sop_data["tf_true"][idx],
                "1D Elastic Col": sop_data["tf_col"][idx],
            }
            for sop_name in ("toro", "passeri", "pretell_500m", "dmult_3x", "dmult_6x"):
                if sop_name in sop_data:
                    curves[sop_name] = sop_data[sop_name][idx]
            for lbl, _ in loaded_models:
                curves[lbl] = np.exp(model_preds[lbl][k])
            case_panels.append((sub, curves))
        _plot_fig4_tf_vs_freq_sop_models(case_panels, freq, out_dir / "figures")

        iid_m = next((m for m in loaded_models if "IID-500m" in m[0]), loaded_models[0])
        mul_m = next((m for m in loaded_models if "IID-LocalScale" in m[0]), loaded_models[-1])
        _plot_fig1_tf2d_comparison(iid_m, mul_m, cache, device, out_dir / "figures", width_gen_dir=args.width_gen_dir)
        return

    # ------------------------------------------------------------------
    # TRACK 1: Center-Station 1D TF Comparison (SoP + Neural Operators)
    # ------------------------------------------------------------------
    track1_rows: list[dict] = []
    tfdiff_rows: list[dict] = []
    cov_rows: list[dict] = []
    fail_rows: list[dict] = []
    tfdiff_curves: dict[str, dict[str, np.ndarray]] = {"iid": {}, "ood_dipping": {}}
    tfdiff_iqr: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    harm_diffs_iid: dict[str, dict[str, np.ndarray]] = {}
    rec_err_iid: dict[str, dict[str, np.ndarray]] = {}
    col_err_iid: dict[str, np.ndarray] = {}
    f0_stats_iid: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cov_arr_iid: np.ndarray | None = None
    phys_params_iid: dict[str, np.ndarray] = {}
    if args.skip_track1 and args.h5_dir.is_dir():
        _r500 = [r for r in eval_records(cache, "test", families=("iid",), widths=(500,), positions=1) if r["kind"] == "run" and r["width"] == 500]
        cov_arr_iid = _load_cov_for_runs(np.array([int(r["index"]) for r in _r500], dtype=np.int64), args.h5_dir)

    fams_t1 = () if args.skip_track1 else (("iid",) if args.horizontal_only else ("iid", "ood_dipping"))
    for fam in fams_t1:
        sop_npz = args.sop_dir / f"sop_synthetic_{fam}.npz"
        sop_data = np.load(sop_npz) if sop_npz.is_file() else None
        recs = [r for r in eval_records(cache, "test", families=(fam,), positions=1) if r["kind"] == "run" and r["width"] == 500]
        runs_arr = np.array([int(r["index"]) for r in recs], dtype=np.int64)
        cov_arr = _load_cov_for_runs(runs_arr, args.h5_dir) if (fam == "iid" and args.h5_dir.is_dir()) else None
        if cov_arr is not None:
            cov_arr_iid = cov_arr
        phys_params: dict[str, np.ndarray] = {}
        if fam == "iid" and args.h5_dir.is_dir():
            for pname in ("Vs1", "Vs2", "H", "CoV", "rH", "aHV"):
                phys_params[pname] = np.empty(runs_arr.size, dtype=np.float64)
            for ri, rid in enumerate(runs_arr):
                with h5py.File(args.h5_dir / f"run_{int(rid)}.h5", "r") as h:
                    pa = h["params"].attrs
                    for pname in phys_params:
                        phys_params[pname][ri] = float(pa["H_discretized"] if (pname == "H" and "H_discretized" in pa) else pa[pname])
            phys_params["Vs2/Vs1"] = phys_params["Vs2"] / np.maximum(phys_params["Vs1"], 1.0)
            phys_params_iid = phys_params

        def _score_and_append(method_name: str, lp: np.ndarray, lt: np.ndarray, lc: np.ndarray, fm: np.ndarray) -> None:
            st = _compute_tf_metrics(lp, lt, lc, freq, fm)
            st_ko20 = _compute_tf_metrics(
                np.log(np.clip(np.exp(lp) @ W20.T, 1e-6, None)),
                np.log(np.clip(np.exp(lt) @ W20.T, 1e-6, None)),
                np.log(np.clip(np.exp(lc) @ W20.T, 1e-6, None)),
                freq, fm,
            )
            st_ko40 = _compute_tf_metrics(
                np.log(np.clip(np.exp(lp) @ W40.T, 1e-6, None)),
                np.log(np.clip(np.exp(lt) @ W40.T, 1e-6, None)),
                np.log(np.clip(np.exp(lc) @ W40.T, 1e-6, None)),
                freq, fm,
            )
            f0_nom_arr = (
                phys_params["Vs1"] / np.maximum(4.0 * phys_params["H"], 1e-6)
                if ("Vs1" in phys_params and "H" in phys_params and phys_params["Vs1"].size == lt.shape[0])
                else None
            )
            f0_d = _peak_f0_diagnostics(lp, lt, freq, fm, f0_nom_arr=f0_nom_arr)
            # Spectral bias curve masked
            diff_m = np.where(fm, lp - lt, np.nan)
            tfdiff_curves[fam][method_name] = np.nanmean(diff_m, axis=0)
            if fam == "iid" and method_name in ("pretell_500m", "dmult_3x", "GSR-ResNO (IID-500m)", "GSR-ResNO (IID-500+pads)", "GSR-ResNO (IID-LocalScale)", "GSR-ResNO (S0+IID-500m)"):
                tfdiff_iqr[method_name] = (np.nanpercentile(diff_m, 25, axis=0), np.nanpercentile(diff_m, 75, axis=0))

            if fam == "iid":
                err_p = np.abs(lp - lt)
                err_c = np.abs(lc - lt)
                harm_diffs_iid[method_name] = {}
                rec_err_iid[method_name] = {}
                for bname, lo, hi in BANDS:
                    bm = ((freq >= lo) & (freq <= hi))[None, :] & fm
                    w = bm.astype(np.float64)
                    den = np.maximum(w.sum(axis=1), 1.0)
                    rp = (err_p * w).sum(axis=1) / den
                    rc = (err_c * w).sum(axis=1) / den
                    harm_diffs_iid[method_name][bname] = rp - rc
                    rec_err_iid[method_name][bname] = rp
                    if bname not in col_err_iid:
                        col_err_iid[bname] = rc

                # Per-record f0 shift & peak ratio for Analysis B (nominal-anchored find_peaks)
                df0_arr, ar_arr = [], []
                for ri in range(lt.shape[0]):
                    f0_nom_i = float(f0_nom_arr[ri]) if f0_nom_arr is not None else None
                    pt = _detect_fundamental_peak(lt[ri], freq, fm[ri], f0_nom=f0_nom_i)
                    pp = _detect_fundamental_peak(lp[ri], freq, fm[ri], f0_nom=f0_nom_i)
                    if pt is None or pp is None:
                        continue
                    f0_t, yt = pt
                    f0_p, yp = pp
                    df0_arr.append((f0_p - f0_t) / max(f0_t, 1e-6))
                    ar_arr.append(float(np.exp(yp - yt)))
                if method_name in (
                    "pretell_500m", "dmult_3x",
                    "GSR-ResNO (IID-500m)", "GSR-ResNO (IID-500+pads)", "GSR-ResNO (IID-LocalScale)",
                    "GSR-ResNO (S0+IID-500m)", "GSR-ResNO (S0+IID-500m lowLR)",
                ):
                    f0_stats_iid[method_name] = (np.array(df0_arr), np.array(ar_arr))

                # Analysis D: Spearman failure-mode correlations with overall E_L1
                if method_name in (
                    "pretell_500m",
                    "GSR-ResNO (IID-500m)", "GSR-ResNO (IID-500+pads)", "GSR-ResNO (IID-LocalScale)",
                    "GSR-ResNO (S0+IID-500m)", "GSR-ResNO (S0+IID-500m lowLR)",
                ) and phys_params:
                    overall_rp = rec_err_iid[method_name]["overall"]
                    for pname, pvals in phys_params.items():
                        fail_rows.append({
                            "method": method_name,
                            "parameter": pname,
                            "spearman_rho_with_el1": round(_spearman_safe(overall_rp, pvals), 4),
                        })

            for b in ("low", "mid", "high", "overall"):
                if b not in st:
                    continue
                track1_rows.append({
                    "split": fam, "method": method_name, "band": b,
                    "e_l1": round(st[b]["e_l1"], 4),
                    "skill": round(st[b]["skill"], 4),
                    "ko20_skill": round(st_ko20[b]["skill"], 4),
                    "ko40_skill": round(st_ko40[b]["skill"], 4),
                    "harm_rate": round(st[b]["harm_rate"], 4),
                    "p95_harm": round(st[b]["p95_harm"], 4),
                    "pearson": round(st[b]["pearson"], 4),
                    "spearman": round(st[b]["spearman"], 4),
                    "kendall_tau": round(st[b]["kendall_tau"], 4),
                    "lins_ccc": round(st[b]["lins_ccc"], 4),
                    "anderson_a2": round(st[b]["anderson_a2"], 3),
                })
            tfdiff_rows.append({
                "split": fam, "method": method_name,
                "mid_bias": round(st["mid"]["bias"], 4), "high_bias": round(st["high"]["bias"], 4),
                "rel_f0_shift": round(f0_d["mean_rel_f0_shift"], 4),
                "abs_f0_shift": round(f0_d["abs_rel_f0_shift"], 4),
                "peak_amp_ratio": round(f0_d["mean_peak_amp_ratio"], 4),
            })
            if cov_arr is not None and cov_arr.size == lp.shape[0]:
                qs = np.quantile(cov_arr, [0.0, 1/3, 2/3, 1.0])
                for t_lbl, lo_c, hi_c in [("low_cov", qs[0] - 1e-9, qs[1]), ("mid_cov", qs[1], qs[2]), ("high_cov", qs[2], qs[3] + 1e-9)]:
                    sel = (cov_arr > lo_c) & (cov_arr <= hi_c)
                    if not np.any(sel):
                        continue
                    stc = _compute_tf_metrics(lp[sel], lt[sel], lc[sel], freq, fm[sel])
                    for b in ("mid", "high", "overall"):
                        if b in stc:
                            cov_rows.append({
                                "cov_tertile": t_lbl, "method": method_name, "band": b,
                                "skill": round(stc[b]["skill"], 4),
                                "harm_rate": round(stc[b]["harm_rate"], 4),
                                "e_l1": round(stc[b]["e_l1"], 4),
                            })

        if sop_data is not None:
            lt = np.log(np.clip(sop_data["tf_true"], 1e-6, None))
            lc = np.log(np.clip(sop_data["tf_col"], 1e-6, None))
            fm = np.asarray(sop_data["f_mask"], dtype=bool)
            for sop_name in ("toro", "passeri", "pretell_500m", "dmult_3x", "dmult_6x"):
                if sop_name in sop_data:
                    lp = np.log(np.clip(sop_data[sop_name], 1e-6, None))
                    _score_and_append(sop_name, lp, lt, lc, fm)

        for lbl, model in loaded_models:
            pred = _predict_model_on_records(model, cache, recs, device, batch_size=args.batch)
            _score_and_append(
                lbl,
                pred["log_pred"][:, CENTER_STATION, :],
                pred["log_true"][:, CENTER_STATION, :],
                pred["log_prior"][:, CENTER_STATION, :],
                pred["f_mask"][:, CENTER_STATION, :],
            )

    if not args.skip_track1:
        _save_csv_tex(track1_rows, out_dir / "tables" / "track1_center_sop_metrics")
        _save_csv_tex(tfdiff_rows, out_dir / "tables" / "track1_tf_diff_diagnostics")
        _save_csv_tex(cov_rows, out_dir / "tables" / "track1_cov_stratified")
        _save_csv_tex(fail_rows, out_dir / "tables" / "failure_mode_correlations")
        _plot_fig2a_skill_comparison(track1_rows, out_dir / "figures", ci_center_rows=ci_center_rows)
        _plot_fig2b_harm_rate_and_severity(track1_rows, harm_diffs_iid, out_dir / "figures")
        _plot_fig2c_spectral_bias_vs_freq(tfdiff_curves, tfdiff_iqr, freq, out_dir / "figures")
        if cov_arr_iid is not None:
            _plot_fig5_cov_sensitivity(cov_arr_iid, rec_err_iid, col_err_iid, out_dir / "figures")
        if "rH" in phys_params_iid and "aHV" in phys_params_iid:
            _plot_fig5b_rh_ahv_sensitivity(phys_params_iid["rH"], phys_params_iid["aHV"], rec_err_iid, col_err_iid, out_dir / "figures")
        _plot_fig6_f0_and_peak_amp(f0_stats_iid, out_dir / "figures")
        _plot_fig7_spatial_coherence(loaded_models, cache, device, out_dir / "figures", batch_size=args.batch)
        _plot_fig8_corr_vs_l1_misfit(track1_rows, out_dir / "figures")

    # ------------------------------------------------------------------
    # TRACK 2: 2D TF Heatmap & Pure f2 == 10.0 Hz Horizontal Width Stratification (<500 / 500 / >500 m)
    # ------------------------------------------------------------------
    wg_files_all = [p for p in sorted(args.width_gen_dir.glob("*.npz")) if "cov0" not in p.stem] if args.width_gen_dir.is_dir() else []
    wg_narrow = []
    wg_wide = []
    for p_wg in wg_files_all:
        d_wg = np.load(p_wg)
        if abs(float(d_wg["f2_hz"]) - 10.0) > 1e-2:
            raise ValueError(f"Refusing f2 != 10.0 Hz file in Part 1 Track 2: {p_wg}")
        w_wg = int(d_wg["vs"].shape[1])
        if w_wg < 500:
            wg_narrow.append(p_wg)
        elif w_wg > 500:
            wg_wide.append(p_wg)

    if not args.skip_track2:
        track2_rows: list[dict] = []
        if wg_narrow:
            for lbl, model in loaded_models:
                pred = _predict_model_on_width_gen_files(model, wg_narrow, freq, device)
                st = _compute_tf_metrics(pred["log_pred"], pred["log_true"], pred["log_prior"], freq, pred["f_mask"])
                for b in ("low", "mid", "high", "overall"):
                    if b in st:
                        track2_rows.append({
                            "split": "horiz_50_250m", "width_bucket": "W<500m", "method": lbl, "band": b,
                            "skill_2d": round(st[b]["skill"], 4), "harm_rate_2d": round(st[b]["harm_rate"], 4),
                            "e_l1_2d": round(st[b]["e_l1"], 4), "pearson_2d": round(st[b]["pearson"], 4),
                        })

        recs_500_t2 = [
            r for r in eval_records(cache, "test", families=("iid",), widths=(500,), positions=1)
            if r["kind"] == "run" and r["width"] == 500
        ]
        for r5 in recs_500_t2:
            camp5, j5 = cache.campaign(int(r5["index"]))
            if abs(float(camp5.f2[j5]) - 10.0) > 1e-2:
                raise ValueError(f"Refusing f2 != 10.0 Hz in iid:test run index {r5['index']}")
        for lbl, model in loaded_models:
            pred = _predict_model_on_records(model, cache, recs_500_t2, device, batch_size=args.batch)
            valid = pred["valid"]
            st = _compute_tf_metrics(pred["log_pred"][valid], pred["log_true"][valid], pred["log_prior"][valid], freq, pred["f_mask"][valid])
            for b in ("low", "mid", "high", "overall"):
                if b in st:
                    track2_rows.append({
                        "split": "iid_500m", "width_bucket": "W=500m", "method": lbl, "band": b,
                        "skill_2d": round(st[b]["skill"], 4), "harm_rate_2d": round(st[b]["harm_rate"], 4),
                        "e_l1_2d": round(st[b]["e_l1"], 4), "pearson_2d": round(st[b]["pearson"], 4),
                    })

        if wg_wide:
            for lbl, model in loaded_models:
                pred = _predict_model_on_width_gen_files(model, wg_wide, freq, device)
                st = _compute_tf_metrics(pred["log_pred"], pred["log_true"], pred["log_prior"], freq, pred["f_mask"])
                for b in ("low", "mid", "high", "overall"):
                    if b in st:
                        track2_rows.append({
                            "split": "horiz_1000_1500m", "width_bucket": "W>500m", "method": lbl, "band": b,
                            "skill_2d": round(st[b]["skill"], 4), "harm_rate_2d": round(st[b]["harm_rate"], 4),
                            "e_l1_2d": round(st[b]["e_l1"], 4), "pearson_2d": round(st[b]["pearson"], 4),
                        })

        _save_csv_tex(track2_rows, out_dir / "tables" / "track2_2d_heatmap_width_ablation")

        # Compare fixed-width IID-500m vs scale-calibrated IID-LocalScale across f2=10Hz widths
        ref_m = next((m for m in loaded_models if "IID-500m" == m[0].replace("GSR-ResNO (", "").rstrip(")") or "IID-500m" in m[0]), loaded_models[0])
        pri_m = next((m for m in loaded_models if "IID-LocalScale" in m[0]), loaded_models[-1])
        _plot_fig1_tf2d_comparison(ref_m, pri_m, cache, device, out_dir / "figures", width_gen_dir=args.width_gen_dir)

    # ------------------------------------------------------------------
    # LATENT SPACE EXPLORATION (3D t-SNE + TwoNN Intrinsic Dim on Pure f2 == 10.0 Hz 2-Layer Horizontal Variable Soil)
    # ------------------------------------------------------------------
    latent_rows: list[dict] = []
    iid_train_recs = [r for r in eval_records(cache, "train", iid_limit=args.max_latent, families=("iid",), widths=(500,), positions=1) if r["kind"] == "run" and r["width"] == 500]
    iid_test_500 = [r for r in eval_records(cache, "test", families=("iid",), widths=(500,), positions=1) if r["kind"] == "run" and r["width"] == 500]
    if cov_arr_iid is not None and cov_arr_iid.size == len(iid_test_500):
        low_cov_recs = [r for r, c in zip(iid_test_500, cov_arr_iid) if c <= 0.15][: args.max_latent // 2]
        hi_cov_recs = [r for r, c in zip(iid_test_500, cov_arr_iid) if c > 0.15][: args.max_latent // 2]
    else:
        low_cov_recs = iid_test_500[: args.max_latent // 2]
        hi_cov_recs = iid_test_500[args.max_latent // 2 : args.max_latent]
    split_recs: dict[str, tuple[str, list]] = {
        "iid:test (500 m, CoV<=0.15)": ("cache", low_cov_recs),
        "iid:test (500 m, CoV>0.15)": ("cache", hi_cov_recs),
        "Horiz var-soil (50-250 m)": ("wg", wg_narrow),
        "Horiz var-soil (1000-1500 m)": ("wg", wg_wide),
    }
    dom_style = {
        "iid:train (500 m)": ("#7F7F7F", "o", 0.30),
        "iid:test (500 m, CoV<=0.15)": ("#0072B2", "o", 0.72),
        "iid:test (500 m, CoV>0.15)": ("#009E73", "^", 0.75),
        "Horiz var-soil (50-250 m)": ("#E69F00", "D", 0.85),
        "Horiz var-soil (1000-1500 m)": ("#D55E00", "s", 0.85),
    }

    n_m = len(loaded_models)
    if n_m > 3:
        nrows_l, ncols_l = 2, int(np.ceil(n_m / 2))
        fig = plt.figure(figsize=(W_DOUBLE, 140 * MM_TO_IN))
        axes_3d = [fig.add_subplot(nrows_l, ncols_l, idx + 1, projection="3d") for idx in range(n_m)]
    else:
        fig = plt.figure(figsize=(W_DOUBLE, 82 * MM_TO_IN))
        axes_3d = [fig.add_subplot(1, n_m, idx + 1, projection="3d") for idx in range(n_m)]
    for col_i, (lbl, model) in enumerate(loaded_models):
        if not hasattr(model, "encode_fields"):
            continue
        z_tr = _extract_latent_embeddings(model, cache, iid_train_recs, device, batch_size=args.batch, max_records=args.max_latent)
        mu = z_tr.mean(axis=0, keepdims=True)
        sd = np.maximum(z_tr.std(axis=0, keepdims=True), 1e-6)
        z_tr_n = (z_tr - mu) / sd
        _, svals, _ = np.linalg.svd(z_tr_n, full_matrices=False)
        ev = (svals ** 2) / np.maximum((svals ** 2).sum(), 1e-12)
        pr = float((ev.sum() ** 2) / np.maximum((ev ** 2).sum(), 1e-12))
        id_twonn_tr = _twonn_intrinsic_dim(z_tr_n)

        all_z = [z_tr_n]
        all_labels = ["iid:train (500 m)"] * z_tr_n.shape[0]
        for sname, (skind, srecs) in split_recs.items():
            if not srecs:
                continue
            if skind == "wg":
                z_sp = _extract_latent_embeddings_width_gen(model, srecs, device)
            else:
                z_sp = _extract_latent_embeddings(model, cache, srecs, device, batch_size=args.batch, max_records=args.max_latent)
            z_sp_n = (z_sp - mu) / sd
            dists = np.linalg.norm(z_sp_n[:, None, :] - z_tr_n[None, :, :], axis=-1).min(axis=1)
            id_sp = _twonn_intrinsic_dim(z_sp_n)
            latent_rows.append({
                "model": lbl,
                "split": sname,
                "iid_part_ratio": round(pr, 2),
                "twonn_id_train": round(id_twonn_tr, 2),
                "twonn_id_split": round(id_sp, 2),
                "mean_nn_dist_to_iid500": round(float(np.mean(dists)), 3),
                "p95_nn_dist_to_iid500": round(float(np.percentile(dists, 95)), 3),
            })
            all_z.append(z_sp_n)
            all_labels.extend([sname] * z_sp_n.shape[0])

        Z_cat = np.vstack(all_z)
        n_nb = min(12, Z_cat.shape[0] - 2)
        tw_by_perp: dict[int, float] = {}
        emb3d = None
        for p_try in (10, 30, 50):
            p_eff = min(p_try, max(5, Z_cat.shape[0] // 5))
            e_try = TSNE(n_components=3, perplexity=p_eff, init="pca", learning_rate="auto", random_state=0).fit_transform(Z_cat)
            tw_by_perp[p_try] = float(trustworthiness(Z_cat, e_try, n_neighbors=n_nb))
            if p_try == 30 or emb3d is None:
                emb3d = e_try

        for r_row in latent_rows:
            if r_row["model"] == lbl:
                r_row["tw_perp10"] = round(tw_by_perp[10], 3)
                r_row["tw_perp30"] = round(tw_by_perp[30], 3)
                r_row["tw_perp50"] = round(tw_by_perp[50], 3)

        ax = axes_3d[col_i]
        labels_arr = np.array(all_labels)
        for dname, (dcol, dmk, dalpha) in dom_style.items():
            sel = labels_arr == dname
            if np.any(sel):
                ax.scatter(emb3d[sel, 0], emb3d[sel, 1], emb3d[sel, 2], s=8, color=dcol, marker=dmk, alpha=dalpha, label=dname)
        ax.view_init(elev=22, azim=35)
        short_lbl = lbl.replace("GSR-ResNO ", "")
        ax.set_title(f"{short_lbl}\nID={id_twonn_tr:.1f}, PR={pr:.1f}, TW={tw_by_perp[30]:.2f}", fontsize=6.6, pad=2)
        ax.text2D(0.02, 0.98, f"({'abcdef'[col_i]})", transform=ax.transAxes, fontsize=9.0, fontweight="bold", va="top")
        ax.set_xlabel("t-SNE 1", fontsize=6.5, labelpad=1)
        ax.set_ylabel("t-SNE 2", fontsize=6.5, labelpad=1)
        ax.set_zlabel("t-SNE 3", fontsize=6.5, labelpad=1)
        ax.tick_params(labelsize=6.5, pad=-1)
        ax.set_box_aspect((1.0, 1.0, 1.0), zoom=0.86)

    handles, leg_labels = axes_3d[0].get_legend_handles_labels()
    fig.subplots_adjust(top=0.85, bottom=0.10, wspace=0.18, hspace=0.40)
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=5, frameon=False, fontsize=6.5)
    _save_fig(fig, out_dir / "figures", "fig_p1_03_latent_coverage", pad_inches=0.14)
    _save_csv_tex(latent_rows, out_dir / "tables" / "latent_coverage_metrics")
    print(f"Wrote all Part 1 outputs to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
