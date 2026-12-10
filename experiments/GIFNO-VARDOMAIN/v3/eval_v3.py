#!/usr/bin/env python3
"""Apples-to-apples float32 evaluation of SeisOperatorV3 vs 1D column and P128n128.

Scores:
1. Cache splits: ``iid:val``, ``iid:test``, ``ood_dipping:val``, ``ood_dipping:test``,
   and ``manifold:val`` (both masked f <= f_res and unmasked 0.1-10 Hz).
2. External diagnostic basins: ``nice_pey`` (Peyrusse 2014 Nice), ``nice``
   (Semblat 2003 Nice), and ``ti`` (Treasure Island), including rock-flank
   residual check on ``nice_pey``.
3. Exact consistency probes: ``homogeneous_column``, ``cov0``, and ``mirror``.

Usage:
    .venv/bin/python experiments/GIFNO-VARDOMAIN/v3/eval_v3.py \\
        --ckpt checkpoints/vardomain/v3_operator/tier1_a2a_warped_s0/best_model.pt \\
        --cache data/vardomain/cache
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
CASE7A_DIR = VARDOMAIN_DIR.parents[1] / "experiments" / "case7a"
for p in (str(VARDOMAIN_DIR), str(CASE7A_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from case7_crops import qvs_xi  # noqa: E402
from data import Cache, eval_records  # noqa: E402
from section_1d import RHO, outcrop_tf_rayleigh, rayleigh_coefficients  # noqa: E402
from v3.operator_v3 import SeisOperatorV3  # noqa: E402
from v3.physics_invariants import (  # noqa: E402
    VS_REF_MPS,
    ZETA_REF,
    resolve_ablation_channels,
    resolved_frequency_mask,
)
from v3.train_v3 import FastV3Dataset, collate_v3, run_consistency_probes  # noqa: E402

BANDS = (
    ("low", 0.1, 0.4),
    ("mid", 0.4, 2.5),
    ("high", 2.5, 10.0),
    ("overall", 0.1, 10.0),
)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return float(np.sum(a * b) / den) if den > 1e-12 else 0.0


def _calib_slope(g_pred: np.ndarray, g_true: np.ndarray) -> float:
    x = g_true.ravel().astype(np.float64)
    y = g_pred.ravel().astype(np.float64)
    den = float(np.sum(x * x))
    return float(np.sum(x * y) / den) if den > 1e-12 else 0.0


def _hifreq_diagnostics(g_pred: np.ndarray, g_true: np.ndarray, freq: np.ndarray) -> dict[str, float]:
    """Compute high-band (2.5-10 Hz) calibration slope, RMS ratio, H1_f, and envelope vs fine-fringe skill."""
    from scipy.ndimage import gaussian_filter1d

    hi = (freq >= 2.5) & (freq <= 10.0)
    if not np.any(hi):
        return {}
    gp = np.asarray(g_pred, dtype=np.float64)
    gt = np.asarray(g_true, dtype=np.float64)
    t_hi = gt[..., hi]
    p_hi = gp[..., hi]
    rms_t = float(np.sqrt(np.mean(t_hi * t_hi)))
    rms_p = float(np.sqrt(np.mean(p_hi * p_hi)))

    t_env = gaussian_filter1d(gt, sigma=25.0, axis=-1)[..., hi]
    p_env = gaussian_filter1d(gp, sigma=25.0, axis=-1)[..., hi]
    t_fin = t_hi - t_env
    p_fin = p_hi - p_env
    env_skill = 1.0 - float(np.mean(np.abs(p_env - t_env))) / max(float(np.mean(np.abs(t_env))), 1e-9)
    fin_skill = 1.0 - float(np.mean(np.abs(p_fin - t_fin))) / max(float(np.mean(np.abs(t_fin))), 1e-9)
    fin_eratio = float(np.sqrt(np.mean(p_fin * p_fin))) / max(float(np.sqrt(np.mean(t_fin * t_fin))), 1e-9)

    # Konno-Ohmachi-like smoothed envelope (sigma=12 bins ~ b=20)
    t_ko = gaussian_filter1d(gt, sigma=12.0, axis=-1)[..., hi]
    p_ko = gaussian_filter1d(gp, sigma=12.0, axis=-1)[..., hi]
    ko_l1 = float(np.mean(np.abs(p_ko - t_ko)))
    ko_col_l1 = float(np.mean(np.abs(t_ko)))

    h1_err = float(np.mean(np.abs(np.diff(p_hi, axis=-1) - np.diff(t_hi, axis=-1)))) if p_hi.shape[-1] > 1 else 0.0
    h1_col = float(np.mean(np.abs(np.diff(t_hi, axis=-1)))) if t_hi.shape[-1] > 1 else 1e-9

    return {
        "calib_slope_high": _calib_slope(p_hi, t_hi),
        "rms_ratio_high": rms_p / max(rms_t, 1e-9),
        "r_g_high": _pearson(p_hi, t_hi),
        "env_skill_high": env_skill,
        "fine_skill_high": fin_skill,
        "fine_E_ratio_high": fin_eratio,
        "ko20_env_l1_high": ko_l1,
        "ko20_env_skill_high": 1.0 - ko_l1 / max(ko_col_l1, 1e-9),
        "h1_f_err_high": h1_err,
        "h1_f_skill_high": 1.0 - h1_err / max(h1_col, 1e-9),
    }


def load_v3_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[SeisOperatorV3, dict]:
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = blob["config"]
    arch_version = cfg.get("arch_version")
    if arch_version is None:
        arch_version = "v3_1" if bool(cfg.get("v3_1", False)) else "v3_0"
    raw_radii = cfg.get("gate_radii_m", (50, 200, 600, 1200))
    if isinstance(raw_radii, str):
        gate_radii_m = tuple(int(x.strip()) for x in raw_radii.split(",") if x.strip()) or (50, 200, 600, 1200)
    else:
        gate_radii_m = tuple(int(x) for x in raw_radii)
    ablate_channels = cfg.get("ablate_channels")
    if ablate_channels is None:
        ablate_channels = resolve_ablation_channels(cfg.get("ablate_groups", ""))
    model = SeisOperatorV3(
        readout=str(cfg.get("readout", "warped")),
        base_channels=int(cfg.get("base_channels", 32)),
        n_scatter_steps=int(cfg.get("eval_scatter_steps", cfg.get("n_scatter_steps", 2))),
        use_reflect_spectral=bool(cfg.get("use_reflect_spectral", False)),
        parity_equivariant=not bool(cfg.get("no_parity", False)),
        head_hidden=int(cfg.get("head_hidden", 48)),
        gate_radii_m=gate_radii_m,
        v3_1=bool(cfg.get("v3_1", arch_version != "v3_0")),
        arch_version=str(arch_version),
        xf_hidden=int(cfg.get("xf_hidden", 64)),
        f_coarse=int(cfg.get("f_coarse", 192)),
        use_rayleigh_anchors=not bool(cfg.get("no_rayleigh_anchors", False)),
        band_split_mode=str(cfg.get("band_split_mode", "none")),
        coarse_contrast_radius_m=float(cfg.get("coarse_contrast_radius_m", 500.0)),
        alpha_mask_attn=bool(cfg.get("alpha_mask_attn", False)),
        min_decay_per_cell=float(cfg.get("min_decay_per_cell", 0.0)),
        ablate_channels=tuple(int(c) for c in ablate_channels),
    )
    model.load_state_dict(blob["state_dict"])
    model.to(device).eval()
    return model, cfg


@torch.no_grad()
def score_cache_split(
    model: SeisOperatorV3,
    cache: Cache,
    split: str,
    family: str,
    device: torch.device,
    *,
    batch_size: int = 4,
    mask_fres: bool = True,
) -> dict:
    want_complex = model.readout_kind == "complex"
    if family == "manifold":
        recs = [
            r for r in eval_records(cache, split, families=(), positions=1)
            if r["kind"] == "section" and r.get("section_prefix", "manifold") != "canon"
        ]
    elif family == "canon":
        recs = [
            r for r in eval_records(cache, split, families=(), positions=1)
            if r["kind"] == "section" and r.get("section_prefix") == "canon"
        ]
    else:
        recs = [r for r in eval_records(cache, split, families=(family,), positions=1) if r["kind"] == "run" and r["width"] == 500]
    if not recs:
        return {}
    ds = FastV3Dataset(cache, recs, 0, jitter=False, return_complex=want_complex)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_v3, num_workers=0)
    freq_hz = torch.as_tensor(cache.freq, dtype=torch.float32, device=device)

    err_sum = {b[0]: 0.0 for b in BANDS}
    pri_sum = {b[0]: 0.0 for b in BANDS}
    cnt_sum = {b[0]: 0.0 for b in BANDS}
    g_p_mid, g_t_mid = [], []
    g_p_hi, g_t_hi = [], []
    harmed = 0
    total_rec = 0

    for batch in loader:
        lv = batch["log_vs"].to(device)
        lz = batch["log_zeta"].to(device)
        rm = batch["row_mask"].to(device)
        lf1 = batch["log_f1"].to(device)
        lf2 = batch["log_f2"].to(device)
        query = batch["query"].to(device)
        target = batch["target"].to(device)
        prior = batch["prior"].to(device)
        valid = batch["valid"].to(device)
        prior_c = batch["prior_c"].to(device) if batch["prior_c"] is not None else None

        out = model.forward_fields(lv, lz, rm, lf1, lf2, query, prior, freq_hz, prior_complex=prior_c)
        pred_log = out["log_tf_pred"].float()
        base_mask = valid.unsqueeze(-1).expand_as(pred_log)
        if mask_fres:
            base_mask = base_mask & resolved_frequency_mask(out["f_res_hz"], freq_hz)

        abs_err = (pred_log - target.float()).abs()
        abs_pri = (prior.float() - target.float()).abs()

        for bname, lo, hi in BANDS:
            bm = (freq_hz >= lo) & (freq_hz <= hi)
            m = (base_mask & bm.view(1, 1, -1)).float()
            err_sum[bname] += float((abs_err * m).sum().item())
            pri_sum[bname] += float((abs_pri * m).sum().item())
            cnt_sum[bname] += float(m.sum().item())

        mid_m = base_mask & ((freq_hz >= 0.4) & (freq_hz <= 2.5)).view(1, 1, -1)
        if mid_m.any():
            g_p_mid.append((pred_log - prior.float())[mid_m].cpu().numpy())
            g_t_mid.append((target.float() - prior.float())[mid_m].cpu().numpy())

        hi_m = base_mask & ((freq_hz >= 2.5) & (freq_hz <= 10.0)).view(1, 1, -1)
        if hi_m.any():
            g_p_hi.append((pred_log - prior.float())[hi_m].cpu().numpy())
            g_t_hi.append((target.float() - prior.float())[hi_m].cpu().numpy())

        ov = base_mask.float()
        rec_cnt = ov.sum(dim=(1, 2))
        rec_err = (abs_err * ov).sum(dim=(1, 2)) / rec_cnt.clamp_min(1.0)
        rec_pri = (abs_pri * ov).sum(dim=(1, 2)) / rec_cnt.clamp_min(1.0)
        good = rec_cnt > 0
        harmed += int(((rec_err > rec_pri) & good).sum().item())
        total_rec += int(good.sum().item())

    out_dict: dict = {"n_records": len(recs), "harm_rate_overall": harmed / max(total_rec, 1), "bands": {}}
    for bname, _, _ in BANDS:
        me = err_sum[bname] / max(cnt_sum[bname], 1.0)
        mp = pri_sum[bname] / max(cnt_sum[bname], 1.0)
        out_dict["bands"][bname] = {"v3_log_l1": me, "col_log_l1": mp, "skill": 1.0 - me / max(mp, 1e-8)}
    if g_p_mid:
        out_dict["calib_slope_mid"] = _calib_slope(np.concatenate(g_p_mid), np.concatenate(g_t_mid))
    if g_p_hi:
        p_hi_all = np.concatenate(g_p_hi)
        t_hi_all = np.concatenate(g_t_hi)
        out_dict["calib_slope_high"] = _calib_slope(p_hi_all, t_hi_all)
        out_dict["rms_ratio_high"] = float(np.sqrt(np.mean(p_hi_all**2)) / max(np.sqrt(np.mean(t_hi_all**2)), 1e-9))
    return out_dict


@torch.no_grad()
def score_external_basin(
    model: SeisOperatorV3,
    name: str,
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
    f1 = float(meta["f1_hz"])
    f2 = float(meta["f2_hz"])
    sc = np.load(score_npz_path)
    freq = np.asarray(sc["freq"], dtype=np.float64)
    x_m = np.asarray(sc["x_m"], dtype=np.float64)
    tf_true = np.asarray(sc["tf_opensees"], dtype=np.float64)
    g_true = np.asarray(sc["g_true"], dtype=np.float64)
    g_p128 = np.asarray(sc["g_pred"], dtype=np.float64)
    log_true = np.log(np.maximum(tf_true, 1e-6))
    log_col = log_true - g_true
    log_p128 = log_col + g_p128

    # Width-native replicate-padded 2D fields (works for any section width, e.g. 1500m, 2000m, 2100m+).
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
        prior_c_np = np.stack([tf1d_c.real, tf1d_c.imag], axis=-1).astype(np.float32)
        prior_c_t = torch.from_numpy(prior_c_np).unsqueeze(0).to(device)

    out = model.forward_fields(lv_t, lz_t, rm_t, lf1_t, lf2_t, query, prior_t, freq_t, prior_complex=prior_c_t)
    g_v3 = out["g_pred"][0].float().cpu().numpy()
    log_v3 = log_col + g_v3

    bands_out = {}
    for bname, lo, hi in BANDS:
        m = (freq >= lo) & (freq <= hi)
        bands_out[bname] = {
            "v3_log_l1": float(np.mean(np.abs(log_v3[:, m] - log_true[:, m]))),
            "p128_log_l1": float(np.mean(np.abs(log_p128[:, m] - log_true[:, m]))),
            "col_log_l1": float(np.mean(np.abs(log_col[:, m] - log_true[:, m]))),
            "v3_pearson": _pearson(log_v3[:, m], log_true[:, m]),
            "p128_pearson": _pearson(log_p128[:, m], log_true[:, m]),
            "col_pearson": _pearson(log_col[:, m], log_true[:, m]),
        }

    result = {
        "site": name,
        "n_stations": int(x_m.size),
        "bands": bands_out,
        "hifreq": _hifreq_diagnostics(g_v3, g_true, freq),
        "v3_max_abs_g": float(np.max(np.abs(g_v3))),
        "p128_max_abs_g": float(np.max(np.abs(g_p128))),
    }
    if name in ("nice_pey", "nice_pey_100s"):
        # Pure rock flanks on Peyrusse Nice (x < 200 m or x > 1300 m)
        flanks = (x_m < 200.0) | (x_m > 1300.0)
        if np.any(flanks):
            result["flank_v3_mean_abs_g"] = float(np.mean(np.abs(g_v3[flanks])))
            result["flank_p128_mean_abs_g"] = float(np.mean(np.abs(g_p128[flanks])))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_v3_checkpoint(args.ckpt, device)
    cache = Cache(args.cache, include_troughs=True)
    freq_t = torch.as_tensor(cache.freq, dtype=torch.float32, device=device)

    report: dict = {
        "ckpt": str(args.ckpt),
        "readout": cfg.get("readout"),
        "consistency_probes": run_consistency_probes(model, freq_t, device),
        "splits_masked_fres": {},
        "splits_unmasked": {},
        "external": {},
    }

    for split, fam in (
        ("val", "iid"),
        ("test", "iid"),
        ("val", "ood_dipping"),
        ("test", "ood_dipping"),
        ("val", "manifold"),
        ("val", "canon"),
    ):
        key = f"{fam}:{split}"
        res_m = score_cache_split(model, cache, split, fam, device, batch_size=args.batch, mask_fres=True)
        if res_m:
            report["splits_masked_fres"][key] = res_m
            report["splits_unmasked"][key] = score_cache_split(model, cache, split, fam, device, batch_size=args.batch, mask_fres=False)

    ext_root = VARDOMAIN_DIR / "external" / "grids"
    ext_specs = (
        ("nice_pey", ext_root / "nice_pey" / "section_1500.npz", ext_root / "nice_pey" / "run" / "score.npz", ext_root / "nice_pey" / "run" / "score.json", 999.0),
        ("nice_pey_100s", ext_root / "nice_pey" / "section_1500.npz", ext_root / "nice_pey" / "run_100s" / "score.npz", ext_root / "nice_pey" / "run_100s" / "score.json", 999.0),
        ("nice", ext_root / "nice_vs.npz", ext_root / "nice_run" / "nice_score.npz", ext_root / "nice_run" / "nice_score.json", 1399.0),
        ("ti", ext_root / "ti_center_vs.npz", ext_root / "ti_run" / "score.npz", ext_root / "ti_run" / "score.json", 760.0),
    )
    for name, gp, sp, jp, cut in ext_specs:
        if gp.is_file() and sp.is_file() and jp.is_file():
            report["external"][name] = score_external_basin(model, name, gp, sp, jp, cut, device)

    out_path = args.out_json or (args.ckpt.parent / "eval_v3.json")
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
