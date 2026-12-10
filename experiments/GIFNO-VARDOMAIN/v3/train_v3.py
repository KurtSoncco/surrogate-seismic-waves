#!/usr/bin/env python3
"""Train SeisOperatorV3 with exact 1D/parity invariants and dispersion masking.

Writes exclusively under ``checkpoints/vardomain/v3_operator/<run_name>/`` and
never touches frozen P128n128 or DeepONet-Residual checkpoints.

Examples:
    # Fast local smoke check on GPU
    python -m v3.train_v3 --smoke --cache ../../data/vardomain/cache --out ../../checkpoints/vardomain/v3_operator/smoke

    # Ablation A2a (Frequency-Warped + 1D OT loss on Tier 1 with troughs included)
    python -m v3.train_v3 --readout warped --include-troughs --near-1d-share 0.05 \\
        --cache ../../data/vardomain/cache --out ../../checkpoints/vardomain/v3_operator/a2a_warped_s0
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
if str(VARDOMAIN_DIR) not in sys.path:
    sys.path.insert(0, str(VARDOMAIN_DIR))

from data import (  # noqa: E402
    Cache,
    IID_STRIP0,
    KIND_RUN,
    KIND_SECTION,
    RUN_STATION_SPACING_M,
    STAGE_UNIFIED,
    STATION_MARGIN_M,
    TRAIN_STRIDE_M,
    W_MIN_M,
    _loader_threads,
    _subsample,
    eval_records,
    iid_start_range,
    resample_columns,
    training_records,
)
from sampling import QuotaBatchSampler, batches_per_epoch  # noqa: E402
from v3.operator_v3 import SeisOperatorV3  # noqa: E402
from v3.ot_spectral_loss import ShiftAwareSpectralLoss  # noqa: E402
from v3.physics_invariants import (  # noqa: E402
    VS_REF_MPS,
    ZETA_REF,
    resolve_ablation_channels,
    resolved_frequency_mask,
)

PROJECT_ROOT = VARDOMAIN_DIR.parents[1]
BLOCKED_OUT = ("GIFNO-FDO-XT-LOGLO-POD", "DeepONet-Residual/checkpoints", "tier2_pod64_full7680", "v2_ablations/P128n128")


def _guard_out(out: Path) -> None:
    resolved = str(out.resolve())
    for forbidden in BLOCKED_OUT:
        if forbidden in resolved:
            raise ValueError(f"Refusing to write into frozen directory {forbidden!r}: {resolved}")


class FastV3Dataset(torch.utils.data.Dataset):
    """Lightweight variable-width dataset for SeisOperatorV3.

    Avoids allocating 11x256x4000 float32 canvases and running per-column
    Python loops in ``encode_metric``. Packs only the active ``(H, W + 2*pad)``
    strip directly into the 5 fields SeisOperatorV3 consumes (log_vs, log_zeta,
    row_mask, log_f1, log_f2) and only the valid stations ``(K,)``.
    """

    def __init__(
        self,
        cache: Cache,
        records: list[dict],
        seed: int,
        *,
        jitter: bool = False,
        return_complex: bool = False,
        pad_m: int = 384,
        pad_jitter_range: tuple[int, int] | None = None,
        batch_group_size: int = 8,
        max_stations: int = 0,
        iid_widths: tuple[int, ...] = (500,),
    ):
        self.cache = cache
        self.records = records
        self.seed = int(seed)
        self.jitter = bool(jitter)
        self.return_complex = bool(return_complex)
        self.pad_m = int(pad_m)
        self.pad_jitter_range = pad_jitter_range
        self.batch_group_size = max(1, int(batch_group_size))
        self.max_stations = max(0, int(max_stations))
        self.iid_widths = tuple(int(w) for w in iid_widths) if iid_widths else (500,)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx]
        rng = np.random.default_rng([self.seed, self.epoch, int(rec["draw"])])
        if rec.get("fixed"):
            width, start = int(rec["width"]), int(rec["start"])
        else:
            camp, _ = self.cache.campaign(rec["index"])
            width = int(rng.choice(self.iid_widths)) if len(self.iid_widths) > 1 else int(self.iid_widths[0])
            lo, hi = iid_start_range(width, IID_STRIP0 + np.asarray(camp.rec_x))
            if hi < lo:
                width = W_MIN_M
                lo, hi = iid_start_range(width, IID_STRIP0 + np.asarray(camp.rec_x))
            hi = max(hi, lo)
            start = int(rng.integers(lo, hi + 1))

        offset = 0.0
        if self.jitter:
            spacing = TRAIN_STRIDE_M if rec["kind"] == "section" else RUN_STATION_SPACING_M
            offset = float(rng.uniform(0.0, spacing))

        kind = KIND_SECTION if rec["kind"] == "section" else KIND_RUN
        tf_c_raw: np.ndarray | None = None
        prior_c_raw: np.ndarray | None = None
        if kind == KIND_RUN:
            camp, j = self.cache.campaign(int(rec["index"]))
            n_active = int(camp.n_active[j])
            src = np.arange(width, dtype=np.float64) + (start + offset - IID_STRIP0)
            vs = resample_columns(np.asarray(camp.vs[j, :n_active], dtype=np.float64), src)
            zeta = resample_columns(np.asarray(camp.zeta[j, :n_active], dtype=np.float64), src)
            f1_hz, f2_hz = float(camp.f1[j]), float(camp.f2[j])
            x_local = (IID_STRIP0 + camp.rec_x - start - offset).astype(np.float64)
            log_tf = np.asarray(camp.log_tf[j], dtype=np.float32)
            log_prior = np.asarray(camp.log_tf1d[j], dtype=np.float32)
            if self.return_complex and camp.tf_complex is not None and camp.tf1d_complex is not None:
                tf_c_raw = np.asarray(camp.tf_complex[j], dtype=np.float32)
                prior_c_raw = np.asarray(camp.tf1d_complex[j], dtype=np.float32)
            keep = (x_local >= STATION_MARGIN_M) & (x_local <= width - STATION_MARGIN_M)
        else:
            sec = self.cache.sections[int(rec["index"])]
            n_active = sec.vs.shape[0]
            width = min(width, sec.lx)
            start = min(start, max(0, sec.lx - width))
            src = np.arange(width, dtype=np.float64) + (start + offset)
            vs = resample_columns(np.asarray(sec.vs, dtype=np.float64), src)
            zeta = resample_columns(np.asarray(sec.zeta, dtype=np.float64), src)
            x_local = sec.x_m.astype(np.float64) - start - offset
            keep = (x_local >= STATION_MARGIN_M) & (x_local <= width - STATION_MARGIN_M)
            keep &= _subsample(sec.x_m.astype(np.float64), int(rec.get("stride", 0)))
            f1_hz, f2_hz = float(sec.f1_hz), float(sec.f2_hz)
            log_tf = np.asarray(sec.log_tf, dtype=np.float32)
            log_prior = np.asarray(sec.log_tf1d, dtype=np.float32)
            if self.return_complex and sec.tf_complex is not None and sec.tf1d_complex is not None:
                tf_c_raw = np.asarray(sec.tf_complex, dtype=np.float32)
                prior_c_raw = np.asarray(sec.tf1d_complex, dtype=np.float32)

        idx_k = np.flatnonzero(keep)
        if self.max_stations > 0 and idx_k.size > self.max_stations:
            # Uniformly subsample dense 5 m stations per step (full 5 m grid covered across epochs!)
            chosen = np.sort(rng.choice(idx_k.size, size=self.max_stations, replace=False))
            idx_k = idx_k[chosen]
        x_local = x_local[idx_k]
        log_tf = log_tf[idx_k]
        log_prior = log_prior[idx_k]

        # Replicate-pad edges by p each side (matches OpenSees repeated-edge half-space).
        if self.pad_jitter_range is not None:
            lo_p, hi_p = int(self.pad_jitter_range[0]), int(self.pad_jitter_range[1])
            p_rng = np.random.default_rng([self.seed, self.epoch, idx // self.batch_group_size, 7919])
            p = int(p_rng.integers(lo_p, max(lo_p, hi_p) + 1))
        else:
            p = self.pad_m
        log_vs = np.log(np.maximum(vs, 1.0) / VS_REF_MPS).astype(np.float32)
        log_ze = np.log(np.maximum(zeta, 1e-6) / ZETA_REF).astype(np.float32)
        log_vs = np.pad(log_vs, ((0, 0), (p, p)), mode="edge")
        log_ze = np.pad(log_ze, ((0, 0), (p, p)), mode="edge")

        item: dict[str, torch.Tensor] = {
            "log_vs": torch.from_numpy(np.ascontiguousarray(log_vs)),
            "log_zeta": torch.from_numpy(np.ascontiguousarray(log_ze)),
            "n_active": torch.tensor(n_active, dtype=torch.int64),
            "log_f1": torch.tensor(float(np.log(max(f1_hz, 1e-6))), dtype=torch.float32),
            "log_f2": torch.tensor(float(np.log(max(f2_hz, 1e-6))), dtype=torch.float32),
            "query": torch.from_numpy((x_local + float(p)).astype(np.float32)),
            "target": torch.from_numpy(np.ascontiguousarray(log_tf)),
            "prior": torch.from_numpy(np.ascontiguousarray(log_prior)),
        }
        if self.return_complex:
            n_f = log_tf.shape[-1]
            k_n = idx_k.size
            if prior_c_raw is not None and tf_c_raw is not None:
                item["prior_c"] = torch.from_numpy(np.ascontiguousarray(prior_c_raw[idx_k]))
                item["target_c"] = torch.from_numpy(np.ascontiguousarray(tf_c_raw[idx_k]))
            else:
                item["prior_c"] = torch.zeros(k_n, n_f, 2, dtype=torch.float32)
                item["target_c"] = torch.zeros(k_n, n_f, 2, dtype=torch.float32)
        return item


def collate_v3(items: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor | None]:
    """Collate variable-(H, W, K) items to the tightest multiple-of-16 batch shape."""
    b = len(items)
    h_raw = max(int(it["log_vs"].shape[0]) for it in items)
    w_raw = max(int(it["log_vs"].shape[1]) for it in items)
    h = ((h_raw + 15) // 16) * 16
    w = ((w_raw + 15) // 16) * 16
    k_max = max(max(int(it["query"].shape[0]) for it in items), 1)
    n_f = int(items[0]["target"].shape[-1])

    log_vs = torch.empty(b, h, w, dtype=torch.float32)
    log_zeta = torch.empty(b, h, w, dtype=torch.float32)
    row_mask = torch.zeros(b, h, w, dtype=torch.float32)
    log_f1 = torch.empty(b, dtype=torch.float32)
    log_f2 = torch.empty(b, dtype=torch.float32)
    query = torch.zeros(b, k_max, dtype=torch.float32)
    target = torch.zeros(b, k_max, n_f, dtype=torch.float32)
    prior = torch.zeros(b, k_max, n_f, dtype=torch.float32)
    valid = torch.zeros(b, k_max, dtype=torch.bool)
    has_c = "prior_c" in items[0]
    prior_c = torch.zeros(b, k_max, n_f, 2, dtype=torch.float32) if has_c else None
    target_c = torch.zeros(b, k_max, n_f, 2, dtype=torch.float32) if has_c else None

    for i, it in enumerate(items):
        hi, wi = int(it["log_vs"].shape[0]), int(it["log_vs"].shape[1])
        na = int(it["n_active"].item())
        # Center-pad width via edge replication; bottom-pad depth via bottom-row replication.
        pl = (w - wi) // 2
        pr = w - wi - pl
        lv = torch.nn.functional.pad(it["log_vs"].unsqueeze(0).unsqueeze(0), (pl, pr, 0, h - hi), mode="replicate")[0, 0]
        lz = torch.nn.functional.pad(it["log_zeta"].unsqueeze(0).unsqueeze(0), (pl, pr, 0, h - hi), mode="replicate")[0, 0]
        log_vs[i] = lv
        log_zeta[i] = lz
        row_mask[i, :na, :] = 1.0
        log_f1[i] = it["log_f1"]
        log_f2[i] = it["log_f2"]
        ki = int(it["query"].shape[0])
        if ki:
            query[i, :ki] = it["query"] + float(pl)
            target[i, :ki] = it["target"]
            prior[i, :ki] = it["prior"]
            valid[i, :ki] = True
            if has_c and prior_c is not None and target_c is not None:
                prior_c[i, :ki] = it["prior_c"]
                target_c[i, :ki] = it["target_c"]

    return {
        "log_vs": log_vs,
        "log_zeta": log_zeta,
        "row_mask": row_mask,
        "log_f1": log_f1,
        "log_f2": log_f2,
        "query": query,
        "target": target,
        "prior": prior,
        "valid": valid,
        "prior_c": prior_c,
        "target_c": target_c,
    }


def _crop_active_width(x: torch.Tensor, query: torch.Tensor, valid: torch.Tensor, margin_m: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    """Trim redundant dead half-space depth rows and far-edge width padding.

    Because SeisCNO2D is strictly translation-equivariant and masks rows with
    ``row_mask == 0``, trimming constant exterior padding preserves outputs while
    substantially reducing VRAM and runtime.
    """
    h, w = x.shape[-2], x.shape[-1]
    # 1. Trim dead half-space rows below the deepest active row in this batch.
    active_rows = (x[:, 2] > 0.5).any(dim=(0, 2))
    if active_rows.any():
        max_row = int(torch.nonzero(active_rows, as_tuple=False)[-1].item()) + 1
        h_crop = min(h, ((max_row + 8 + 15) // 16) * 16)
        if h_crop < h:
            x = x[:, :, :h_crop, :]
    # 2. Trim far-edge constant width padding.
    if not valid.any():
        return x.contiguous(), query
    q_valid = query[valid]
    lo = max(0, int(torch.floor(q_valid.min()).item()) - margin_m)
    hi = min(w, int(torch.ceil(q_valid.max()).item()) + margin_m + 1)
    span = hi - lo
    rem = (16 - span % 16) % 16
    lo = max(0, lo - rem // 2)
    hi = min(w, lo + span + rem)
    if hi - lo >= w:
        return x.contiguous(), query
    return x[..., lo:hi].contiguous(), (query - float(lo))


def _trim_stations(
    query: torch.Tensor,
    target: torch.Tensor,
    prior: torch.Tensor,
    valid: torch.Tensor,
    prior_c: torch.Tensor | None = None,
    target_c: torch.Tensor | None = None,
):
    """Slice away unused K_MAX=512 tail padding slots so decoder only runs on real stations."""
    if not valid.any():
        return query[:, :1], target[:, :1], prior[:, :1], valid[:, :1], (None if prior_c is None else prior_c[:, :1]), (None if target_c is None else target_c[:, :1])
    k_max = int(torch.nonzero(valid.any(dim=0), as_tuple=False)[-1].item()) + 1
    return (
        query[:, :k_max],
        target[:, :k_max],
        prior[:, :k_max],
        valid[:, :k_max],
        None if prior_c is None else prior_c[:, :k_max],
        None if target_c is None else target_c[:, :k_max],
    )


@torch.no_grad()
def evaluate_split(
    model: SeisOperatorV3,
    loader: DataLoader,
    freq_hz: torch.Tensor,
    device: torch.device,
    *,
    ppw_min: float = 10.0,
) -> dict[str, float]:
    """Compute masked uniform-in-log-f log-L1 per band and overall."""
    model.eval()
    bands = {
        "low": (freq_hz >= 0.1) & (freq_hz < 0.4),
        "mid": (freq_hz >= 0.4) & (freq_hz < 2.5),
        "high": (freq_hz >= 2.5) & (freq_hz <= 10.0),
        "overall": (freq_hz >= 0.1) & (freq_hz <= 10.0),
    }
    err_sum = {k: 0.0 for k in bands}
    prior_sum = {k: 0.0 for k in bands}
    cnt_sum = {k: 0.0 for k in bands}
    harmed = 0
    total_rec = 0

    for batch in loader:
        if isinstance(batch, dict):
            lv = batch["log_vs"].to(device, non_blocking=True)
            lz = batch["log_zeta"].to(device, non_blocking=True)
            rm = batch["row_mask"].to(device, non_blocking=True)
            lf1 = batch["log_f1"].to(device, non_blocking=True)
            lf2 = batch["log_f2"].to(device, non_blocking=True)
            query = batch["query"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            prior = batch["prior"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            prior_complex = batch["prior_c"].to(device, non_blocking=True) if batch["prior_c"] is not None else None
            out = model.forward_fields(lv, lz, rm, lf1, lf2, query, prior, freq_hz, prior_complex=prior_complex)
        else:
            x, query, target, prior, valid = batch[0], batch[1], batch[2], batch[3], batch[4]
            prior_complex = batch[7] if len(batch) > 7 and batch[7] is not None else None
            query, target, prior, valid, prior_complex, _ = _trim_stations(query, target, prior, valid, prior_complex, None)
            x, query = _crop_active_width(x, query, valid)
            x = x.to(device, non_blocking=True)
            query = query.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            prior = prior.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)
            if prior_complex is not None:
                prior_complex = prior_complex.to(device, non_blocking=True)
            out = model(x, query, prior, freq_hz, prior_complex=prior_complex)
        pred_log = out["log_tf_pred"].float()
        f_res_mask = resolved_frequency_mask(out["f_res_hz"] * (10.0 / float(ppw_min)), freq_hz)
        base_mask = valid.unsqueeze(-1) & f_res_mask

        abs_err = (pred_log - target.float()).abs()
        abs_prior = (prior.float() - target.float()).abs()

        for name, bmask in bands.items():
            m = (base_mask & bmask.view(1, 1, -1)).float()
            err_sum[name] += float((abs_err * m).sum().item())
            prior_sum[name] += float((abs_prior * m).sum().item())
            cnt_sum[name] += float(m.sum().item())

        # Per-record overall harm check
        ov = (base_mask & bands["overall"].view(1, 1, -1)).float()
        rec_cnt = ov.sum(dim=(1, 2))
        rec_err = (abs_err * ov).sum(dim=(1, 2)) / rec_cnt.clamp_min(1.0)
        rec_pri = (abs_prior * ov).sum(dim=(1, 2)) / rec_cnt.clamp_min(1.0)
        good = rec_cnt > 0
        harmed += int(((rec_err > rec_pri) & good).sum().item())
        total_rec += int(good.sum().item())

    metrics: dict[str, float] = {}
    for name in bands:
        m_err = err_sum[name] / max(cnt_sum[name], 1.0)
        m_pri = prior_sum[name] / max(cnt_sum[name], 1.0)
        metrics[f"log_l1_{name}"] = m_err
        metrics[f"prior_l1_{name}"] = m_pri
        metrics[f"skill_{name}"] = 1.0 - m_err / max(m_pri, 1e-8)
    metrics["harm_rate"] = harmed / max(total_rec, 1)
    return metrics


@torch.no_grad()
def run_consistency_probes(model: SeisOperatorV3, freq_hz: torch.Tensor, device: torch.device) -> dict[str, float]:
    """Live consistency probes: homogeneous column, layered 1D cov0, and asymmetric mirror."""
    model.eval()
    h, w = 160, 512
    query = torch.linspace(64.0, w - 65.0, 21, device=device).unsqueeze(0)
    prior = torch.zeros(1, 21, freq_hz.shape[0], device=device)
    prior_c = torch.stack([torch.ones_like(prior), torch.zeros_like(prior)], dim=-1) if model.readout_kind == "complex" else None

    # 1. Homogeneous rock half-space
    x_hom = torch.zeros(1, 11, h, w, device=device)
    x_hom[:, 0] = float(np.log(1000.0 / 400.0))
    x_hom[:, 2, :120] = 1.0
    out_hom = model(x_hom, query, prior, freq_hz, prior_complex=prior_c)
    hom_max = float(out_hom["g_pred"].abs().max().item())

    # 2. Layered 1D column repeated across x (cov0)
    x_1d = torch.zeros(1, 11, h, w, device=device)
    x_1d[:, 0, :50, :] = float(np.log(180.0 / 400.0))
    x_1d[:, 0, 50:, :] = float(np.log(1000.0 / 400.0))
    x_1d[:, 2, :120] = 1.0
    out_1d = model(x_1d, query, prior, freq_hz, prior_complex=prior_c)
    cov0_max = float(out_1d["g_pred"].abs().max().item())

    # 3. Asymmetric dipping basin mirror probe
    x_dip = x_1d.clone()
    z_idx = torch.arange(h, device=device).view(h, 1)
    x_idx = torch.arange(w, device=device).view(1, w)
    depth = 20.0 + 60.0 * (x_idx / float(w - 1))
    soil = z_idx < depth
    x_dip[0, 0] = torch.where(soil, float(np.log(180.0 / 400.0)), float(np.log(1000.0 / 400.0)))
    out_pos = model(x_dip, query, prior, freq_hz, prior_complex=prior_c)["g_pred"]
    x_flip = torch.flip(x_dip, dims=(-1,))
    q_flip = (w - 1) - query
    out_neg = model(x_flip, q_flip, prior, freq_hz, prior_complex=prior_c)["g_pred"]
    mirror_max = float((out_pos - out_neg).abs().max().item())

    return {
        "probe_homogeneous_max": hom_max,
        "probe_cov0_max": cov0_max,
        "probe_mirror_max": mirror_max,
    }


def _parse_floats(spec: str) -> tuple[float, ...]:
    s = str(spec).strip()
    if not s or s.lower() == "none":
        return ()
    return tuple(float(tok.strip()) for tok in s.split(",") if tok.strip())


def _parse_ints(spec: str) -> tuple[int, ...]:
    s = str(spec).strip()
    if not s or s.lower() == "none":
        return ()
    return tuple(int(tok.strip()) for tok in s.split(",") if tok.strip())


def _scheduled_unroll_steps(epoch: int, total_epochs: int, schedule: tuple[int, ...], default: int) -> int:
    if not schedule:
        return int(default)
    n_stages = len(schedule)
    prog = float(max(epoch - 1, 0)) / float(max(total_epochs, 1))
    idx = min(n_stages - 1, int(prog * n_stages))
    return int(schedule[idx])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--readout", choices=("warped", "complex", "simple_dimless"), default="warped")
    ap.add_argument("--arch-version", choices=("v3_0", "v3_1", "v3_2", "v4"), default="v3_2")
    ap.add_argument("--base-channels", type=int, default=32)
    ap.add_argument("--head-hidden", type=int, default=96)
    ap.add_argument("--xf-hidden", type=int, default=64)
    ap.add_argument("--f-coarse", type=int, default=192)
    ap.add_argument("--n-scatter-steps", type=int, default=2)
    ap.add_argument("--unroll-schedule", type=str, default="", help="Comma-separated SC-NO unroll stages e.g. '2,4,6'")
    ap.add_argument("--use-reflect-spectral", action="store_true")
    ap.add_argument("--no-parity", action="store_true")
    ap.add_argument("--no-rayleigh-anchors", action="store_true", help="Zero out CH_RAY_LOG_F1/F2 to prevent anchor shortcuts")
    ap.add_argument(
        "--ablate-groups",
        type=str,
        default="",
        help="Comma-separated physical channel ablation groups for encoder stem (tau,grad,col_stats,minimal)",
    )
    ap.add_argument(
        "--require-f2-10hz",
        action="store_true",
        help="Enforce strict Rayleigh f2 == 10.0 Hz across all training and validation records (excludes manifold/canon f2=3*f1)",
    )
    ap.add_argument(
        "--gate-radii-m",
        type=str,
        default="50,200,600,1200",
        help="Comma-separated LateralHeterogeneityGate radii in meters (e.g. '15,50,125,250' for width-invariant local scattering)",
    )
    ap.add_argument(
        "--coarse-contrast-radius-m",
        type=float,
        default=500.0,
        help="Box-mean radius (m) for coarse Born contrast dm_coarse and f0_eff (e.g. 250.0 for local scattering)",
    )
    ap.add_argument(
        "--alpha-mask-attn",
        action="store_true",
        help="Weight AxialDistanceAttentionX keys by active lateral heterogeneity alpha to prevent flat edge-pad dilution",
    )
    ap.add_argument(
        "--min-decay-per-cell",
        type=float,
        default=0.0,
        help="Minimum spatial distance decay rate per 5m cell in AxialDistanceAttentionX (e.g. 0.025 -> <=200m horizon)",
    )
    ap.add_argument(
        "--pad-jitter-range",
        type=str,
        default="",
        help="Optional 'min_m,max_m' replicate edge-pad jitter range during training (e.g. '96,640')",
    )
    ap.add_argument(
        "--band-split-mode",
        choices=("none", "hard_2p5", "smooth_2p5", "adaptive_f0", "three_band"),
        default="none",
        help="Multi-band A+B decoder split mode in JointXFSurfaceWaveHead",
    )
    ap.add_argument("--pretrained-core", type=Path, default=None, help="Optional pretrain_geom_v4.py checkpoint for model.core")
    ap.add_argument("--init-checkpoint", type=Path, default=None, help="Optional full SeisOperatorV3 checkpoint to warm-start all weights")
    ap.add_argument("--core-lr-mult", type=float, default=1.0, help="LR multiplier for model.core when --pretrained-core is set")
    ap.add_argument("--include-troughs", action="store_true", default=True)
    ap.add_argument("--exclude-troughs", dest="include_troughs", action="store_false")
    ap.add_argument("--near-1d-share", type=float, default=0.05)
    ap.add_argument("--canon-share", type=float, default=0.25, help="Batch share for canon__* basins when present")
    ap.add_argument("--section-stride", type=int, default=5, help="Station stride (m) for training sections (5m = dense)")
    ap.add_argument("--max-train-stations", type=int, default=128, help="Max randomly sampled 5m stations per section/step (0=all)")
    ap.add_argument("--cap-iid-per-group", type=int, default=0, help="Max IID replicates per unique Sobol group (0=no cap)")
    ap.add_argument("--train-families", type=str, default="", help="Optional comma-separated training families (e.g. 'iid')")
    ap.add_argument("--iid-widths", type=str, default="500", help="Comma-separated IID variable-zone widths (e.g. '500,1000,1500')")
    ap.add_argument("--select-families", type=str, default="iid,manifold,canon", help="Validation families used for best-checkpoint selection")
    ap.add_argument("--early-stop-patience", type=int, default=0, help="Stop if val_select_score does not improve for N epochs (0=off)")
    ap.add_argument("--ppw-min", type=float, default=10.0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batches-per-epoch", type=int, default=0, help="Override batches/epoch (0 = auto from sampler)")
    ap.add_argument("--val-iid-limit", type=int, default=0, help="Cap IID val records during per-epoch monitoring (0 = all)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation micro-steps")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup-epochs", type=float, default=2.0, help="Linear LR warmup duration in epochs")
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--lambda-ms", type=float, default=0.15)
    ap.add_argument("--lambda-ot", type=float, default=0.25)
    ap.add_argument("--lambda-wot", type=float, default=0.35)
    ap.add_argument("--lambda-h1", type=float, default=0.20)
    ap.add_argument("--lambda-warp", type=float, default=0.03)
    ap.add_argument("--lambda-complex", type=float, default=0.50)
    ap.add_argument("--focal-beta", type=float, default=1.0)
    ap.add_argument("--lambda-calib", type=float, default=0.20)
    ap.add_argument("--lambda-spatial-std", type=float, default=0.0, help="Across-station spatial log-std matching loss weight")
    ap.add_argument("--per-band-calib", action="store_true", default=True)
    ap.add_argument("--no-per-band-calib", dest="per_band_calib", action="store_false")
    ap.add_argument("--band-weights", type=str, default="0.25,1.0,2.0", help="low,mid,high band weights (or 'none')")
    ap.add_argument("--smooth-sigmas", type=str, default="3.0,10.0", help="Gaussian smooth sigmas in bins")
    ap.add_argument("--freq-curriculum", action="store_true", default=True, help="Ramp high-band weight over first 15% epochs")
    ap.add_argument("--no-freq-curriculum", dest="freq_curriculum", action="store_false")
    ap.add_argument("--ema-decay", type=float, default=0.992, help="EMA weight decay (0 disables EMA)")
    ap.add_argument("--v3-1", action="store_true", default=True, help="Legacy flag (superseded by --arch-version)")
    ap.add_argument("--no-v3-1", dest="v3_1", action="store_false")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--smoke", action="store_true", help="2-epoch, 4-batch smoke run")
    args = ap.parse_args()

    _guard_out(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache = Cache(args.cache, include_troughs=args.include_troughs)
    freq_hz = torch.as_tensor(cache.freq, dtype=torch.float32, device=device)

    train_recs = training_records(
        cache,
        STAGE_UNIFIED,
        cov0=False,  # Exact 1D identity is enforced architecturally by LateralHeterogeneityGate!
        cap_iid_per_group=args.cap_iid_per_group,
        section_stride_m=int(args.section_stride),
    )
    allowed_train_fams = {f.strip() for f in args.train_families.split(",") if f.strip()}
    if allowed_train_fams:
        train_recs = [r for r in train_recs if r.get("family") in allowed_train_fams]
        if not train_recs:
            raise ValueError(f"No training records left after --train-families={args.train_families!r}")
    iid_widths = tuple(_parse_ints(args.iid_widths)) or (500,)
    if args.require_f2_10hz:
        bad_f2 = []
        for r in train_recs:
            if r["kind"] == "run":
                camp_r, jr = cache.campaign(int(r["index"]))
                f2_val = float(camp_r.f2[jr])
            else:
                f2_val = float(cache.sections[int(r["index"])].f2_hz)
            if abs(f2_val - 10.0) > 1e-2:
                bad_f2.append((r.get("family"), f2_val))
        if bad_f2:
            raise ValueError(
                f"--require-f2-10hz rejected {len(bad_f2)} training records with f2 != 10.0 Hz (sample={bad_f2[0]})"
            )
    if args.smoke:
        # Keep both IID and section records in smoke batches
        iid_s = [r for r in train_recs if r["kind"] == "run"][:16]
        sec_s = [r for r in train_recs if r["kind"] == "section"][:16]
        train_recs = iid_s + sec_s
        args.epochs = 2
        args.batch = min(args.batch, 2)

    pad_jitter: tuple[int, int] | None = None
    if args.pad_jitter_range.strip():
        pj = _parse_ints(args.pad_jitter_range)
        if len(pj) != 2:
            raise ValueError(f"--pad-jitter-range expects 'min_m,max_m', got {args.pad_jitter_range!r}")
        pad_jitter = (int(pj[0]), int(pj[1]))

    want_complex = args.readout == "complex"
    train_ds = FastV3Dataset(
        cache, train_recs, args.seed,
        jitter=True, return_complex=want_complex,
        pad_jitter_range=pad_jitter,
        batch_group_size=args.batch,
        max_stations=args.max_train_stations,
        iid_widths=iid_widths,
    )
    n_batches = (
        4
        if args.smoke
        else (int(args.batches_per_epoch) if int(args.batches_per_epoch) > 0 else batches_per_epoch(train_recs, args.batch, STAGE_UNIFIED))
    )
    sampler = QuotaBatchSampler(
        train_recs,
        args.batch,
        STAGE_UNIFIED,
        n_batches,
        args.seed,
        use_pairs=False,
        near_1d_share=args.near_1d_share,
        canon_share=args.canon_share,
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        collate_fn=collate_v3,
        num_workers=0 if args.smoke else args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(not args.smoke and args.workers > 0),
        worker_init_fn=_loader_threads if not args.smoke and args.workers > 0 else None,
    )

    # Validation loaders per family (OOD dipping, three-layer, blind, external stay strictly excluded from selection!).
    val_loaders: dict[str, DataLoader] = {}
    val_fams = ("iid",) if args.require_f2_10hz else ("iid", "manifold", "canon")
    for fam in val_fams:
        if fam == "manifold":
            recs = [
                r for r in eval_records(cache, "val", families=(), positions=1)
                if r["kind"] == "section" and r.get("section_prefix", "manifold") != "canon"
            ]
        elif fam == "canon":
            recs = [
                r for r in eval_records(cache, "val", families=(), positions=1)
                if r["kind"] == "section" and r.get("section_prefix") == "canon"
            ]
        else:
            iid_lim = int(args.val_iid_limit) if (fam == "iid" and int(args.val_iid_limit) > 0) else None
            recs = [r for r in eval_records(cache, "val", iid_limit=iid_lim, families=(fam,), positions=1) if r["kind"] == "run" and r["width"] == 500]
        if not recs:
            continue
        if args.smoke:
            recs = recs[:4]
        ds = FastV3Dataset(cache, recs, args.seed, jitter=False, return_complex=want_complex)
        val_loaders[fam] = DataLoader(ds, batch_size=args.batch, shuffle=False, collate_fn=collate_v3, num_workers=0)

    if args.require_f2_10hz:
        for fam, loader in val_loaders.items():
            for r in loader.dataset.records:
                camp_r, jr = cache.campaign(int(r["index"]))
                f2_v = float(camp_r.f2[jr])
                if abs(f2_v - 10.0) > 1e-2:
                    raise ValueError(f"--require-f2-10hz rejected {fam}:val record with f2={f2_v}")

    gate_radii_m = tuple(_parse_ints(args.gate_radii_m)) or (50, 200, 600, 1200)
    unroll_sched = _parse_ints(args.unroll_schedule)
    init_scatter = unroll_sched[0] if unroll_sched else int(args.n_scatter_steps)
    ablate_channels = resolve_ablation_channels(args.ablate_groups)
    model = SeisOperatorV3(
        readout=args.readout,
        base_channels=args.base_channels,
        n_scatter_steps=init_scatter,
        use_reflect_spectral=args.use_reflect_spectral,
        parity_equivariant=not args.no_parity,
        head_hidden=args.head_hidden,
        gate_radii_m=gate_radii_m,
        v3_1=args.v3_1,
        arch_version=args.arch_version,
        xf_hidden=args.xf_hidden,
        f_coarse=args.f_coarse,
        use_rayleigh_anchors=not args.no_rayleigh_anchors,
        band_split_mode=args.band_split_mode,
        coarse_contrast_radius_m=args.coarse_contrast_radius_m,
        alpha_mask_attn=args.alpha_mask_attn,
        min_decay_per_cell=args.min_decay_per_cell,
        ablate_channels=ablate_channels,
    ).to(device)
    if args.init_checkpoint is not None:
        init_blob = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        init_sd = init_blob.get("state_dict", init_blob)
        missing_i, unexp_i = model.load_state_dict(init_sd, strict=False)
        print(
            f"Initialized full SeisOperatorV3 from {args.init_checkpoint} "
            f"(missing={len(missing_i)}, unexpected={len(unexp_i)})",
            flush=True,
        )
    elif args.pretrained_core is not None:
        pre_blob = torch.load(args.pretrained_core, map_location="cpu", weights_only=False)
        core_sd = pre_blob.get("core_state_dict", pre_blob.get("state_dict"))
        missing, unexpected = model.core.load_state_dict(core_sd, strict=False)
        print(
            f"Loaded pretrained core from {args.pretrained_core} "
            f"(missing={len(missing)}, unexpected={len(unexpected)})",
            flush=True,
        )
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"SeisOperatorV3 (arch={args.arch_version}, readout={args.readout}, stride={args.section_stride}m, "
        f"canon_share={args.canon_share}) params={n_params:,} device={device} batches/epoch={n_batches}",
        flush=True,
    )

    ema_model: SeisOperatorV3 | None = None
    if float(args.ema_decay) > 0.0:
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    bw_parsed = _parse_floats(args.band_weights)
    band_weights = (bw_parsed[0], bw_parsed[1], bw_parsed[2]) if len(bw_parsed) == 3 else None
    smooth_sigmas = _parse_floats(args.smooth_sigmas)
    criterion = ShiftAwareSpectralLoss(
        lambda_ms=args.lambda_ms,
        lambda_ot=args.lambda_ot,
        lambda_wot=args.lambda_wot,
        lambda_h1=args.lambda_h1,
        lambda_warp=args.lambda_warp,
        lambda_complex=args.lambda_complex,
        focal_beta=args.focal_beta,
        lambda_calib=args.lambda_calib,
        lambda_spatial_std=args.lambda_spatial_std,
        per_band_calib=args.per_band_calib,
        band_weights=band_weights,
        smooth_sigmas_bins=smooth_sigmas,
    )
    core_params = list(model.core.parameters())
    core_ids = {id(p) for p in core_params}
    head_params = [p for p in model.parameters() if id(p) not in core_ids]
    core_lr = args.lr * (float(args.core_lr_mult) if args.pretrained_core is not None else 1.0)
    optimizer = torch.optim.AdamW(
        [
            {"params": core_params, "lr": core_lr},
            {"params": head_params, "lr": args.lr},
        ],
        weight_decay=args.weight_decay,
    )
    accum = max(1, int(args.grad_accum))
    opt_steps_per_epoch = max(1, math.ceil(n_batches / float(accum)))
    total_opt_steps = max(1, int(args.epochs) * opt_steps_per_epoch)
    warmup_steps = int(round(max(float(args.warmup_epochs), 0.0) * opt_steps_per_epoch))
    min_lr_ratio = 0.02

    def _lr_lambda(step_idx: int) -> float:
        if warmup_steps > 0 and step_idx < warmup_steps:
            return min_lr_ratio + (1.0 - min_lr_ratio) * (float(step_idx + 1) / float(warmup_steps))
        prog = float(step_idx - warmup_steps) / float(max(total_opt_steps - warmup_steps, 1))
        prog = min(max(prog, 0.0), 1.0)
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    cfg = vars(args).copy()
    cfg["ablate_channels"] = list(ablate_channels)
    cfg["cache"] = str(args.cache)
    cfg["out"] = str(args.out)
    cfg["pretrained_core"] = str(args.pretrained_core) if args.pretrained_core is not None else None
    cfg["init_checkpoint"] = str(args.init_checkpoint) if args.init_checkpoint is not None else None
    cfg["n_params"] = n_params
    cfg["eval_scatter_steps"] = int(unroll_sched[-1] if unroll_sched else init_scatter)
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    history_path = args.out / "history.csv"
    best_val = float("inf")
    no_improve_epochs = 0
    select_fams = {f.strip() for f in args.select_families.split(",") if f.strip()} or {"iid", "manifold", "canon"}
    amp_enabled = args.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16

    with history_path.open("w", newline="") as fh:
        writer: csv.DictWriter | None = None
        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            cur_k = _scheduled_unroll_steps(epoch, args.epochs, unroll_sched, init_scatter)
            model.set_scatter_steps(cur_k)
            if ema_model is not None:
                ema_model.set_scatter_steps(cur_k)
            # Low-to-high frequency curriculum over first 15% of epochs
            if args.freq_curriculum and args.epochs >= 6:
                ramp_ep = max(2.0, 0.15 * float(args.epochs))
                hi_scale = min(1.0, 0.35 + 0.65 * (float(epoch - 1) / ramp_ep))
            else:
                hi_scale = 1.0

            train_ds.set_epoch(epoch)
            sampler.epoch = epoch
            model.train()
            totals = {
                "total": 0.0, "log_l1": 0.0, "calib": 0.0, "h1_f": 0.0,
                "ms_l1": 0.0, "ot_w1": 0.0, "wot_w1": 0.0, "warp_reg": 0.0, "complex_l1": 0.0,
            }
            steps = 0
            accum = max(1, int(args.grad_accum))
            optimizer.zero_grad(set_to_none=True)
            for b_idx, batch in enumerate(train_loader, start=1):
                lv = batch["log_vs"].to(device, non_blocking=True)
                lz = batch["log_zeta"].to(device, non_blocking=True)
                rm = batch["row_mask"].to(device, non_blocking=True)
                lf1 = batch["log_f1"].to(device, non_blocking=True)
                lf2 = batch["log_f2"].to(device, non_blocking=True)
                query = batch["query"].to(device, non_blocking=True)
                target = batch["target"].to(device, non_blocking=True)
                prior = batch["prior"].to(device, non_blocking=True)
                valid = batch["valid"].to(device, non_blocking=True)
                prior_c = batch["prior_c"].to(device, non_blocking=True) if batch["prior_c"] is not None else None
                target_c = batch["target_c"].to(device, non_blocking=True) if batch["target_c"] is not None else None

                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    out = model.forward_fields(lv, lz, rm, lf1, lf2, query, prior, freq_hz, prior_complex=prior_c)
                    f_res_mask = resolved_frequency_mask(out["f_res_hz"] * (10.0 / float(args.ppw_min)), freq_hz)
                    loss, parts = criterion(
                        out, target, valid, f_res_mask,
                        target_complex=target_c, freq_hz=freq_hz, high_weight_scale=hi_scale,
                    )
                (loss / float(accum)).backward()
                if b_idx % accum == 0 or b_idx == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    if ema_model is not None:
                        decay = float(args.ema_decay)
                        with torch.no_grad():
                            for ep, mp in zip(ema_model.parameters(), model.parameters()):
                                ep.lerp_(mp, 1.0 - decay)
                            for eb, mb in zip(ema_model.buffers(), model.buffers()):
                                eb.copy_(mb)
                for k in totals:
                    totals[k] += float(parts[k].item())
                steps += 1

            eval_net = ema_model if ema_model is not None else model
            row: dict[str, float | int] = {
                "epoch": epoch,
                "k_unroll": cur_k,
                "hi_scale": hi_scale,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "sec": time.perf_counter() - t0,
            }
            for k, v in totals.items():
                row[f"train_{k}"] = v / max(steps, 1)

            val_metrics: dict[str, dict[str, float]] = {}
            for fam, loader in val_loaders.items():
                m = evaluate_split(eval_net, loader, freq_hz, device, ppw_min=args.ppw_min)
                val_metrics[fam] = m
                for mk, mv in m.items():
                    row[f"val_{fam}_{mk}"] = mv

            probes = run_consistency_probes(eval_net, freq_hz, device)
            row.update(probes)
            # Strictly in-distribution selection: iid:val (0.35) + manifold:val (0.45) + canon:val (0.20 if present).
            # OOD dipping, three-layer, blind, and external sites are NEVER read for selection.
            sel_weights = {"iid": 0.35, "manifold": 0.45, "canon": 0.20}
            w_sum = 0.0
            s_sum = 0.0
            for fam, w_fam in sel_weights.items():
                if fam in select_fams and fam in val_metrics:
                    # Balance overall + high-band log-L1 for broadband high-frequency selection.
                    s_fam = 0.50 * val_metrics[fam]["log_l1_overall"] + 0.50 * val_metrics[fam]["log_l1_high"]
                    s_sum += w_fam * s_fam
                    w_sum += w_fam
            val_score = (s_sum / w_sum) if w_sum > 0.0 else float(row["train_log_l1"])
            row["val_select_score"] = val_score

            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
                writer.writeheader()
            writer.writerow(row)
            fh.flush()

            iid_hi = val_metrics.get("iid", {}).get("skill_high", 0.0)
            man_hi = val_metrics.get("manifold", {}).get("skill_high", 0.0)
            can_hi = val_metrics.get("canon", {}).get("skill_high", float("nan"))
            can_str = f" can_hi={can_hi:+.3f}" if not math.isnan(can_hi) else ""
            print(
                f"ep {epoch:03d} (K={cur_k}) | tr_l1={row['train_log_l1']:.4f} h1={row['train_h1_f']:.4f} "
                f"wot={row['train_wot_w1']:.4f} | val={val_score:.4f} | iid_hi={iid_hi:+.3f} man_hi={man_hi:+.3f}{can_str} "
                f"| hom={probes['probe_homogeneous_max']:.1e} mir={probes['probe_mirror_max']:.1e} ({row['sec']:.1f}s)",
                flush=True,
            )
            if val_score < best_val:
                best_val = val_score
                no_improve_epochs = 0
                cfg_save = dict(cfg)
                cfg_save["eval_scatter_steps"] = cur_k
                torch.save(
                    {"epoch": epoch, "val_score": best_val, "config": cfg_save, "state_dict": eval_net.state_dict()},
                    args.out / "best_model.pt",
                )
            else:
                no_improve_epochs += 1
                if int(args.early_stop_patience) > 0 and no_improve_epochs >= int(args.early_stop_patience):
                    print(
                        f"Early stopping at epoch {epoch} (no improvement for {no_improve_epochs} epochs; best={best_val:.5f}).",
                        flush=True,
                    )
                    break

    print(f"Done. Best val_select_score={best_val:.5f} saved to {args.out / 'best_model.pt'}", flush=True)


if __name__ == "__main__":
    main()
