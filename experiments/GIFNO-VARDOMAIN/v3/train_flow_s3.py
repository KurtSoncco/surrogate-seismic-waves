#!/usr/bin/env python3
"""Train Stage S3 (v4-FM) Conditional 2D (x, f) Residual Flow Matching Refiner.

Freezes a pretrained deterministic base operator (Stage S1 v3.2 or Stage S2 v4)
and trains ``ResidualFlowRefiner2D`` to generate the missing high-frequency
interference residual ``r(x, f) = g_true(x, f) - g_base(x, f)`` on physical 5 m
surface-by-frequency sheets.

Usage:
    .venv/bin/python experiments/GIFNO-VARDOMAIN/v3/train_flow_s3.py \
        --base-ckpt checkpoints/vardomain/v3_operator/s2_v4_t2/best_model.pt \
        --cache data/vardomain/cache_t2 \
        --out checkpoints/vardomain/v3_operator/s3_v4_fm_t2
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
import torch.nn.functional as F
from torch.utils.data import DataLoader

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
CASE7A_DIR = VARDOMAIN_DIR.parents[1] / "experiments" / "case7a"
for _p in (str(VARDOMAIN_DIR), str(CASE7A_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data import Cache, STAGE_UNIFIED, _loader_threads, eval_records, training_records  # noqa: E402
from sampling import QuotaBatchSampler  # noqa: E402
from v3.eval_v3 import _hifreq_diagnostics, load_v3_checkpoint  # noqa: E402
from v3.flow_refiner import (  # noqa: E402
    ResidualFlowRefiner2D,
    _scatter_interp_1d_to_grid,
    evaluate_base_on_5m_grid,
    sample_refiner_at_queries,
)
from v3.ot_spectral_loss import _band_weight_curve  # noqa: E402
from v3.physics_invariants import resolved_frequency_mask  # noqa: E402
from v3.train_v3 import FastV3Dataset, _guard_out, collate_v3  # noqa: E402


def _build_station_5m_mask(query: torch.Tensor, valid: torch.Tensor, scale_x: float, w5: int) -> torch.Tensor:
    """Boolean mask ``(B, 1, W_5, 1)`` covering the active interior span of valid stations."""
    b = query.shape[0]
    m = torch.zeros((b, 1, w5, 1), device=query.device, dtype=torch.float32)
    for i in range(b):
        v = valid[i]
        if not v.any():
            continue
        q = (query[i, v].float() * float(scale_x)).clamp(0.0, float(w5 - 1))
        lo = int(torch.floor(q.min()).item())
        hi = int(torch.ceil(q.max()).item()) + 1
        m[i, 0, lo:hi, 0] = 1.0
    return m


def _flow_matching_loss(
    refiner: ResidualFlowRefiner2D,
    base_out: dict[str, torch.Tensor],
    g_base_5m: torch.Tensor,
    scale_x: float,
    query: torch.Tensor,
    target: torch.Tensor,
    prior: torch.Tensor,
    valid: torch.Tensor,
    freq_hz: torch.Tensor,
    *,
    band_weights: tuple[float, float, float] = (0.20, 1.0, 2.5),
    lambda_energy: float = 0.20,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute band-weighted Rectified Flow velocity MSE + high-band energy matching."""
    b, _, w5, f_fm = g_base_5m.shape
    freq_fm = refiner.resample_freq(freq_hz)
    with torch.no_grad():
        g_true_st = (target.float() - prior.float())
        g_base_st = base_out["g_pred"].float()
        r_true_st = (g_true_st - g_base_st).clamp(-refiner.residual_clamp, refiner.residual_clamp)
        q_5 = (query.float() * float(scale_x)).clamp(0.0, float(w5 - 1))
        r1_full = _scatter_interp_1d_to_grid(r_true_st, q_5, w5)  # (B, W_5, F)
        r1 = F.interpolate(r1_full.unsqueeze(1), size=(w5, f_fm), mode="bilinear", align_corners=True)  # (B, 1, W_5, F_fm)

        # Mask to resolved frequencies and active station interior
        f_res_st = base_out["f_res_hz"].float()  # (B, K)
        f_res_5 = _scatter_interp_1d_to_grid(f_res_st.unsqueeze(-1), q_5, w5).squeeze(-1)  # (B, W_5)
        fres_m = (freq_fm.view(1, 1, -1) <= f_res_5.unsqueeze(-1)).unsqueeze(1).float()
        span_m = _build_station_5m_mask(query, valid, scale_x, w5)
        mask = fres_m * span_m

    cond, phys_gate = refiner.build_cond_sheet(
        base_out["latent_grid"].detach(),
        base_out["alpha_grid"].detach(),
        base_out["f0_grid"].detach(),
        base_out["f0_eff_grid"].detach(),
        g_base_5m.detach(),
        freq_fm,
    )

    # Logit-normal flow time sampling (emphasizes mid/high-frequency refinement region t in [0.15, 0.85]).
    t = torch.sigmoid(torch.randn((b,), device=r1.device, dtype=torch.float32))
    r0 = torch.randn_like(r1) * refiner.sigma_0 * phys_gate
    r1_gated = r1 * (phys_gate > 0.0).float()
    t_4d = t.view(b, 1, 1, 1)
    r_t = (1.0 - t_4d) * r0 + t_4d * r1_gated
    v_target = r1_gated - r0

    v_pred = refiner.predict_velocity(r_t, t, cond, phys_gate)

    bw = _band_weight_curve(freq_fm, band_weights).view(1, 1, 1, f_fm)
    # Emphasize stations with real 2D signal (alpha > 0)
    w = mask * bw * (0.1 + phys_gate.detach())
    vel_mse = (((v_pred - v_target) ** 2) * w).sum() / w.sum().clamp_min(1.0)

    # High-frequency energy matching on implied endpoint r1_hat = r_t + (1 - t) * v_pred (for t > 0.35)
    if lambda_energy > 0.0:
        r1_hat = r_t + (1.0 - t_4d) * v_pred
        hi_m = mask * (freq_fm.view(1, 1, 1, -1) >= 2.5).float() * (t_4d > 0.35).float()
        cnt = hi_m.sum(dim=(2, 3)).clamp_min(1.0)
        p_rms = torch.sqrt(((r1_hat ** 2) * hi_m).sum(dim=(2, 3)) / cnt + 1e-6)
        t_rms = torch.sqrt(((r1_gated ** 2) * hi_m).sum(dim=(2, 3)) / cnt + 1e-6)
        active = (hi_m.sum(dim=(2, 3)) > 16.0).float()
        e_loss = ((p_rms - t_rms).abs() * active).sum() / active.sum().clamp_min(1.0)
    else:
        e_loss = vel_mse.new_zeros(())

    total = vel_mse + float(lambda_energy) * e_loss
    return total, {"total": float(total.item()), "vel_mse": float(vel_mse.item()), "e_loss": float(e_loss.item())}


@torch.no_grad()
def measure_base_residual_std(
    base_model,
    loader: DataLoader,
    freq_hz: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    """Measure empirical residual std of frozen base model r = g_true - g_base per band (sigma_0 check)."""
    base_model.eval()
    bands = {
        "low": (freq_hz >= 0.1) & (freq_hz < 0.4),
        "mid": (freq_hz >= 0.4) & (freq_hz < 2.5),
        "high": (freq_hz >= 2.5) & (freq_hz <= 10.0),
        "overall": (freq_hz >= 0.1) & (freq_hz <= 10.0),
    }
    sq_sum = {k: 0.0 for k in bands}
    cnt_sum = {k: 0.0 for k in bands}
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
        out = base_model.forward_fields(lv, lz, rm, lf1, lf2, query, prior, freq_hz)
        r = (target.float() - prior.float()) - out["g_pred"].float()
        f_res_m = resolved_frequency_mask(out["f_res_hz"], freq_hz)
        base_m = valid.unsqueeze(-1) & f_res_m
        for k, bm in bands.items():
            m = (base_m & bm.view(1, 1, -1)).float()
            sq_sum[k] += float(((r ** 2) * m).sum().item())
            cnt_sum[k] += float(m.sum().item())
    return {k: float(math.sqrt(sq_sum[k] / max(cnt_sum[k], 1.0))) for k in bands}


@torch.no_grad()
def evaluate_flow_split(
    base_model,
    refiner: ResidualFlowRefiner2D,
    loader: DataLoader,
    freq_hz: torch.Tensor,
    device: torch.device,
    *,
    n_samples: int = 8,
    n_steps: int = 8,
) -> dict[str, float]:
    """Evaluate Stage S3 ensemble-mean L1, single-sample fine energy ratio, and spatial log-std ratio."""
    refiner.eval()
    base_model.eval()
    hi_mask_f = (freq_hz >= 2.5) & (freq_hz <= 10.0)
    err_base_hi = 0.0
    err_mean_hi = 0.0
    pri_hi = 0.0
    cnt_hi = 0.0
    e_ratios = []
    fine_ratios = []
    sp_std_ratios = []
    freq_np = freq_hz.cpu().numpy()
    hi_np = (freq_np >= 2.5) & (freq_np <= 10.0)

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

        base_out, g_base_5m, scale_x = evaluate_base_on_5m_grid(
            base_model, lv, lz, rm, lf1, lf2, query, prior, freq_hz,
            stride_x_m=refiner.stride_x_m, f_fm=refiner.f_fm,
        )
        samp = sample_refiner_at_queries(
            refiner, base_out, g_base_5m, float(scale_x.item()), query, freq_hz,
            n_samples=n_samples, n_steps=n_steps, seed=0,
        )
        g_true = (target.float() - prior.float())
        g_base = base_out["g_pred"].float()
        g_mean = samp["g_mean"].float()
        g_one = samp["g_samples"][0].float()

        f_res_m = resolved_frequency_mask(base_out["f_res_hz"], freq_hz)
        m_hi = (valid.unsqueeze(-1) & f_res_m & hi_mask_f.view(1, 1, -1)).float()
        err_base_hi += float(((g_base - g_true).abs() * m_hi).sum().item())
        err_mean_hi += float(((g_mean - g_true).abs() * m_hi).sum().item())
        pri_hi += float((g_true.abs() * m_hi).sum().item())
        cnt_hi += float(m_hi.sum().item())

        for i in range(lv.shape[0]):
            vi = valid[i]
            if not vi.any():
                continue
            gt_np = g_true[i, vi].cpu().numpy()
            go_np = g_one[i, vi].cpu().numpy()
            diag = _hifreq_diagnostics(go_np, gt_np, freq_np)
            if diag:
                e_ratios.append(diag["rms_ratio_high"])
                fine_ratios.append(diag["fine_E_ratio_high"])
            if int(vi.sum().item()) >= 4:
                pr_np = prior[i, vi].float().cpu().numpy()
                lt_hi = (pr_np + gt_np)[:, hi_np]
                lp_hi = (pr_np + go_np)[:, hi_np]
                t_sp = float(np.mean(np.std(lt_hi, axis=0, ddof=1)))
                p_sp = float(np.mean(np.std(lp_hi, axis=0, ddof=1)))
                if t_sp > 1e-4:
                    sp_std_ratios.append(p_sp / t_sp)

    b_l1 = err_base_hi / max(cnt_hi, 1.0)
    m_l1 = err_mean_hi / max(cnt_hi, 1.0)
    p_l1 = pri_hi / max(cnt_hi, 1.0)
    return {
        "base_hi_l1": b_l1,
        "mean_hi_l1": m_l1,
        "mean_hi_skill": 1.0 - m_l1 / max(p_l1, 1e-8),
        "sample_rms_ratio_hi": float(np.mean(e_ratios)) if e_ratios else 0.0,
        "sample_fine_E_ratio_hi": float(np.mean(fine_ratios)) if fine_ratios else 0.0,
        "sample_spatial_std_ratio_hi": float(np.mean(sp_std_ratios)) if sp_std_ratios else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-ch", type=int, default=48)
    ap.add_argument("--f-fm", type=int, default=256)
    ap.add_argument("--sigma-0", type=float, default=0.35)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batches-per-epoch", type=int, default=250)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--lambda-energy", type=float, default=0.20)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--canon-share", type=float, default=0.30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    _guard_out(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_model, base_cfg = load_v3_checkpoint(args.base_ckpt, device)
    for p in base_model.parameters():
        p.requires_grad_(False)
    base_model.eval()

    cache = Cache(args.cache, include_troughs=True)
    freq_hz = torch.as_tensor(cache.freq, dtype=torch.float32, device=device)

    # Train primarily on dense 5 m sections (manifold + canonical basins) + IID runs
    train_recs = training_records(
        cache, STAGE_UNIFIED, cov0=False, section_stride_m=5,
    )
    if args.smoke:
        sec_s = [r for r in train_recs if r["kind"] == "section"][:12]
        iid_s = [r for r in train_recs if r["kind"] == "run"][:4]
        train_recs = sec_s + iid_s
        args.epochs = 2
        args.batches_per_epoch = 4
        args.batch = min(args.batch, 2)

    train_ds = FastV3Dataset(cache, train_recs, args.seed, jitter=False, return_complex=False)
    sampler = QuotaBatchSampler(
        train_recs,
        args.batch,
        STAGE_UNIFIED,
        int(args.batches_per_epoch),
        args.seed,
        use_pairs=False,
        near_1d_share=0.02,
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

    val_recs = [
        r for r in eval_records(cache, "val", families=(), positions=1)
        if r["kind"] == "section"
    ]
    if args.smoke:
        val_recs = val_recs[:4]
    val_ds = FastV3Dataset(cache, val_recs, args.seed, jitter=False, return_complex=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, collate_fn=collate_v3, num_workers=0)

    # Empirical sigma_0 calibration check on non-OOD val splits (sections + IID val subset)
    emp_res_std = measure_base_residual_std(base_model, val_loader, freq_hz, device)
    sigma_0_used = float(args.sigma_0)
    if sigma_0_used <= 0.0:
        sigma_0_used = float(np.clip(1.15 * emp_res_std["high"], 0.12, 0.45))
    print(
        f"[sigma_0 check] base val residual RMS: low={emp_res_std['low']:.4f} mid={emp_res_std['mid']:.4f} "
        f"high={emp_res_std['high']:.4f} overall={emp_res_std['overall']:.4f} -> using sigma_0={sigma_0_used:.4f}",
        flush=True,
    )

    latent_dim = base_model.core.out_dim
    refiner = ResidualFlowRefiner2D(
        latent_dim,
        base_ch=args.base_ch,
        f_fm=args.f_fm,
        sigma_0=sigma_0_used,
        parity_equivariant=base_model.parity_equivariant,
    ).to(device)
    n_params = sum(p.numel() for p in refiner.parameters())
    print(f"ResidualFlowRefiner2D params={n_params:,} base={args.base_ckpt.name} device={device}", flush=True)

    ema_refiner = copy.deepcopy(refiner).eval()
    for p in ema_refiner.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(refiner.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    accum = max(1, int(args.grad_accum))
    steps_per_ep = max(1, math.ceil(len(train_loader) / float(accum)))
    total_steps = max(1, int(args.epochs) * steps_per_ep)
    warmup = max(1, int(0.05 * total_steps))

    def _lr_fn(s: int) -> float:
        if s < warmup:
            return 0.05 + 0.95 * (float(s + 1) / float(warmup))
        prog = min(max((s - warmup) / float(max(total_steps - warmup, 1)), 0.0), 1.0)
        return 0.02 + 0.49 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_fn)
    cfg = vars(args).copy()
    cfg["base_ckpt"] = str(args.base_ckpt)
    cfg["cache"] = str(args.cache)
    cfg["out"] = str(args.out)
    cfg["sigma_0"] = sigma_0_used
    cfg["base_val_residual_rms"] = emp_res_std
    cfg["latent_dim"] = latent_dim
    cfg["base_arch_version"] = base_cfg.get("arch_version", "v4")
    cfg["n_params"] = n_params
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    amp_enabled = args.amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    best_score = float("inf")

    with (args.out / "history.csv").open("w", newline="") as fh:
        writer: csv.DictWriter | None = None
        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            train_ds.set_epoch(epoch)
            sampler.epoch = epoch
            refiner.train()
            totals = {"total": 0.0, "vel_mse": 0.0, "e_loss": 0.0}
            steps = 0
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

                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    base_out, g_base_5m, scale_x = evaluate_base_on_5m_grid(
                        base_model, lv, lz, rm, lf1, lf2, query, prior, freq_hz,
                        stride_x_m=refiner.stride_x_m, f_fm=refiner.f_fm,
                    )
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    loss, parts = _flow_matching_loss(
                        refiner, base_out, g_base_5m, float(scale_x.item()),
                        query, target, prior, valid, freq_hz,
                        lambda_energy=args.lambda_energy,
                    )
                (loss / float(accum)).backward()
                if b_idx % accum == 0 or b_idx == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    decay = float(args.ema_decay)
                    with torch.no_grad():
                        for ep, mp in zip(ema_refiner.parameters(), refiner.parameters()):
                            ep.lerp_(mp, 1.0 - decay)
                for k in totals:
                    totals[k] += parts[k]
                steps += 1

            do_eval = (epoch == 1) or (epoch % 5 == 0) or (epoch == args.epochs) or args.smoke
            row: dict[str, float | int] = {
                "epoch": epoch,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "sec": time.perf_counter() - t0,
                "train_total": totals["total"] / max(steps, 1),
                "train_vel_mse": totals["vel_mse"] / max(steps, 1),
                "train_e_loss": totals["e_loss"] / max(steps, 1),
            }
            if do_eval:
                ev = evaluate_flow_split(
                    base_model, ema_refiner, val_loader, freq_hz, device,
                    n_samples=4 if args.smoke else 8, n_steps=4 if args.smoke else 8,
                )
                row.update(ev)
                # Score rewards ensemble-mean accuracy, fine oscillatory energy, and spatial log-std fidelity
                sel = (
                    ev["mean_hi_l1"]
                    + 0.025 * abs(ev["sample_fine_E_ratio_hi"] - 1.0)
                    + 0.025 * abs(ev["sample_spatial_std_ratio_hi"] - 1.0)
                )
                row["val_sel"] = sel
                print(
                    f"ep {epoch:03d} | vel={row['train_vel_mse']:.4f} e={row['train_e_loss']:.4f} "
                    f"| val_hi_l1={ev['mean_hi_l1']:.4f} (base={ev['base_hi_l1']:.4f}) "
                    f"fine_E={ev['sample_fine_E_ratio_hi']:.2f} sp_std={ev['sample_spatial_std_ratio_hi']:.2f} ({row['sec']:.1f}s)",
                    flush=True,
                )
                if sel < best_score:
                    best_score = sel
                    torch.save(
                        {"epoch": epoch, "val_sel": best_score, "config": cfg, "state_dict": ema_refiner.state_dict()},
                        args.out / "best_refiner.pt",
                    )
            else:
                print(
                    f"ep {epoch:03d} | vel={row['train_vel_mse']:.4f} e={row['train_e_loss']:.4f} ({row['sec']:.1f}s)",
                    flush=True,
                )

            if writer is None:
                fields = [
                    "epoch", "lr", "sec", "train_total", "train_vel_mse", "train_e_loss",
                    "base_hi_l1", "mean_hi_l1", "mean_hi_skill", "sample_rms_ratio_hi",
                    "sample_fine_E_ratio_hi", "sample_spatial_std_ratio_hi", "val_sel",
                ]
                writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
            writer.writerow(row)
            fh.flush()

    print(f"Done. Best val_sel={best_score:.5f} saved to {args.out / 'best_refiner.pt'}", flush=True)


if __name__ == "__main__":
    main()
