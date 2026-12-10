"""Post-hoc per-channel importance for trained SeisOperatorV3 / v4 checkpoints.

Computes three complementary importance metrics for each of the 12
``PHYS_CHANNELS`` entering ``model.encoder`` without retraining:

1. ``zero_delta_mae``: increase in masked log-TF MAE when channel ``c`` is
   zeroed in ``encoder_channel_mask``.
2. ``perm_delta_mae``: increase in masked log-TF MAE when channel ``c`` is
   shuffled across samples (or columns when batch size is 1) before
   ``model.encoder``.
3. ``input_x_grad`` & ``grad_rms``: gradient-based sensitivity of the masked
   log-TF MAE w.r.t. each channel entering ``model.encoder``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
if str(VARDOMAIN_DIR) not in sys.path:
    sys.path.insert(0, str(VARDOMAIN_DIR))

from data import Cache, eval_records  # noqa: E402
from v3.eval_v3 import load_v3_checkpoint  # noqa: E402
from v3.operator_v3 import SeisOperatorV3  # noqa: E402
from v3.physics_invariants import (  # noqa: E402
    PHYS_CHANNELS,
    PHYS_CHANNEL_NAMES,
    resolved_frequency_mask,
)
from v3.train_v3 import FastV3Dataset, collate_v3  # noqa: E402


def _masked_mae(
    model: SeisOperatorV3,
    batch: dict[str, torch.Tensor | None],
    freq_hz: torch.Tensor,
    device: torch.device,
    *,
    mask_fres: bool = True,
) -> tuple[float, float]:
    lv = batch["log_vs"].to(device)
    lz = batch["log_zeta"].to(device)
    rm = batch["row_mask"].to(device)
    lf1 = batch["log_f1"].to(device)
    lf2 = batch["log_f2"].to(device)
    query = batch["query"].to(device)
    target = batch["target"].to(device).float()
    prior = batch["prior"].to(device)
    valid = batch["valid"].to(device)
    prior_c = batch["prior_c"].to(device) if batch["prior_c"] is not None else None

    out = model.forward_fields(lv, lz, rm, lf1, lf2, query, prior, freq_hz, prior_complex=prior_c)
    pred_log = out["log_tf_pred"].float()
    mask = valid.unsqueeze(-1).expand_as(pred_log)
    if mask_fres:
        mask = mask & resolved_frequency_mask(out["f_res_hz"], freq_hz)
    mf = mask.float()
    err_sum = float(((pred_log - target).abs() * mf).sum().item())
    cnt_sum = float(mf.sum().item())
    return err_sum, cnt_sum


def _eval_batches_mae(
    model: SeisOperatorV3,
    batches: Iterable[dict[str, torch.Tensor | None]],
    freq_hz: torch.Tensor,
    device: torch.device,
    *,
    mask_fres: bool = True,
) -> float:
    tot_err = 0.0
    tot_cnt = 0.0
    with torch.no_grad():
        for batch in batches:
            e, c = _masked_mae(model, batch, freq_hz, device, mask_fres=mask_fres)
            tot_err += e
            tot_cnt += c
    return tot_err / max(tot_cnt, 1.0)


def compute_channel_importance(
    model: SeisOperatorV3,
    batches: list[dict[str, torch.Tensor | None]],
    freq_hz: torch.Tensor,
    *,
    perm_seeds: tuple[int, ...] = (0, 1, 2),
    mask_fres: bool = True,
) -> dict:
    """Compute per-channel importance metrics for all 12 ``PHYS_CHANNELS``."""
    if not batches:
        raise ValueError("batches must be non-empty")
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    freq_hz = freq_hz.to(device=device, dtype=torch.float32)

    try:
        baseline_mae = _eval_batches_mae(model, batches, freq_hz, device, mask_fres=mask_fres)

        # 1. Zero-masking importance
        zero_mae = np.zeros(PHYS_CHANNELS, dtype=np.float64)
        orig_mask = model.encoder_channel_mask.clone()
        try:
            for ch in range(PHYS_CHANNELS):
                m = orig_mask.clone()
                m[:, ch] = 0.0
                model.encoder_channel_mask.copy_(m)
                zero_mae[ch] = _eval_batches_mae(model, batches, freq_hz, device, mask_fres=mask_fres)
        finally:
            model.encoder_channel_mask.copy_(orig_mask)

        # 2. Permutation importance
        perm_mae = np.zeros(PHYS_CHANNELS, dtype=np.float64)
        for ch in range(PHYS_CHANNELS):
            seed_maes = []
            for seed in perm_seeds:
                gen = torch.Generator(device="cpu").manual_seed(int(seed) * 1009 + ch)

                def _perm_hook(_mod, args, _ch=ch, _gen=gen):
                    feats, cond = args
                    f_out = feats.clone()
                    b = f_out.shape[0]
                    if b > 1:
                        idx = torch.randperm(b, generator=_gen, device="cpu").to(f_out.device)
                        f_out[:, _ch] = f_out[idx, _ch]
                    else:
                        w = f_out.shape[-1]
                        idx = torch.randperm(w, generator=_gen, device="cpu").to(f_out.device)
                        f_out[:, _ch] = f_out[:, _ch, :, idx]
                    return (f_out, cond)

                handle = model.encoder.register_forward_pre_hook(_perm_hook)
                try:
                    seed_maes.append(_eval_batches_mae(model, batches, freq_hz, device, mask_fres=mask_fres))
                finally:
                    handle.remove()
            perm_mae[ch] = float(np.mean(seed_maes))

        # 3. Gradient attribution (Input x Grad and grad RMS)
        ixg_sum = np.zeros(PHYS_CHANNELS, dtype=np.float64)
        grad_sq_sum = np.zeros(PHYS_CHANNELS, dtype=np.float64)
        elem_sum = np.zeros(PHYS_CHANNELS, dtype=np.float64)
        captured: list[torch.Tensor] = []

        def _grad_hook(_mod, args):
            feats, cond = args
            f_req = feats.detach().requires_grad_(True)
            captured.append(f_req)
            return (f_req, cond)

        handle = model.encoder.register_forward_pre_hook(_grad_hook)
        try:
            for batch in batches:
                captured.clear()
                model.zero_grad(set_to_none=True)
                with torch.enable_grad():
                    lv = batch["log_vs"].to(device)
                    lz = batch["log_zeta"].to(device)
                    rm = batch["row_mask"].to(device)
                    lf1 = batch["log_f1"].to(device)
                    lf2 = batch["log_f2"].to(device)
                    query = batch["query"].to(device)
                    target = batch["target"].to(device).float()
                    prior = batch["prior"].to(device)
                    valid = batch["valid"].to(device)
                    prior_c = batch["prior_c"].to(device) if batch["prior_c"] is not None else None

                    out = model.forward_fields(lv, lz, rm, lf1, lf2, query, prior, freq_hz, prior_complex=prior_c)
                    pred_log = out["log_tf_pred"].float()
                    mask = valid.unsqueeze(-1).expand_as(pred_log)
                    if mask_fres:
                        mask = mask & resolved_frequency_mask(out["f_res_hz"], freq_hz)
                    mf = mask.float()
                    loss = ((pred_log - target).abs() * mf).sum() / mf.sum().clamp_min(1.0)
                    loss.backward()

                if captured and captured[0].grad is not None:
                    f_val = captured[0].detach().float()
                    g_val = captured[0].grad.detach().float()
                    n_el = float(f_val.shape[0] * f_val.shape[2] * f_val.shape[3])
                    ixg_sum += (f_val * g_val).abs().sum(dim=(0, 2, 3)).cpu().numpy()
                    grad_sq_sum += (g_val * g_val).sum(dim=(0, 2, 3)).cpu().numpy()
                    elem_sum += n_el
        finally:
            handle.remove()
            model.zero_grad(set_to_none=True)

        rows = []
        for ch in range(PHYS_CHANNELS):
            denom = max(float(elem_sum[ch]), 1.0)
            rows.append(
                {
                    "channel": ch,
                    "name": PHYS_CHANNEL_NAMES[ch],
                    "active_in_ckpt": bool(float(orig_mask[0, ch, 0, 0].item()) > 0.5),
                    "baseline_mae": float(baseline_mae),
                    "zero_mae": float(zero_mae[ch]),
                    "zero_delta_mae": float(zero_mae[ch] - baseline_mae),
                    "perm_mae": float(perm_mae[ch]),
                    "perm_delta_mae": float(perm_mae[ch] - baseline_mae),
                    "input_x_grad": float(ixg_sum[ch] / denom),
                    "grad_rms": float(np.sqrt(grad_sq_sum[ch] / denom)),
                }
            )
        rows_sorted = sorted(rows, key=lambda r: r["perm_delta_mae"], reverse=True)
        return {
            "baseline_mae": float(baseline_mae),
            "channels": rows_sorted,
        }
    finally:
        model.train(was_training)


def _select_family_records(cache: Cache, split: str, family: str, max_runs: int) -> list[dict]:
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
        recs = [
            r for r in eval_records(cache, split, families=(family,), positions=1)
            if r["kind"] == "run" and r["width"] == 500
        ]
    if max_runs > 0:
        recs = recs[:max_runs]
    return recs


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute per-channel importance for a trained v3/v4 checkpoint.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--split", default="val", choices=("val", "test"))
    ap.add_argument("--families", default="iid,manifold,canon")
    ap.add_argument("--max-runs", type=int, default=64, help="Max runs per family (0 = all)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--perm-seeds", type=str, default="0,1,2")
    ap.add_argument("--no-fres-mask", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path (also writes .csv alongside)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_v3_checkpoint(args.checkpoint, device)
    cache = Cache(args.cache)
    freq_hz = torch.as_tensor(cache.freq, dtype=torch.float32, device=device)
    perm_seeds = tuple(int(s.strip()) for s in args.perm_seeds.split(",") if s.strip()) or (0, 1, 2)
    want_complex = model.readout_kind == "complex"

    all_results: dict[str, dict] = {}
    for fam in [f.strip() for f in args.families.split(",") if f.strip()]:
        recs = _select_family_records(cache, args.split, fam, int(args.max_runs))
        if not recs:
            continue
        ds = FastV3Dataset(cache, recs, 0, jitter=False, return_complex=want_complex)
        loader = DataLoader(ds, batch_size=args.batch, shuffle=False, collate_fn=collate_v3, num_workers=0)
        batches = list(loader)
        res = compute_channel_importance(
            model,
            batches,
            freq_hz,
            perm_seeds=perm_seeds,
            mask_fres=not args.no_fres_mask,
        )
        all_results[fam] = res
        print(f"\n=== {fam} ({args.split}, n={len(recs)}, baseline_mae={res['baseline_mae']:.5f}) ===")
        print(f"{'ch':>2} {'name':<12} {'active':<6} {'zero_dMAE':>10} {'perm_dMAE':>10} {'in_x_grad':>10} {'grad_rms':>10}")
        for r in res["channels"]:
            print(
                f"{r['channel']:>2} {r['name']:<12} {str(r['active_in_ckpt']):<6} "
                f"{r['zero_delta_mae']:>+10.5f} {r['perm_delta_mae']:>+10.5f} "
                f"{r['input_x_grad']:>10.3e} {r['grad_rms']:>10.3e}"
            )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(all_results, indent=2))
        csv_path = args.out.with_suffix(".csv")
        with csv_path.open("w", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "family",
                    "channel",
                    "name",
                    "active_in_ckpt",
                    "baseline_mae",
                    "zero_mae",
                    "zero_delta_mae",
                    "perm_mae",
                    "perm_delta_mae",
                    "input_x_grad",
                    "grad_rms",
                ],
            )
            writer.writeheader()
            for fam, res in all_results.items():
                for r in res["channels"]:
                    writer.writerow({"family": fam, **r})
        print(f"\nSaved JSON to {args.out} and CSV to {csv_path}")


if __name__ == "__main__":
    main()
