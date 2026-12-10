#!/usr/bin/env python3
"""Stage S0: Self-Supervised AREALS (arXiv:2611.02066) + GeoPT Geometry Pretraining.

Pretrains ``SeisCNO2Dv4`` (wrapped with ``ParityEquivariantWrapper`` and
``use_rayleigh_anchors=False``) on 10,000+ zero-cost procedural 2D subsurface
geometries (single/double/triple bowls, dipping wedges, 3-layer valleys, fault
steps) with:
  1. AREALS masked subsurface autoencoding: reconstruct masked ``log Vs``,
     soil-rock interface distance ``d_rock``, and surface normal ``(n_x, n_z)``.
  2. GeoPT lifted-dynamics target: predict 2D upward Eikonal travel-time field
     ``tau_2d(z, x)`` and surface column fundamental frequency ``log f0(x)``.

Saves ``core_state_dict`` ready for ``train_v3.py --pretrained-core ...``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
if str(VARDOMAIN_DIR) not in sys.path:
    sys.path.insert(0, str(VARDOMAIN_DIR))

from v3.cno_operator_v4 import SeisCNO2Dv4  # noqa: E402
from v3.geom_pretrain_data import ProceduralGeomDataset  # noqa: E402
from v3.physics_invariants import (  # noqa: E402
    CH_LOG_VS,
    CH_LOG_ZETA,
    LocalContextStats,
    ODD_PARITY_CHANNELS,
    PHYS_CHANNELS,
    ParityEquivariantWrapper,
    TravelTimeCoords,
)


class GeomPretrainHead(nn.Module):
    """Lightweight 2D(x, z) + 1D(x) pretraining decoder over SeisCNO2Dv4 surface latents."""

    def __init__(self, latent_dim: int, nz: int = 128):
        super().__init__()
        self.nz = int(nz)
        # Predict columnwise depth profile from surface latent + z_norm
        self.surf_to_1d = nn.Conv1d(latent_dim, 1, kernel_size=1)  # predicts surface log_f0
        self.col_net = nn.Sequential(
            nn.Conv2d(latent_dim + 1, 48, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GELU(),
            nn.Conv2d(48, 48, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GELU(),
            # 5 channels: [log_vs, signed_dist, n_x, n_z, tau_2d]
            nn.Conv2d(48, 5, kernel_size=1),
        )

    def forward(self, latent_1d: torch.Tensor, h_grid: int) -> tuple[torch.Tensor, torch.Tensor]:
        b, c, w = latent_1d.shape
        z_norm = torch.linspace(0.0, 1.0, h_grid, device=latent_1d.device, dtype=latent_1d.dtype)
        z_2d = z_norm.view(1, 1, h_grid, 1).expand(b, 1, h_grid, w)
        lat_2d = latent_1d.unsqueeze(2).expand(b, c, h_grid, w)
        pred_2d = self.col_net(torch.cat([lat_2d, z_2d], dim=1))  # (B, 5, H, W)
        pred_f0 = self.surf_to_1d(latent_1d).squeeze(1)  # (B, W)
        return pred_2d, pred_f0


def _build_masked_inputs(
    coords: TravelTimeCoords,
    local_ctx: LocalContextStats,
    log_vs: torch.Tensor,
    log_zeta: torch.Tensor,
    row_mask: torch.Tensor,
    masked_2d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build masked input features where masked subsurface patches are replaced with column mean / 0."""
    zeros = torch.zeros(log_vs.shape[0], device=log_vs.device, dtype=log_vs.dtype)
    feats_clean, f0_true, _ = coords(log_vs, log_zeta, row_mask, zeros, zeros)
    # Replace masked_2d regions in input log_vs and log_zeta with neutral reference (0.0)
    keep = 1.0 - masked_2d
    lv_in = log_vs * keep
    lz_in = log_zeta * keep
    feats_in, _, _ = coords(lv_in, lz_in, row_mask, zeros, zeros)
    # Zero out gradient channels inside masked patches so masked patches carry no target leak
    feats_in = feats_in.clone()
    feats_in[:, CH_LOG_VS] = lv_in
    feats_in[:, CH_LOG_ZETA] = lz_in
    cond_in = local_ctx(feats_in)
    return feats_in, cond_in, torch.log(f0_true.clamp_min(1e-3))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-channels", type=int, default=32)
    ap.add_argument("--n-scatter-steps", type=int, default=4)
    ap.add_argument("--n-samples", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.smoke:
        args.n_samples = 16
        args.epochs = 2
        args.batch = 2
        args.workers = 0

    train_ds = ProceduralGeomDataset(n_samples=args.n_samples, nz=128, nx=512, seed=args.seed)
    val_ds = ProceduralGeomDataset(n_samples=64 if not args.smoke else 4, nz=128, nx=512, seed=args.seed + 999999)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    coords = TravelTimeCoords(dz_m=1.0, dx_m=1.0, continuous_h0=True, use_rayleigh_anchors=False).to(device)
    local_ctx = LocalContextStats(dx_m=1.0, include_curvature=True).to(device)
    core = SeisCNO2Dv4(
        in_channels=PHYS_CHANNELS,
        cond_dim=local_ctx.out_dim,
        base_channels=args.base_channels,
        n_scatter_steps=args.n_scatter_steps,
        dx_m=1.0,
        surface_coupling=True,
    ).to(device)
    encoder = ParityEquivariantWrapper(core, odd_channels=ODD_PARITY_CHANNELS, checkpoint_train=True).to(device)
    head = GeomPretrainHead(core.out_dim, nz=128).to(device)

    params = list(core.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs * len(train_loader)), eta_min=1e-5)

    best_val = float("inf")
    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16

    with (args.out / "pretrain_history.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["epoch", "sec", "train_loss", "val_loss", "val_vs", "val_norm", "val_tau2d"])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            train_ds.set_epoch(epoch)
            core.train()
            head.train()
            tr_loss = 0.0
            n_st = 0
            for batch in train_loader:
                lv = batch["log_vs"].to(device, non_blocking=True)
                lz = batch["log_zeta"].to(device, non_blocking=True)
                rm = batch["row_mask"].to(device, non_blocking=True)
                m2d = batch["masked_2d"].to(device, non_blocking=True)
                sd = batch["signed_dist"].to(device, non_blocking=True)
                nx_t = batch["n_x"].to(device, non_blocking=True)
                nz_t = batch["n_z"].to(device, non_blocking=True)
                tau2d = batch["tau_2d"].to(device, non_blocking=True)

                feats_in, cond_in, log_f0_t = _build_masked_inputs(coords, local_ctx, lv, lz, rm, m2d)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    lat = encoder(feats_in, cond_in)
                    pred_2d, pred_f0 = head(lat, lv.shape[1])

                p = pred_2d.float()
                # Masked Vs reconstruction + AREALS distance/normal + GeoPT tau_2d + surface log_f0
                m_den = m2d.sum().clamp_min(1.0)
                loss_vs = ((p[:, 0] - lv).abs() * m2d).sum() / m_den
                loss_dist = F.l1_loss(p[:, 1], sd)
                loss_norm = F.l1_loss(p[:, 2], nx_t) + F.l1_loss(p[:, 3], nz_t)
                loss_tau = F.l1_loss(p[:, 4], tau2d)
                loss_f0 = F.l1_loss(pred_f0.float(), log_f0_t)
                loss = loss_vs + 0.5 * loss_dist + 0.5 * loss_norm + 1.0 * loss_tau + 0.5 * loss_f0

                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                tr_loss += float(loss.item())
                n_st += 1

            core.eval()
            head.eval()
            v_tot, v_vs, v_norm, v_tau, v_n = 0.0, 0.0, 0.0, 0.0, 0
            with torch.no_grad():
                for batch in val_loader:
                    lv = batch["log_vs"].to(device)
                    lz = batch["log_zeta"].to(device)
                    rm = batch["row_mask"].to(device)
                    m2d = batch["masked_2d"].to(device)
                    sd = batch["signed_dist"].to(device)
                    nx_t = batch["n_x"].to(device)
                    nz_t = batch["n_z"].to(device)
                    tau2d = batch["tau_2d"].to(device)
                    feats_in, cond_in, log_f0_t = _build_masked_inputs(coords, local_ctx, lv, lz, rm, m2d)
                    lat = encoder(feats_in, cond_in)
                    pred_2d, pred_f0 = head(lat, lv.shape[1])
                    p = pred_2d.float()
                    l_vs = float((((p[:, 0] - lv).abs() * m2d).sum() / m2d.sum().clamp_min(1.0)).item())
                    l_dist = float(F.l1_loss(p[:, 1], sd).item())
                    l_norm = float((F.l1_loss(p[:, 2], nx_t) + F.l1_loss(p[:, 3], nz_t)).item())
                    l_tau = float(F.l1_loss(p[:, 4], tau2d).item())
                    l_f0 = float(F.l1_loss(pred_f0.float(), log_f0_t).item())
                    v_tot += l_vs + 0.5 * l_dist + 0.5 * l_norm + 1.0 * l_tau + 0.5 * l_f0
                    v_vs += l_vs
                    v_norm += l_norm
                    v_tau += l_tau
                    v_n += 1

            v_tot /= max(v_n, 1)
            row = {
                "epoch": epoch,
                "sec": time.perf_counter() - t0,
                "train_loss": tr_loss / max(n_st, 1),
                "val_loss": v_tot,
                "val_vs": v_vs / max(v_n, 1),
                "val_norm": v_norm / max(v_n, 1),
                "val_tau2d": v_tau / max(v_n, 1),
            }
            writer.writerow(row)
            fh.flush()
            print(
                f"pretrain ep {epoch:03d} | tr={row['train_loss']:.4f} val={row['val_loss']:.4f} "
                f"(vs={row['val_vs']:.4f} norm={row['val_norm']:.4f} tau2d={row['val_tau2d']:.4f}) ({row['sec']:.1f}s)",
                flush=True,
            )
            if v_tot < best_val:
                best_val = v_tot
                torch.save(
                    {
                        "epoch": epoch,
                        "val_loss": best_val,
                        "config": vars(args) | {"out": str(args.out)},
                        "core_state_dict": core.state_dict(),
                    },
                    args.out / "best_geom_core.pt",
                )

    (args.out / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2) + "\n")
    print(f"Done. Best val_loss={best_val:.4f} saved to {args.out / 'best_geom_core.pt'}", flush=True)


if __name__ == "__main__":
    main()
