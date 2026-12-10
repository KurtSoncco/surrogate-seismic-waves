"""Stage S2 (v4) High-Resolution Multi-Scale Self-Composing 2D Seismic Operator (SeisCNO2Dv4).

Addresses the high-frequency architectural bottlenecks of SeisCNO2D:
1. High-Frequency Scaling (HFS) skip connections (Khodakarami et al., arXiv:2503.13695v1)
   preserving fine spatial impedance contrasts without FFT overhead.
2. Full residual processing at 1 m (d0) and 2 m (d1) + fine-scale Born/Neumann
   scattering at stride 4 m (resolving wavelengths >= 8 m, i.e., all waves up to 10 Hz
   in 100 m/s soft soil — eliminating the stride-16 m Nyquist blind spot).
3. Multi-scale Self-Composing Neural Operator recursion (SC-NO / MS-MSNO,
   He et al. arXiv:2508.20650v2; Ming et al. arXiv:2611.39460v1) with dynamic
   Train-and-Unroll depth K = 2 -> 4 -> 6.
4. Scale-specialized multi-resolution surface latents (z_low, z_mid, z_high)
   retaining exact translation equivariance, Z2 reflection symmetry, and zero
   cross-x normalization leakage.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from .cno_operator import (
    AntiAliasDown2d,
    AntiAliasUp2d,
    CNOBlock2d,
    LocalFiLM2d,
    SurfaceWaveCoupling1d,
    TravelTimeSurfaceReadout,
)
from .physics_invariants import (
    CH_LOG_VS,
    CH_ROW_MASK,
    CH_TAU_FRAC,
    CH_Z_NORM,
    PHYS_CHANNELS,
    replicate_box_mean_1d,
)


class HighFreqScaleSkip2d(nn.Module):
    """Latent-space High-Frequency Scaling (HFS, arXiv:2503.13695v1).

    Decomposes a 2D encoder skip tensor into local low-pass and high-pass
    components via replicate-padded 3x3 average pooling and boosts high-pass
    spatial details with learnable per-channel scaling. Strictly translation-
    and reflection-equivariant with zero cross-domain leakage.
    """

    def __init__(self, channels: int, init_boost: float = 0.25):
        super().__init__()
        self.gamma_hi = nn.Parameter(torch.full((1, int(channels), 1, 1), float(init_boost)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
        high = x - low
        return x + self.gamma_hi * high


class SelfComposingScatter2d(nn.Module):
    """Shared-weight Born/Neumann iterative scattering block (SC-NO, arXiv:2508.20650v2).

    Applies ``K`` shared-weight contrast-modulated scattering updates at a given
    grid resolution, supporting dynamic Train-and-Unroll depth and gradient
    checkpointing for VRAM efficiency.
    """

    def __init__(
        self,
        channels: int,
        *,
        dilations: tuple[tuple[int, int], ...] = ((1, 2), (1, 4)),
        n_steps: int = 2,
        checkpoint_steps: bool = True,
    ):
        super().__init__()
        self.n_steps = max(1, int(n_steps))
        self.checkpoint_steps = bool(checkpoint_steps)
        self.contrast_proj = nn.Conv2d(1, channels, kernel_size=1)
        self.step_blocks = nn.ModuleList([CNOBlock2d(channels, dilation=d) for d in dilations])
        self.mix = nn.Conv2d(2 * channels, channels, kernel_size=1)
        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)

    def _one_step(self, u: torch.Tensor, dm_feat: torch.Tensor) -> torch.Tensor:
        s = u * dm_feat
        for blk in self.step_blocks:
            s = blk(s)
        return u + self.mix(torch.cat([u, s], dim=1))

    def forward(self, h: torch.Tensor, delta_m: torch.Tensor, *, n_steps: int | None = None) -> torch.Tensor:
        steps = self.n_steps if n_steps is None else max(1, int(n_steps))
        dm = F.interpolate(delta_m, size=h.shape[-2:], mode="bilinear", align_corners=False)
        dm_feat = torch.tanh(self.contrast_proj(dm))
        u = h
        for _ in range(steps):
            if self.training and self.checkpoint_steps and torch.is_grad_enabled():
                u = _grad_checkpoint(self._one_step, u, dm_feat, use_reentrant=False)
            else:
                u = self._one_step(u, dm_feat)
        return u


class SeisCNO2Dv4(nn.Module):
    """High-resolution multi-scale SC-NO 2D backbone emitting scale-matched surface latents.

    Key upgrades over SeisCNO2D:
    - Fine-scale iterative scattering at stride 4 m (resolves 3-10 Hz wavelengths >= 8 m).
    - Coarse-scale iterative scattering at stride 16 m (basin-scale 0.2-3 Hz modes).
    - HFS skip enhancement on e0, e1, e2 + full CNOBlock2d at d0 (1 m).
    - Multi-resolution surface latent fusion (z_high 1m + z_mid 2m + z_low 4m -> out_dim).
    - Extended horizontal surface-wave coupling dilations (1, 4, 16, 64) on the 1 m grid.
    """

    def __init__(
        self,
        in_channels: int = PHYS_CHANNELS,
        cond_dim: int = 20,
        base_channels: int = 32,
        *,
        n_scatter_steps: int = 2,
        dx_m: float = 1.0,
        surface_coupling: bool = True,
        checkpoint_scatter: bool = True,
        coarse_contrast_radius_m: float = 500.0,
    ):
        super().__init__()
        c0 = int(base_channels)
        c1, c2, c3, c4 = 2 * c0, 3 * c0, 4 * c0, 4 * c0
        self.dx_m = float(dx_m)
        self.coarse_contrast_radius_m = float(coarse_contrast_radius_m)
        self.n_scatter_steps = max(1, int(n_scatter_steps))
        # Surface latent dims: z_high (2*c0 from 1m), z_mid (c0 from 2m), z_low (c0 from 4m) -> 4*c0 total!
        self.out_dim = 4 * c0

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c0, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GELU(),
            CNOBlock2d(c0, dilation=(1, 1)),
        )
        # Encoder: 1m (e0) -> 2m (e1) -> 4m (e2) -> 8m (e3) -> 16m (b4)
        self.down1 = AntiAliasDown2d(c0, c1)
        self.enc1 = CNOBlock2d(c1)
        self.down2 = AntiAliasDown2d(c1, c2)
        self.enc2 = CNOBlock2d(c2)
        self.down3 = AntiAliasDown2d(c2, c3)
        self.enc3 = CNOBlock2d(c3)
        self.down4 = AntiAliasDown2d(c3, c4)

        # HFS skip enhancers on high-resolution levels (1m, 2m, 4m)
        self.hfs0 = HighFreqScaleSkip2d(c0, init_boost=0.25)
        self.hfs1 = HighFreqScaleSkip2d(c1, init_boost=0.25)
        self.hfs2 = HighFreqScaleSkip2d(c2, init_boost=0.20)

        # Coarse 16m dilated backbone + self-composing basin-scale scattering
        self.coarse_dilated = nn.Sequential(
            CNOBlock2d(c4, dilation=(1, 1)),
            CNOBlock2d(c4, dilation=(1, 2)),
            CNOBlock2d(c4, dilation=(1, 4)),
            CNOBlock2d(c4, dilation=(2, 8)),
            CNOBlock2d(c4, dilation=(1, 16)),
        )
        self.scatter_coarse = SelfComposingScatter2d(
            c4,
            dilations=((1, 4), (1, 8)),
            n_steps=n_scatter_steps,
            checkpoint_steps=checkpoint_scatter,
        )

        # Fine 4m self-composing high-frequency scattering (wavelengths >= 8 m -> up to 10 Hz!)
        self.scatter_fine = SelfComposingScatter2d(
            c2,
            dilations=((1, 1), (1, 3), (1, 6)),
            n_steps=n_scatter_steps,
            checkpoint_steps=checkpoint_scatter,
        )

        # Decoder 4 -> 0 with local FiLM
        self.up4 = AntiAliasUp2d(c4, c3)
        self.fuse3 = nn.Conv2d(2 * c3, c3, kernel_size=1)
        self.dec3 = CNOBlock2d(c3)
        self.film3 = LocalFiLM2d(cond_dim, c3)

        self.up3 = AntiAliasUp2d(c3, c2)
        self.fuse2 = nn.Conv2d(2 * c2, c2, kernel_size=1)
        self.dec2 = CNOBlock2d(c2)
        self.film2 = LocalFiLM2d(cond_dim, c2)

        self.up2 = AntiAliasUp2d(c2, c1)
        self.fuse1 = nn.Conv2d(2 * c1, c1, kernel_size=1)
        self.dec1 = CNOBlock2d(c1)
        self.film1 = LocalFiLM2d(cond_dim, c1)

        self.up1 = AntiAliasUp2d(c1, c0)
        self.fuse0 = nn.Conv2d(2 * c0, c0, kernel_size=1)
        self.dec0 = CNOBlock2d(c0, dilation=(1, 2))
        self.film0 = LocalFiLM2d(cond_dim, c0)

        # Scale-matched surface projections (1m fine + 2m mid + 4m low)
        self.surface_high = TravelTimeSurfaceReadout(c0, surface_rows=4, surface_coupling=False)
        self.mid_proj = nn.Conv1d(c1, c0, kernel_size=1)
        self.low_proj = nn.Conv1d(c2, c0, kernel_size=1)
        self.lateral_couple = (
            SurfaceWaveCoupling1d(self.out_dim, dilations=(1, 4, 16, 64))
            if surface_coupling
            else None
        )

    def set_scatter_steps(self, n_steps: int) -> None:
        k = max(1, int(n_steps))
        self.n_scatter_steps = k
        self.scatter_coarse.n_steps = k
        self.scatter_fine.n_steps = k

    def _pad_to_16(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        h, w = x.shape[-2], x.shape[-1]
        pad_h = (16 - h % 16) % 16
        pad_w = (16 - w % 16) % 16
        if pad_h == 0 and pad_w == 0:
            return x, 0, 0
        pl = pad_w // 2
        pr = pad_w - pl
        return F.pad(x, (pl, pr, 0, pad_h), mode="replicate"), pl, pad_w

    def forward(self, feats: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        """``feats (B, C_in, H, W)`` -> multi-scale surface latents ``(B, 4*base, W)``."""
        orig_h, orig_w = feats.shape[-2], feats.shape[-1]
        x, pl, pad_w = self._pad_to_16(feats)
        if cond is not None and pad_w > 0:
            pr = pad_w - pl
            cond_p = F.pad(cond, (pl, pr), mode="replicate")
        else:
            cond_p = cond

        # Multi-scale lateral velocity perturbations for fine (60m) and coarse Born scattering.
        lv = x[:, CH_LOG_VS]
        r_coarse = max(1, int(round(self.coarse_contrast_radius_m / self.dx_m)))
        r_fine = max(1, int(round(60.0 / self.dx_m)))
        dm_coarse = (lv - replicate_box_mean_1d(lv, r_coarse)).unsqueeze(1)
        dm_fine = (lv - replicate_box_mean_1d(lv, r_fine)).unsqueeze(1)

        # Encoder
        e0 = self.stem(x)
        e1 = self.enc1(self.down1(e0))
        e2 = self.enc2(self.down2(e1))
        e3 = self.enc3(self.down3(e2))
        b4 = self.scatter_coarse(self.coarse_dilated(self.down4(e3)), dm_coarse)

        # Decoder with HFS skips + fine 4m scattering + local FiLM
        d3 = self.dec3(self.fuse3(torch.cat([self.up4(b4, e3.shape[-2:]), e3], dim=1)))
        if cond_p is not None:
            d3 = self.film3(d3, cond_p)

        d2 = self.dec2(self.fuse2(torch.cat([self.up3(d3, e2.shape[-2:]), self.hfs2(e2)], dim=1)))
        d2 = self.scatter_fine(d2, dm_fine)
        if cond_p is not None:
            d2 = self.film2(d2, cond_p)

        d1 = self.dec1(self.fuse1(torch.cat([self.up2(d2, e1.shape[-2:]), self.hfs1(e1)], dim=1)))
        if cond_p is not None:
            d1 = self.film1(d1, cond_p)

        d0 = self.dec0(self.fuse0(torch.cat([self.up1(d1, e0.shape[-2:]), self.hfs0(e0)], dim=1)))
        if cond_p is not None:
            d0 = self.film0(d0, cond_p)

        # Crop back to exact original (H, W) for fine surface readout, and upsample mid/low surface slices.
        d0_c = d0[:, :, :orig_h, pl : pl + orig_w]
        z_high = self.surface_high(
            d0_c,
            feats[:, CH_ROW_MASK],
            feats[:, CH_TAU_FRAC],
            feats[:, CH_Z_NORM],
        )  # (B, 2*c0, W)

        # Mid (2m) and Low (4m) near-surface representations interpolated cleanly to exact width W.
        pad_w_tot = x.shape[-1]
        d1_surf = d1[:, :, : min(4, d1.shape[2]), :].mean(dim=2)  # (B, c1, W_p/2)
        d1_full = F.interpolate(d1_surf.float(), size=pad_w_tot, mode="linear", align_corners=False)[..., pl : pl + orig_w]
        z_mid = self.mid_proj(d1_full)  # (B, c0, W)

        d2_surf = d2[:, :, : min(3, d2.shape[2]), :].mean(dim=2)  # (B, c2, W_p/4)
        d2_full = F.interpolate(d2_surf.float(), size=pad_w_tot, mode="linear", align_corners=False)[..., pl : pl + orig_w]
        z_low = self.low_proj(d2_full)  # (B, c0, W)

        out = torch.cat([z_high.float(), z_mid.float(), z_low.float()], dim=1)  # (B, 4*c0, W)
        if self.lateral_couple is not None:
            out = self.lateral_couple(out)
        return out
