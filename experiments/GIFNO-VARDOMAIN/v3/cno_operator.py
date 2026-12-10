"""Full 2D (x, z) non-periodic multi-scale seismic operator (SeisCNO2D).

Replaces ``FrozenColumnPCA`` (which collapsed depth at Layer 0) and
``DualPathLOGLOStack`` (which had a 20 m – 41.7 m blind band, isolated 20 m
patch seams, periodic wraparound, and global ``SiteFiLM``).

Design grounded in:
- CNO (Raonic et al., arXiv:2302.01178v3) & PICNO (Ma & Alkhalifah, arXiv:2507.16431v1)
- Deep Neural Helmholtz U-NO (Zou et al., arXiv:2311.09608v1)
- NSNO Neumann-series scattering recursion (Chen et al., arXiv:2401.13494v1)
- FC-PINO reflect/continuation & F-FNO (arXiv:2211.15960v4, arXiv:2111.13802v4)
- Zero-shot domain extension locality (de Villeroche et al., arXiv:2606.14597v2)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .physics_invariants import (
    CH_LOG_VS,
    CH_ROW_MASK,
    CH_TAU_FRAC,
    CH_Z_NORM,
    PHYS_CHANNELS,
    replicate_box_mean_1d,
)


class ChannelRMSNorm2d(nn.Module):
    """Strictly per-pixel channel RMSNorm over ``dim=1`` (zero cross-x leakage).

    Unlike ``GroupNorm`` (which averages across the entire spatial width ``W``
    and therefore leaks domain size and distant rock flanks into interior
    predictions), normalizing only across channels at each ``(z, x)`` pixel
    preserves exact translation equivariance, reflection equivariance, and
    width/padding invariance.
    """

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=1, keepdim=True) + self.eps)
        return (x.float() * rms).to(dtype=x.dtype) * self.weight + self.bias


def _local_norm(channels: int) -> nn.Module:
    return ChannelRMSNorm2d(channels)


class AntiAliasDown2d(nn.Module):
    """Anti-aliased 2x downsample (separable [1,2,1] replicate blur + avg_pool2d).

    Using ``avg_pool2d(2, 2)`` preserves exact even-width horizontal reflection
    symmetry and prevents high-wavenumber aliasing at sharp basin walls.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        k = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32) / 4.0
        k2d = torch.outer(k, k).view(1, 1, 3, 3)
        self.register_buffer("blur_k", k2d, persistent=False)
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        k = self.blur_k.to(dtype=x.dtype, device=x.device).expand(c, 1, 3, 3)
        xb = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), k, groups=c)
        xd = F.avg_pool2d(xb, kernel_size=2, stride=2)
        return self.proj(xd)


class AntiAliasUp2d(nn.Module):
    """Anti-aliased 2x upsample (bilinear align_corners=False + replicate 3x3 conv)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, padding_mode="replicate")

    def forward(self, x: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        up = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
        return self.conv(up)


class CNOBlock2d(nn.Module):
    """Non-periodic replicate-padded 2D residual block with optional dilation."""

    def __init__(
        self,
        channels: int,
        *,
        dilation: tuple[int, int] = (1, 1),
    ):
        super().__init__()
        dz, dx = int(dilation[0]), int(dilation[1])
        self.norm1 = _local_norm(channels)
        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=(dz, dx),
            dilation=(dz, dx),
            padding_mode="replicate",
        )
        self.norm2 = _local_norm(channels)
        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            padding_mode="replicate",
        )
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.gelu(self.norm1(x)))
        h = self.conv2(F.gelu(self.norm2(h)))
        return x + h


class LocalFiLM2d(nn.Module):
    """Per-column FiLM conditioning on a 2D feature map ``(B, C, H, W)``.

    Reads only strictly local context ``cond (B, C_cond, W)`` (never global
    window means), resizing horizontally via avg-pooling / linear interp to match ``W``.
    """

    def __init__(self, cond_dim: int, channels: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(cond_dim, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden, 2 * channels, kernel_size=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        w = h.shape[-1]
        cw = cond.shape[-1]
        if cw == w:
            c_res = cond
        elif cw % w == 0:
            stride = cw // w
            c_res = F.avg_pool1d(cond, kernel_size=stride, stride=stride)
        else:
            c_res = F.interpolate(cond, size=w, mode="linear", align_corners=False)
        gb = self.net(c_res)
        gamma, beta = gb.chunk(2, dim=1)
        return h * (1.0 + gamma.unsqueeze(2)) + beta.unsqueeze(2)


class ReflectFactorizedSpectral2d(nn.Module):
    """Non-periodic Factorized 2D Spectral Conv via symmetric mirror extension.

    Mirror-extending ``[u, flip(u)]`` along each axis makes boundaries C0-continuous
    (DCT-like even extension), eliminating periodic wraparound and Gibbs jumps
    across asymmetric basins (FC-PINO / F-FNO style).
    """

    def __init__(self, channels: int, modes_z: int = 8, modes_x: int = 32):
        super().__init__()
        self.channels = int(channels)
        self.modes_z = int(modes_z)
        self.modes_x = int(modes_x)
        scale = 1.0 / max(channels, 1)
        self.w_z = nn.Parameter(scale * torch.randn(channels, channels, self.modes_z, dtype=torch.cfloat))
        self.w_x = nn.Parameter(scale * torch.randn(channels, channels, self.modes_x, dtype=torch.cfloat))
        self.skip = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        _, c, h, w = x.shape
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            # Symmetric mirror extension along x: length 2*w.
            x_ext = torch.cat([xf, torch.flip(xf, dims=(-1,))], dim=-1)
            x_ft = torch.fft.rfft(x_ext, dim=-1, norm="ortho")
            mx = min(self.modes_x, x_ft.shape[-1])
            out_ft_x = torch.zeros_like(x_ft)
            out_ft_x[..., :mx] = torch.einsum("bchw,cdw->bdhw", x_ft[..., :mx], self.w_x[..., :mx])
            ox = torch.fft.irfft(out_ft_x, n=2 * w, dim=-1, norm="ortho")[..., :w]

            # Symmetric mirror extension along z: length 2*h.
            z_ext = torch.cat([xf, torch.flip(xf, dims=(-2,))], dim=-2)
            z_ft = torch.fft.rfft(z_ext, dim=-2, norm="ortho")
            mz = min(self.modes_z, z_ft.shape[-2])
            out_ft_z = torch.zeros_like(z_ft)
            out_ft_z[..., :mz, :] = torch.einsum("bchw,cdh->bdhw", z_ft[..., :mz, :], self.w_z[..., :mz])
            oz = torch.fft.irfft(out_ft_z, n=2 * h, dim=-2, norm="ortho")[..., :h, :]

            out = ox + oz + self.skip(xf)
        return out.to(dtype=in_dtype)


class NeumannScatteringBottleneck(nn.Module):
    """Multi-scale non-periodic bottleneck with NSNO-inspired scattering recursion.

    Combines strictly translation-equivariant dilated 2D residual convolutions
    (dilations 1, 2, 4, 8, 16 at stride 16 m -> continuous coverage up to ~1000 m,
    zero blind band, zero dependence on total canvas width) with an optional
    reflect-padded factorized spectral block and iterative scattering modulated
    by the local lateral velocity contrast ``delta_m(z, x)``.
    """

    def __init__(
        self,
        channels: int,
        *,
        n_scatter_steps: int = 2,
        use_reflect_spectral: bool = False,
        modes_z: int = 8,
        modes_x: int = 32,
    ):
        super().__init__()
        self.n_scatter_steps = max(1, int(n_scatter_steps))
        self.dilated = nn.Sequential(
            CNOBlock2d(channels, dilation=(1, 1)),
            CNOBlock2d(channels, dilation=(1, 2)),
            CNOBlock2d(channels, dilation=(1, 4)),
            CNOBlock2d(channels, dilation=(2, 8)),
            CNOBlock2d(channels, dilation=(1, 16)),
        )
        self.spectral = (
            ReflectFactorizedSpectral2d(channels, modes_z=modes_z, modes_x=modes_x)
            if use_reflect_spectral
            else None
        )
        # Shared-weight Neumann scattering step modulated by lateral contrast delta_m.
        self.contrast_proj = nn.Conv2d(1, channels, kernel_size=1)
        self.scatter_block = CNOBlock2d(channels, dilation=(1, 4))
        self.scatter_mix = nn.Conv2d(2 * channels, channels, kernel_size=1)
        nn.init.zeros_(self.scatter_mix.weight)
        nn.init.zeros_(self.scatter_mix.bias)

    def forward(self, h: torch.Tensor, delta_m: torch.Tensor) -> torch.Tensor:
        h = self.dilated(h)
        if self.spectral is not None:
            h = h + F.gelu(self.spectral(h))
        dm = F.interpolate(delta_m, size=h.shape[-2:], mode="bilinear", align_corners=False)
        dm_feat = torch.tanh(self.contrast_proj(dm))
        u = h
        for _ in range(self.n_scatter_steps):
            scattered = self.scatter_block(u * dm_feat)
            u = u + self.scatter_mix(torch.cat([u, scattered], dim=1))
        return u


class SurfaceWaveCoupling1d(nn.Module):
    """Multi-scale horizontal 1D surface-wave coupling on the uniform 1 m grid.

    Runs on ``(B, C, W)`` *before* station querying ``sample_1d_grid(latent_grid, query)``,
    providing lateral surface-wave interference coupling while preserving exact
    query-set invariance, translation equivariance, and reflection symmetry.
    """

    def __init__(self, channels: int, dilations: tuple[int, ...] = (1, 4, 16)):
        super().__init__()
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size=3,
                    padding=d,
                    dilation=d,
                    padding_mode="replicate",
                )
                for d in dilations
            ]
        )
        self.out_proj = nn.Conv1d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for conv in self.convs:
            rms = torch.rsqrt(h.float().pow(2).mean(dim=1, keepdim=True) + 1e-6).to(dtype=h.dtype)
            h = h + F.gelu(conv(h * rms))
        return x + self.out_proj(h)


class TravelTimeSurfaceReadout(nn.Module):
    """Post-2D depth-to-surface projection ``(B, C, H, W) -> (B, 2*C, W)``.

    Runs strictly *after* full 2D (x, z) multi-scale interaction. Concatenates:
    1. Near-surface free-boundary slice (top 4 rows average).
    2. Travel-time-aware masked depth attention pool over all active rows.
    3. Optional multi-scale horizontal surface-wave coupling block on the 1 m grid.
    """

    def __init__(self, channels: int, surface_rows: int = 4, *, surface_coupling: bool = True):
        super().__init__()
        self.surface_rows = max(1, int(surface_rows))
        self.attn_logits = nn.Sequential(
            nn.Conv2d(channels + 2, channels // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels // 2, 1, kernel_size=1),
        )
        self.lateral_couple = SurfaceWaveCoupling1d(2 * channels) if surface_coupling else None

    def forward(
        self,
        h: torch.Tensor,
        row_mask: torch.Tensor,
        tau_frac: torch.Tensor,
        z_norm: torch.Tensor,
    ) -> torch.Tensor:
        top = min(self.surface_rows, h.shape[2])
        surf = h[:, :, :top, :].mean(dim=2)  # (B, C, W)

        with torch.autocast(device_type=h.device.type, enabled=False):
            h32 = h.float()
            att_in = torch.cat([h32, tau_frac.float().unsqueeze(1), z_norm.float().unsqueeze(1)], dim=1)
            logits = self.attn_logits(att_in).squeeze(1)  # (B, H, W)
            active = row_mask > 0.5
            # Guard against any completely unmasked column.
            any_act = active.any(dim=1, keepdim=True)
            eff_active = torch.where(any_act, active, torch.ones_like(active))
            logits = logits.masked_fill(~eff_active, -1e4)
            weights = F.softmax(logits, dim=1)  # (B, H, W)
            pooled = (h32 * weights.unsqueeze(1)).sum(dim=2)  # (B, C, W)
            out = torch.cat([surf.float(), pooled], dim=1)
            if self.lateral_couple is not None:
                out = self.lateral_couple(out)
        return out


class SeisCNO2D(nn.Module):
    """4-level 2D non-periodic multi-scale CNO backbone.

    Accepts translation-invariant 2D physics features ``feats (B, C_in, H, W)``
    and strictly local context ``cond (B, C_cond, W)``, pads ``(H, W)`` to
    multiples of 16 via replicate padding, processes full 2D (x, z) wave
    scattering across 4 scales + Neumann dilated bottleneck, and projects to
    surface station latents ``(B, out_dim, W)``.
    """

    def __init__(
        self,
        in_channels: int = PHYS_CHANNELS,
        cond_dim: int = 14,
        base_channels: int = 32,
        *,
        n_scatter_steps: int = 2,
        use_reflect_spectral: bool = False,
        contrast_radius_m: int = 500,
        dx_m: float = 1.0,
        surface_coupling: bool = True,
    ):
        super().__init__()
        c0 = int(base_channels)
        c1, c2, c3, c4 = 2 * c0, 3 * c0, 4 * c0, 4 * c0
        self.out_dim = 2 * c0
        self.contrast_radius_m = int(contrast_radius_m)
        self.dx_m = float(dx_m)

        # 1 m contact-preserving stem -> 2m / 4m / 8m / 16m heavy CNO hierarchy.
        # (Shortest resolved seismic wavelength is >= 10 m = 5 cells at 2 m.)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c0, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GELU(),
        )
        # Encoder levels 0 (1m) -> 1 (2m) -> 2 (4m) -> 3 (8m) -> 4 (16m)
        self.down1 = AntiAliasDown2d(c0, c1)
        self.enc1 = CNOBlock2d(c1)
        self.down2 = AntiAliasDown2d(c1, c2)
        self.enc2 = CNOBlock2d(c2)
        self.down3 = AntiAliasDown2d(c2, c3)
        self.enc3 = CNOBlock2d(c3)
        self.down4 = AntiAliasDown2d(c3, c4)

        self.bottleneck = NeumannScatteringBottleneck(
            c4,
            n_scatter_steps=n_scatter_steps,
            use_reflect_spectral=use_reflect_spectral,
        )

        # Decoder levels 4 -> 0 with local-only FiLM conditioning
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
        self.fuse0 = nn.Sequential(
            nn.Conv2d(2 * c0, c0, kernel_size=1),
            nn.GELU(),
        )
        self.film0 = LocalFiLM2d(cond_dim, c0)

        self.surface_readout = TravelTimeSurfaceReadout(c0, surface_coupling=surface_coupling)

    def _pad_to_16(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        h, w = x.shape[-2], x.shape[-1]
        pad_h = (16 - h % 16) % 16
        pad_w = (16 - w % 16) % 16
        if pad_h == 0 and pad_w == 0:
            return x, 0, 0
        # Pad equally left/right (or +1 on right if odd) to keep symmetry clean.
        pl = pad_w // 2
        pr = pad_w - pl
        return F.pad(x, (pl, pr, 0, pad_h), mode="replicate"), pl, pad_w

    def forward(self, feats: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        """``feats (B, C_in, H, W)`` -> surface station latents ``(B, 2*base, W)``."""
        orig_h, orig_w = feats.shape[-2], feats.shape[-1]
        x, pl, pad_w = self._pad_to_16(feats)
        if cond is not None and pad_w > 0:
            pr = pad_w - pl
            cond_p = F.pad(cond, (pl, pr), mode="replicate")
        else:
            cond_p = cond

        # Local lateral velocity perturbation delta_m(z, x) for Neumann scattering.
        lv = x[:, CH_LOG_VS]  # (B, H_p, W_p)
        r_cells = max(1, int(round(self.contrast_radius_m / self.dx_m)))
        delta_m = (lv - replicate_box_mean_1d(lv, r_cells)).unsqueeze(1)  # (B, 1, H_p, W_p)

        # Encoder
        e0 = self.stem(x)
        e1 = self.enc1(self.down1(e0))
        e2 = self.enc2(self.down2(e1))
        e3 = self.enc3(self.down3(e2))
        b4 = self.bottleneck(self.down4(e3), delta_m)

        # Decoder with local FiLM
        d3 = self.dec3(self.fuse3(torch.cat([self.up4(b4, e3.shape[-2:]), e3], dim=1)))
        if cond_p is not None:
            d3 = self.film3(d3, cond_p)

        d2 = self.dec2(self.fuse2(torch.cat([self.up3(d3, e2.shape[-2:]), e2], dim=1)))
        if cond_p is not None:
            d2 = self.film2(d2, cond_p)

        d1 = self.dec1(self.fuse1(torch.cat([self.up2(d2, e1.shape[-2:]), e1], dim=1)))
        if cond_p is not None:
            d1 = self.film1(d1, cond_p)

        d0 = self.fuse0(torch.cat([self.up1(d1, e0.shape[-2:]), e0], dim=1))
        if cond_p is not None:
            d0 = self.film0(d0, cond_p)

        # Crop back to exact original (H, W) before surface readout.
        d0 = d0[:, :, :orig_h, pl : pl + orig_w]
        return self.surface_readout(
            d0,
            feats[:, CH_ROW_MASK],
            feats[:, CH_TAU_FRAC],
            feats[:, CH_Z_NORM],
        )
