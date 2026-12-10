"""Stage S2 (v4) Joint 2D (x, f) Surface-Wave Operator Head.

Solves the station-independent 1D decoder bottleneck by propagating coherent
surface-wave dispersion curves and basin standing-wave checkerboards directly
on a uniform 5 m surface-by-frequency sheet ``(B, C, W_5, F_c)`` *before*
querying arbitrary station coordinates ``query``.

Key guarantees:
1. Bit-exact ``g == 0.0`` whenever ``alpha == 0.0`` (1D columns & rock flanks).
2. Exact Z2 horizontal reflection equivariance via Reynolds parity symmetrization
   (negating odd-parity ``d_x log f0`` under x-flip).
3. Exact query-set invariance and arbitrary width generalization (500-2500+ m),
   because all lateral (x, f) interactions use per-pixel ChannelRMSNorm2d,
   replicate-padded 2D dilated convs, and symmetric distance-biased axial
   attention (zero absolute x, zero global width normalization).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from .cno_operator import ChannelRMSNorm2d
from .spectral_heads import FrequencyWarpedReadout, quasistatic_low_gate


class _XFConvBlock2d(nn.Module):
    """Anisotropic non-periodic 2D (x, f) dilated residual block with per-pixel RMSNorm."""

    def __init__(self, channels: int, *, dilation_x: int = 1, dilation_f: int = 1):
        super().__init__()
        dx, df = int(dilation_x), int(dilation_f)
        self.norm1 = ChannelRMSNorm2d(channels)
        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=(dx, df),
            dilation=(dx, df),
            padding_mode="replicate",
        )
        self.norm2 = ChannelRMSNorm2d(channels)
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


class AxialDistanceAttentionX(nn.Module):
    """Translation- and reflection-equivariant multi-head self-attention along x per frequency bin.

    Models long-range basin-wall-to-wall standing-wave interference (inspired by
    Balaji et al., arXiv:2602.11197v1) with a strictly symmetric relative
    distance bias ``-softplus(decay_h) * |x_i - x_j|`` (zero absolute x!).
    Runs on coarse-frequency bins (``F_attn``) for O(W_5^2 * F_attn) efficiency.
    """

    def __init__(
        self,
        channels: int,
        n_heads: int = 4,
        f_pool: int = 4,
        *,
        alpha_mask_attn: bool = False,
        min_decay_per_cell: float = 0.0,
    ):
        super().__init__()
        assert channels % n_heads == 0
        self.channels = int(channels)
        self.n_heads = int(n_heads)
        self.head_dim = channels // n_heads
        self.f_pool = max(1, int(f_pool))
        self.alpha_mask_attn = bool(alpha_mask_attn)
        self.min_decay_per_cell = float(min_decay_per_cell)
        self.norm = ChannelRMSNorm2d(channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, kernel_size=1)
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        # Multi-scale symmetric horizontal attenuation rates per head (in units of 5 m cells).
        init_decays = torch.linspace(0.01, 0.15, n_heads)
        raw_d = torch.log(torch.expm1(init_decays))
        self.raw_decay = nn.Parameter(raw_d.view(1, n_heads, 1, 1))

    def forward(self, x: torch.Tensor, alpha_w5: torch.Tensor | None = None) -> torch.Tensor:
        """``x: (B, C, W_5, F_c)``, optional ``alpha_w5: (B, W_5)`` -> ``(B, C, W_5, F_c)``."""
        b, c, w5, fc = x.shape
        h = self.norm(x)
        if self.f_pool > 1 and fc >= self.f_pool * 2:
            h_ds = F.avg_pool2d(h, kernel_size=(1, self.f_pool), stride=(1, self.f_pool))
        else:
            h_ds = h
        fa = h_ds.shape[-1]

        qkv = self.qkv(h_ds)  # (B, 3C, W_5, F_a)
        # Permute to (B * F_a, n_heads, W_5, head_dim)
        qkv = qkv.permute(0, 3, 1, 2).reshape(b * fa, 3, self.n_heads, self.head_dim, w5)
        q = qkv[:, 0].transpose(-1, -2)  # (BF, H, W_5, D)
        k = qkv[:, 1].transpose(-1, -2)
        v = qkv[:, 2].transpose(-1, -2)

        scale = 1.0 / math.sqrt(float(self.head_dim))
        logits = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale  # (BF, H, W_5, W_5)
        pos = torch.arange(w5, device=x.device, dtype=torch.float32)
        dist = (pos.unsqueeze(0) - pos.unsqueeze(1)).abs().view(1, 1, w5, w5)
        decay = F.softplus(self.raw_decay.float()) + self.min_decay_per_cell
        logits = logits - decay * dist
        if self.alpha_mask_attn and alpha_w5 is not None:
            # Down-weight flat 1D edge-padded keys (alpha -> 0) so arbitrary pad-to-width ratios do not dilute attention.
            log_alp = torch.log(alpha_w5.float().clamp_min(1e-3)).view(b, 1, 1, 1, w5).expand(b, fa, 1, 1, w5)
            logits = logits + log_alp.reshape(b * fa, 1, 1, w5)
        attn = F.softmax(logits, dim=-1)
        out = torch.matmul(attn, v.float())  # (BF, H, W_5, D)
        out = out.transpose(-1, -2).reshape(b, fa, c, w5).permute(0, 2, 3, 1).to(dtype=x.dtype)
        if fa != fc:
            out = F.interpolate(out, size=(w5, fc), mode="bilinear", align_corners=False)
        return x + self.out_proj(out)


class _JointXFCore2D(nn.Module):
    """Non-periodic 2D (x, f) core operating on ``(B, in_ch, W_5, F_c)`` -> ``(B, 1, W_5, F_c)``."""

    def __init__(
        self,
        in_ch: int,
        hidden: int = 64,
        *,
        alpha_ch: int = 34,
        alpha_mask_attn: bool = False,
        min_decay_per_cell: float = 0.0,
    ):
        super().__init__()
        self.alpha_ch = int(alpha_ch)
        self.alpha_mask_attn = bool(alpha_mask_attn)
        self.in_proj = nn.Sequential(
            nn.Conv2d(in_ch, hidden, kernel_size=1),
            nn.GELU(),
        )
        # Progressive horizontal dilations (1, 2, 4, 8, 16, 32) at 5 m stride -> >315 m lateral reach!
        self.blocks = nn.ModuleList(
            [
                _XFConvBlock2d(hidden, dilation_x=1, dilation_f=1),
                _XFConvBlock2d(hidden, dilation_x=2, dilation_f=2),
                _XFConvBlock2d(hidden, dilation_x=4, dilation_f=4),
                AxialDistanceAttentionX(
                    hidden, n_heads=4, f_pool=4,
                    alpha_mask_attn=alpha_mask_attn, min_decay_per_cell=min_decay_per_cell,
                ),
                _XFConvBlock2d(hidden, dilation_x=8, dilation_f=2),
                _XFConvBlock2d(hidden, dilation_x=16, dilation_f=4),
                _XFConvBlock2d(hidden, dilation_x=32, dilation_f=8),
                AxialDistanceAttentionX(
                    hidden, n_heads=4, f_pool=4,
                    alpha_mask_attn=alpha_mask_attn, min_decay_per_cell=min_decay_per_cell,
                ),
            ]
        )
        self.out_norm = ChannelRMSNorm2d(hidden)
        self.out_proj = nn.Conv2d(hidden, 1, kernel_size=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, sheet: torch.Tensor) -> torch.Tensor:
        alpha_w5 = sheet[:, self.alpha_ch, :, 0] if self.alpha_mask_attn else None
        h = self.in_proj(sheet)
        for blk in self.blocks:
            if isinstance(blk, AxialDistanceAttentionX):
                if self.training and torch.is_grad_enabled():
                    h = _grad_checkpoint(blk, h, alpha_w5, use_reentrant=False)
                else:
                    h = blk(h, alpha_w5)
            else:
                if self.training and torch.is_grad_enabled():
                    h = _grad_checkpoint(blk, h, use_reentrant=False)
                else:
                    h = blk(h)
        return self.out_proj(F.gelu(self.out_norm(h)))


def sample_xf_sheet(sheet: torch.Tensor, query_x_5m: torch.Tensor) -> torch.Tensor:
    """Float32 linear sample of ``sheet (B, F, W_5)`` at float coords ``query_x_5m (B, K)`` -> ``(B, K, F)``."""
    with torch.autocast(device_type=sheet.device.type, enabled=False):
        s32 = sheet.float()
        q32 = query_x_5m.float()
        w5 = s32.shape[-1]
        q = q32.clamp(0.0, float(w5 - 1))
        q0 = q.floor().long()
        q1 = (q0 + 1).clamp(max=w5 - 1)
        t = (q - q0.to(dtype=torch.float32)).unsqueeze(-1)
        b, f_len, _ = s32.shape
        k = q.shape[1]
        v0 = torch.gather(s32, 2, q0[:, None, :].expand(b, f_len, k)).transpose(1, 2)
        v1 = torch.gather(s32, 2, q1[:, None, :].expand(b, f_len, k)).transpose(1, 2)
        return v0 * (1.0 - t) + v1 * t


class JointXFSurfaceWaveHead(nn.Module):
    """Dual-branch v4 readout: unpinned 1D FrequencyWarpedReadout + Joint 2D (x, f) Surface-Wave Operator.

    Computes:
        1. ``g_1d_warp + g_1d_amp`` via ``FrequencyWarpedReadout(v3_2=True)`` at queried stations.
        2. ``g_2d_xf`` via a parity-equivariant 2D ``(x, f)`` surface-wave operator on the uniform
           5 m surface grid (``W_5 x F_c``), then linearly sampled at ``query``.
        3. Total ``g_pred = g_1d + alpha(x) * low_gate(x, f) * g_2d_xf``.
    """

    _LAT_TAUS_S = (0.15, 0.40, 1.00)
    _VALID_BAND_MODES = ("none", "hard_2p5", "smooth_2p5", "adaptive_f0", "three_band")

    def __init__(
        self,
        latent_dim: int,
        *,
        stride_x_m: int = 5,
        f_coarse: int = 192,
        xf_hidden: int = 64,
        head_hidden: int = 96,
        log_clamp: float = 12.0,
        parity_equivariant: bool = True,
        low_cut_ratio: float = 0.22,
        band_split_mode: str = "none",
        alpha_mask_attn: bool = False,
        min_decay_per_cell: float = 0.0,
    ):
        super().__init__()
        if band_split_mode not in self._VALID_BAND_MODES:
            raise ValueError(f"band_split_mode must be one of {self._VALID_BAND_MODES}, got {band_split_mode!r}")
        self.stride_x_m = max(1, int(stride_x_m))
        self.f_coarse = int(f_coarse)
        self.log_clamp = float(log_clamp)
        self.parity_equivariant = bool(parity_equivariant)
        self.low_cut_ratio = float(low_cut_ratio)
        self.band_split_mode = str(band_split_mode)
        self.alpha_mask_attn = bool(alpha_mask_attn)
        self.min_decay_per_cell = float(min_decay_per_cell)

        self.warp_head = FrequencyWarpedReadout(
            latent_dim,
            hidden=head_hidden,
            log_clamp=log_clamp,
            per_bin_norm=True,
            pin_boundaries=True if self.band_split_mode != "none" else False,
            pin_low_only=True if self.band_split_mode == "none" else False,
            use_low_freq_gate=True,
            low_cut_ratio=low_cut_ratio,
            v3_2=True,
        )

        # Compact projection of surface latents into the 2D (x, f) sheet
        self.lat_proj_dim = 32
        self.lat_proj = nn.Conv1d(latent_dim, self.lat_proj_dim, kernel_size=1)
        # Sheet features: lat_proj (32) + [log(f/f0), f/10, alpha, dx_log_f0 (odd!)] (4)
        #                 + 4 log-f harmonics (8) + 3 col-phase harmonics (6) + 3 lat-phase harmonics (6) = 56
        self._alpha_sheet_ch = self.lat_proj_dim + 2  # index of alpha
        self._odd_sheet_ch = self.lat_proj_dim + 3  # index of dx_log_f0
        sheet_in_ch = self.lat_proj_dim + 4 + 8 + 6 + 2 * len(self._LAT_TAUS_S)
        core_kw = dict(
            alpha_ch=self._alpha_sheet_ch,
            alpha_mask_attn=self.alpha_mask_attn,
            min_decay_per_cell=self.min_decay_per_cell,
        )
        self.xf_core = _JointXFCore2D(sheet_in_ch, hidden=xf_hidden, **core_kw)
        self.xf_core_hi = (
            _JointXFCore2D(sheet_in_ch, hidden=xf_hidden, **core_kw)
            if self.band_split_mode != "none"
            else None
        )
        self.xf_core_low = (
            _JointXFCore2D(sheet_in_ch, hidden=max(32, xf_hidden // 2), **core_kw)
            if self.band_split_mode == "three_band"
            else None
        )

    def _build_xf_sheet(
        self,
        latent_grid: torch.Tensor,
        alpha_grid: torch.Tensor,
        f0_grid: torch.Tensor,
        freq_coarse: torch.Tensor,
    ) -> tuple[torch.Tensor, float]:
        """Downsample surface fields to uniform ``stride_x_m`` grid and lift to ``(B, C, W_5, F_c)``."""
        b, _, w = latent_grid.shape
        s = self.stride_x_m
        # Anti-aliased symmetric downsample to uniform ~5 m grid (exact Z2 reflection symmetry!).
        w5 = max(4, int(round(w / float(s))))
        if w > w5 and s > 1:
            r = s // 2
            k = 2 * r + 1
            lat_sm = F.avg_pool1d(F.pad(latent_grid.float(), (r, r), mode="replicate"), kernel_size=k, stride=1)
            alp_sm = F.avg_pool1d(F.pad(alpha_grid.float(), (r, r), mode="replicate"), kernel_size=k, stride=1)
            f0_sm = F.avg_pool1d(F.pad(f0_grid.float().unsqueeze(1), (r, r), mode="replicate"), kernel_size=k, stride=1)
        else:
            lat_sm, alp_sm, f0_sm = latent_grid.float(), alpha_grid.float(), f0_grid.float().unsqueeze(1)
        lat_5 = F.interpolate(lat_sm, size=w5, mode="linear", align_corners=True)
        alp_5 = F.interpolate(alp_sm, size=w5, mode="linear", align_corners=True)
        f0_5 = F.interpolate(f0_sm, size=w5, mode="linear", align_corners=True).squeeze(1)

        lat_p = self.lat_proj(lat_5)  # (B, 32, W_5)
        fc = freq_coarse.shape[0]
        f32 = freq_coarse.float().clamp_min(1e-6)
        log_f = torch.log(f32).view(1, 1, fc)
        f0_c = f0_5.clamp_min(1e-3)
        log_f0 = torch.log(f0_c)  # (B, W_5)
        # Odd-parity lateral gradient of log(f0) along x (captures basin wall slope polarity!)
        lf0_pad = F.pad(log_f0.unsqueeze(1), (1, 1), mode="replicate").squeeze(1)
        dx_log_f0 = (lf0_pad[:, 2:] - lf0_pad[:, :-2]) * 0.5  # (B, W_5)

        log_ft = log_f - log_f0.unsqueeze(-1)  # (B, W_5, F_c)
        f_lin = f32.view(1, 1, fc).expand(b, w5, fc)
        alp_xf = alp_5.squeeze(1).unsqueeze(-1).expand(b, w5, fc)
        dxf0_xf = dx_log_f0.unsqueeze(-1).expand(b, w5, fc)

        feats = [log_ft, f_lin / 10.0, alp_xf, dxf0_xf]
        for m in range(4):
            om = float(2**m) * math.pi * log_ft / math.log(10.0)
            feats.append(torch.sin(om))
            feats.append(torch.cos(om))
        tau_col = (0.25 / f0_c).unsqueeze(-1)  # (B, W_5, 1)
        for m in range(3):
            phi = 2.0 * math.pi * float(2**m) * f_lin * tau_col
            feats.append(torch.sin(phi))
            feats.append(torch.cos(phi))
        for tau_lat in self._LAT_TAUS_S:
            phi = 2.0 * math.pi * float(tau_lat) * f_lin
            feats.append(torch.sin(phi))
            feats.append(torch.cos(phi))

        freq_ch = torch.stack(feats, dim=1)  # (B, C_f, W_5, F_c)
        lat_xf = lat_p.unsqueeze(-1).expand(b, self.lat_proj_dim, w5, fc)
        sheet = torch.cat([lat_xf, freq_ch], dim=1)
        # Exact coordinate mapping from 1m index x in [0, W-1] to 5m index in [0, W_5-1]
        scale_x = float(w5 - 1) / float(max(w - 1, 1))
        return sheet, scale_x

    def _run_xf_core(self, core_mod: nn.Module, sheet: torch.Tensor, n_freq: int) -> torch.Tensor:
        if self.parity_equivariant:
            sheet_flip = torch.flip(sheet, dims=(-2,)).clone()
            sheet_flip[:, self._odd_sheet_ch] = -sheet_flip[:, self._odd_sheet_ch]
            y_pos = core_mod(sheet)
            y_neg = torch.flip(core_mod(sheet_flip), dims=(-2,))
            g_coarse = 0.5 * (y_pos + y_neg)
        else:
            g_coarse = core_mod(sheet)
        return F.interpolate(
            g_coarse.float(),
            size=(g_coarse.shape[2], n_freq),
            mode="bilinear",
            align_corners=True,
        ).squeeze(1).transpose(1, 2)  # (B, F, W_5)

    def predict_xf_grid(
        self,
        latent_grid: torch.Tensor,
        alpha_grid: torch.Tensor,
        f0_grid: torch.Tensor,
        freq_hz: torch.Tensor,
        *,
        core_mod: nn.Module | None = None,
    ) -> tuple[torch.Tensor, float]:
        """Compute full 2D surface-wave sheet ``g_xf_grid (B, F, W_5)`` and coord scale."""
        n_freq = freq_hz.shape[0]
        fc = min(self.f_coarse, n_freq)
        f_idx = torch.linspace(0.0, float(n_freq - 1), fc, device=freq_hz.device)
        i0 = f_idx.floor().long()
        i1 = (i0 + 1).clamp(max=n_freq - 1)
        frac = f_idx - i0.float()
        freq_coarse = freq_hz.float().clamp(0.05, 10.0)[i0] * (1.0 - frac) + freq_hz.float().clamp(0.05, 10.0)[i1] * frac

        sheet, scale_x = self._build_xf_sheet(latent_grid, alpha_grid, f0_grid, freq_coarse)
        mod = self.xf_core if core_mod is None else core_mod
        return self._run_xf_core(mod, sheet, n_freq), scale_x

    def forward(
        self,
        station_latent: torch.Tensor,
        station_alpha: torch.Tensor,
        station_f0: torch.Tensor,
        prior_log_tf: torch.Tensor,
        freq_hz: torch.Tensor,
        *,
        latent_grid: torch.Tensor,
        alpha_grid: torch.Tensor,
        f0_grid: torch.Tensor,
        query: torch.Tensor,
        f0_eff_hz: torch.Tensor | None = None,
        **_kwargs,
    ) -> dict[str, torch.Tensor]:
        with torch.autocast(device_type=station_latent.device.type, enabled=False):
            out_1d = self.warp_head(
                station_latent,
                station_alpha,
                station_f0,
                prior_log_tf,
                freq_hz,
                f0_eff_hz=f0_eff_hz,
            )
            n_freq = freq_hz.shape[0]
            fc = min(self.f_coarse, n_freq)
            f_idx = torch.linspace(0.0, float(n_freq - 1), fc, device=freq_hz.device)
            i0 = f_idx.floor().long()
            i1 = (i0 + 1).clamp(max=n_freq - 1)
            frac = f_idx - i0.float()
            f_clamped = freq_hz.float().clamp(0.05, 10.0)
            freq_coarse = f_clamped[i0] * (1.0 - frac) + f_clamped[i1] * frac

            sheet, scale_x = self._build_xf_sheet(latent_grid, alpha_grid, f0_grid, freq_coarse)
            q_5 = query.float() * scale_x
            g_xf_grid = self._run_xf_core(self.xf_core, sheet, n_freq)
            g_xf_raw = sample_xf_sheet(g_xf_grid, q_5)  # (B, K, F)

            f0_ref = station_f0 if f0_eff_hz is None else f0_eff_hz
            low_gate = quasistatic_low_gate(freq_hz, f0_ref, self.low_cut_ratio)
            eff_alpha = station_alpha.float() * low_gate
            g_a = out_1d["g_pred"] + eff_alpha * g_xf_raw

            overlap_reg = g_a.new_zeros(())
            if self.band_split_mode == "none":
                g_pred = g_a
                g_xf = eff_alpha * g_xf_raw
            else:
                g_hi_grid = self._run_xf_core(self.xf_core_hi, sheet, n_freq)
                g_hi_raw = sample_xf_sheet(g_hi_grid, q_5)
                g_b = eff_alpha * g_hi_raw
                log_f = torch.log(f_clamped).view(1, 1, -1)
                delta_log = 0.20 * math.log(10.0)
                if self.band_split_mode == "hard_2p5":
                    w_hi = (f_clamped >= 2.5).float().view(1, 1, -1)
                    g_pred = (1.0 - w_hi) * g_a + w_hi * g_b
                elif self.band_split_mode == "smooth_2p5":
                    w_hi = torch.sigmoid((log_f - math.log(2.5)) / delta_log)
                    g_pred = (1.0 - w_hi) * g_a + w_hi * g_b
                    ov_m = ((f_clamped >= 1.6) & (f_clamped <= 3.8)).float().view(1, 1, -1)
                    overlap_reg = ((g_a - g_b).abs() * ov_m).sum() / ov_m.sum().clamp_min(1.0)
                elif self.band_split_mode == "adaptive_f0":
                    fc_x = (2.5 * f0_ref.float()).clamp(1.5, 5.0).unsqueeze(-1)
                    w_hi = torch.sigmoid((log_f - torch.log(fc_x)) / delta_log)
                    g_pred = g_a + w_hi * g_b
                elif self.band_split_mode == "three_band":
                    g_lo_grid = self._run_xf_core(self.xf_core_low, sheet, n_freq)
                    g_lo = eff_alpha * sample_xf_sheet(g_lo_grid, q_5)
                    w_mid = torch.sigmoid((log_f - math.log(0.4)) / delta_log)
                    w_hi = torch.sigmoid((log_f - math.log(2.5)) / delta_log)
                    g_lm = (1.0 - w_mid) * g_lo + w_mid * g_a
                    g_pred = (1.0 - w_hi) * g_lm + w_hi * g_b
                    ov_m = ((f_clamped >= 1.6) & (f_clamped <= 3.8)).float().view(1, 1, -1)
                    overlap_reg = ((g_a - g_b).abs() * ov_m).sum() / ov_m.sum().clamp_min(1.0)
                g_xf = g_pred - out_1d["g_pred"]

            g_pred = g_pred.clamp(-self.log_clamp, self.log_clamp)
            # Enforce exact bit-zero when alpha == 0.0
            zero_gate = station_alpha.float() == 0.0
            g_pred = torch.where(zero_gate, torch.zeros_like(g_pred), g_pred)
            prior32 = prior_log_tf.float()
            log_tf_pred = (prior32 + g_pred).clamp(-20.0, 20.0)
            return {
                "g_pred": g_pred,
                "g_1d": out_1d["g_pred"],
                "g_xf": g_xf,
                "log_tf_pred": log_tf_pred,
                "warped_prior": out_1d["warped_prior"],
                "warped_u": out_1d["warped_u"],
                "warp_delta": out_1d["warp_delta"],
                "overlap_reg": overlap_reg,
            }
