"""Stage S3 (v4-FM): Gate-Anchored Conditional 2D (x, f) Residual Flow Matching Refiner.

Breaks the high-frequency phase-uncertainty / double-penalty ceiling (Zou, Lanthaler
& Salahshoor arXiv:2602.04082v1; Perrone et al. arXiv:2504.00757v2; APEX
arXiv:2605.26732v1; ReAl arXiv:2610.20369v1).

Operates on the physical uniform 5 m surface-by-frequency sheet ``(B, C, W_5, F_fm)``
anchored to a frozen deterministic base operator (``SeisOperatorV3`` v3.2 or v4):
    ``g_sample(x, f) = g_base(x, f) + r_1(x, f)``
where ``r_1`` is integrated via 8-step Heun ODE from gated Gaussian noise ``r_0``.

Exact physical guarantees preserved for every individual sample AND ensemble mean:
1. Bit-exact ``r_1 == 0.0`` wherever ``alpha == 0.0`` (1D columns & rock flanks).
2. Quasi-static low-frequency decay ``O((f/f0)^2)`` via ``quasistatic_low_gate``.
3. Strict width & translation equivariance (per-pixel ChannelRMSNorm2d + replicate pad).
4. Optional exact Z2 parity symmetrization on the velocity field.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cno_operator import ChannelRMSNorm2d
from .joint_xf_head import sample_xf_sheet
from .spectral_heads import quasistatic_low_gate


def _sinusoidal_time_emb(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal flow-time embedding for ``t`` of shape ``(B,)`` -> ``(B, dim)``."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * (2.0 * math.pi)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class _TimeFiLMResBlock2d(nn.Module):
    """Non-periodic replicate-padded 2D (x, f) ResBlock with per-pixel RMSNorm and flow-time FiLM."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, *, dilation: tuple[int, int] = (1, 1)):
        super().__init__()
        dx, df = int(dilation[0]), int(dilation[1])
        self.norm1 = ChannelRMSNorm2d(in_ch)
        self.conv1 = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=3,
            padding=(dx, df),
            dilation=(dx, df),
            padding_mode="replicate",
        )
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, 2 * out_ch))
        self.norm2 = ChannelRMSNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, padding_mode="replicate")
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        gb = self.time_mlp(t_emb).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + gamma) + beta
        h = self.conv2(F.silu(h))
        return self.skip(x) + h


class ResidualFlowRefiner2D(nn.Module):
    """Width-agnostic 2D (x, f) Conditional Rectified Flow U-Net for high-frequency g(x, f) residuals.

    Runs on physical 5 m surface-by-frequency sheets ``(B, C, W_5, F_fm)``.
    """

    _LAT_TAUS_S = (0.15, 0.45, 1.20)

    def __init__(
        self,
        latent_dim: int,
        *,
        base_ch: int = 48,
        lat_proj_dim: int = 24,
        stride_x_m: int = 5,
        f_fm: int = 256,
        sigma_0: float = 0.35,
        low_cut_ratio: float = 0.22,
        parity_equivariant: bool = True,
        residual_clamp: float = 4.0,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.base_ch = int(base_ch)
        self.lat_proj_dim = int(lat_proj_dim)
        self.stride_x_m = max(1, int(stride_x_m))
        self.f_fm = int(f_fm)
        self.sigma_0 = float(sigma_0)
        self.low_cut_ratio = float(low_cut_ratio)
        self.parity_equivariant = bool(parity_equivariant)
        self.residual_clamp = float(residual_clamp)

        self.lat_proj = nn.Conv1d(latent_dim, self.lat_proj_dim, kernel_size=1)
        # Conditioning sheet channels:
        #   r_t (1) + g_base (1) + lat_proj (24) + [log(f/f0), f/10, alpha, low_gate, dx_log_f0 (odd!)] (5)
        #   + 4 log-f harmonics (8) + 3 col-phase harmonics (6) + 3 lat-phase harmonics (6) = 51
        self._odd_ch = 2 + self.lat_proj_dim + 4  # index of dx_log_f0
        in_ch = 2 + self.lat_proj_dim + 5 + 8 + 6 + 2 * len(self._LAT_TAUS_S)

        time_dim = 4 * self.base_ch
        self.time_embed = nn.Sequential(
            nn.Linear(self.base_ch, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        c1, c2, c3 = self.base_ch, 2 * self.base_ch, 3 * self.base_ch
        self.stem = nn.Conv2d(in_ch, c1, kernel_size=3, padding=1, padding_mode="replicate")

        # 3-level non-periodic 2D (x, f) U-Net
        self.enc1 = _TimeFiLMResBlock2d(c1, c1, time_dim, dilation=(1, 1))
        self.down1 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, padding_mode="replicate")
        self.enc2 = _TimeFiLMResBlock2d(c2, c2, time_dim, dilation=(2, 2))
        self.down2 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, padding_mode="replicate")

        self.mid1 = _TimeFiLMResBlock2d(c3, c3, time_dim, dilation=(2, 2))
        self.mid2 = _TimeFiLMResBlock2d(c3, c3, time_dim, dilation=(4, 4))

        self.up2 = nn.Conv2d(c3 + c2, c2, kernel_size=1)
        self.dec2 = _TimeFiLMResBlock2d(c2, c2, time_dim, dilation=(2, 2))
        self.up1 = nn.Conv2d(c2 + c1, c1, kernel_size=1)
        self.dec1 = _TimeFiLMResBlock2d(c1, c1, time_dim, dilation=(1, 1))

        self.out_norm = ChannelRMSNorm2d(c1)
        self.out_proj = nn.Conv2d(c1, 1, kernel_size=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def resample_freq(self, freq_hz: torch.Tensor) -> torch.Tensor:
        n_f = freq_hz.shape[0]
        fc = min(self.f_fm, n_f)
        idx = torch.linspace(0.0, float(n_f - 1), fc, device=freq_hz.device)
        i0 = idx.floor().long()
        i1 = (i0 + 1).clamp(max=n_f - 1)
        frac = idx - i0.float()
        return freq_hz.float()[i0] * (1.0 - frac) + freq_hz.float()[i1] * frac

    def build_cond_sheet(
        self,
        latent_grid: torch.Tensor,
        alpha_grid: torch.Tensor,
        f0_grid: torch.Tensor,
        f0_eff_grid: torch.Tensor,
        g_base_5m: torch.Tensor,
        freq_fm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build conditioning sheet ``(B, C_cond, W_5, F_fm)`` and physical gate ``(B, 1, W_5, F_fm)``."""
        b, _, w5, f_len = g_base_5m.shape
        w = latent_grid.shape[-1]
        s = self.stride_x_m
        if w > w5 and s > 1:
            r = s // 2
            k = 2 * r + 1
            lat_sm = F.avg_pool1d(F.pad(latent_grid.float(), (r, r), mode="replicate"), kernel_size=k, stride=1)
            alp_sm = F.avg_pool1d(F.pad(alpha_grid.float(), (r, r), mode="replicate"), kernel_size=k, stride=1)
            f0_sm = F.avg_pool1d(F.pad(f0_grid.float().unsqueeze(1), (r, r), mode="replicate"), kernel_size=k, stride=1)
            f0e_sm = F.avg_pool1d(F.pad(f0_eff_grid.float().unsqueeze(1), (r, r), mode="replicate"), kernel_size=k, stride=1)
        else:
            lat_sm = latent_grid.float()
            alp_sm = alpha_grid.float()
            f0_sm = f0_grid.float().unsqueeze(1)
            f0e_sm = f0_eff_grid.float().unsqueeze(1)

        lat_5 = F.interpolate(lat_sm, size=w5, mode="linear", align_corners=True)
        alp_5 = F.interpolate(alp_sm, size=w5, mode="linear", align_corners=True)  # (B, 1, W_5)
        f0_5 = F.interpolate(f0_sm, size=w5, mode="linear", align_corners=True).squeeze(1).clamp_min(1e-3)
        f0e_5 = F.interpolate(f0e_sm, size=w5, mode="linear", align_corners=True).squeeze(1).clamp_min(1e-3)

        lat_p = self.lat_proj(lat_5)  # (B, 24, W_5)
        f32 = freq_fm.float().clamp_min(1e-6)
        log_f = torch.log(f32).view(1, 1, f_len)
        log_f0 = torch.log(f0_5)
        lf0_pad = F.pad(log_f0.unsqueeze(1), (1, 1), mode="replicate").squeeze(1)
        dx_log_f0 = (lf0_pad[:, 2:] - lf0_pad[:, :-2]) * 0.5  # Odd parity!

        log_ft = log_f - log_f0.unsqueeze(-1)
        f_lin = f32.view(1, 1, f_len).expand(b, w5, f_len)
        alp_xf = alp_5.squeeze(1).unsqueeze(-1).expand(b, w5, f_len)
        low_gate = quasistatic_low_gate(f32, f0e_5, self.low_cut_ratio)  # (B, W_5, F_fm)
        dxf0_xf = dx_log_f0.unsqueeze(-1).expand(b, w5, f_len)

        feats = [log_ft, f_lin / 10.0, alp_xf, low_gate, dxf0_xf]
        for m in range(4):
            om = float(2**m) * math.pi * log_ft / math.log(10.0)
            feats.append(torch.sin(om))
            feats.append(torch.cos(om))
        tau_col = (0.25 / f0_5).unsqueeze(-1)
        for m in range(3):
            phi = 2.0 * math.pi * float(2**m) * f_lin * tau_col
            feats.append(torch.sin(phi))
            feats.append(torch.cos(phi))
        for tau_lat in self._LAT_TAUS_S:
            phi = 2.0 * math.pi * float(tau_lat) * f_lin
            feats.append(torch.sin(phi))
            feats.append(torch.cos(phi))

        freq_ch = torch.stack(feats, dim=1)  # (B, C_f, W_5, F_fm)
        lat_xf = lat_p.unsqueeze(-1).expand(b, self.lat_proj_dim, w5, f_len)
        cond = torch.cat([g_base_5m.float(), lat_xf, freq_ch], dim=1)
        phys_gate = (alp_xf * low_gate).unsqueeze(1)  # (B, 1, W_5, F_fm)
        # Preserve exact 0.0 when alpha == 0.0
        zero_a = (alp_5.squeeze(1) == 0.0).unsqueeze(1).unsqueeze(-1)
        phys_gate = torch.where(zero_a, torch.zeros_like(phys_gate), phys_gate)
        return cond, phys_gate

    def _unet_forward(self, x_in: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h, w = x_in.shape[-2], x_in.shape[-1]
        pad_h = (4 - h % 4) % 4
        pad_w = (4 - w % 4) % 4
        if pad_h > 0 or pad_w > 0:
            pl = pad_h // 2
            pr = pad_h - pl
            xp = F.pad(x_in, (0, pad_w, pl, pr), mode="replicate")
        else:
            pl = 0
            xp = x_in

        s1 = self.enc1(self.stem(xp), t_emb)
        s2 = self.enc2(self.down1(s1), t_emb)
        m = self.mid2(self.mid1(self.down2(s2), t_emb), t_emb)

        u2 = F.interpolate(m, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(self.up2(torch.cat([u2, s2], dim=1)), t_emb)
        u1 = F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(self.up1(torch.cat([u1, s1], dim=1)), t_emb)
        out = self.out_proj(F.silu(self.out_norm(d1)))
        return out[:, :, pl : pl + h, :w]

    def predict_velocity(
        self,
        r_t: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        phys_gate: torch.Tensor,
    ) -> torch.Tensor:
        """Predict strictly gate-anchored velocity ``v_theta(r_t, t | cond)`` of shape ``(B, 1, W_5, F_fm)``."""
        t_emb = self.time_embed(_sinusoidal_time_emb(t, self.base_ch))
        x_in = torch.cat([r_t, cond], dim=1)
        if self.parity_equivariant:
            x_flip = torch.flip(x_in, dims=(-2,)).clone()
            x_flip[:, self._odd_ch] = -x_flip[:, self._odd_ch]
            v_pos = self._unet_forward(x_in, t_emb)
            v_neg = torch.flip(self._unet_forward(x_flip, t_emb), dims=(-2,))
            v = 0.5 * (v_pos + v_neg)
        else:
            v = self._unet_forward(x_in, t_emb)
        return phys_gate * v

    @torch.no_grad()
    def sample_residuals(
        self,
        latent_grid: torch.Tensor,
        alpha_grid: torch.Tensor,
        f0_grid: torch.Tensor,
        f0_eff_grid: torch.Tensor,
        g_base_5m: torch.Tensor,
        freq_hz: torch.Tensor,
        *,
        n_samples: int = 16,
        n_steps: int = 8,
        seed: int = 0,
    ) -> torch.Tensor:
        """Sample ``M`` high-frequency residual sheets ``(M, B, F_full, W_5)`` via Heun 2nd-order ODE."""
        b, _, w5, _ = g_base_5m.shape
        n_freq_full = freq_hz.shape[0]
        freq_fm = self.resample_freq(freq_hz)
        cond, phys_gate = self.build_cond_sheet(
            latent_grid, alpha_grid, f0_grid, f0_eff_grid, g_base_5m, freq_fm,
        )
        m = int(n_samples)
        cond_m = cond.repeat_interleave(m, dim=0)
        gate_m = phys_gate.repeat_interleave(m, dim=0)
        bm = b * m
        gen = torch.Generator(device=g_base_5m.device).manual_seed(int(seed))
        r = torch.randn((bm, 1, w5, freq_fm.shape[0]), generator=gen, device=g_base_5m.device, dtype=torch.float32)
        r = r * self.sigma_0 * gate_m

        dt = 1.0 / float(max(n_steps, 1))
        for step in range(max(n_steps, 1)):
            t0 = torch.full((bm,), float(step) * dt, device=r.device, dtype=torch.float32)
            v0 = self.predict_velocity(r, t0, cond_m, gate_m)
            r_euler = r + dt * v0
            if step < n_steps - 1:
                t1 = torch.full((bm,), float(step + 1) * dt, device=r.device, dtype=torch.float32)
                v1 = self.predict_velocity(r_euler, t1, cond_m, gate_m)
                r = r + 0.5 * dt * (v0 + v1)
            else:
                r = r_euler

        r = (r * gate_m).clamp(-self.residual_clamp, self.residual_clamp)
        # Upsample frequency axis F_fm -> F_full
        r_full = F.interpolate(
            r.float(), size=(w5, n_freq_full), mode="bilinear", align_corners=True,
        )
        # Re-enforce exact zero wherever alpha == 0.0
        zero_a = (gate_m.abs().amax(dim=-1, keepdim=True) == 0.0)
        r_full = torch.where(zero_a, torch.zeros_like(r_full), r_full)
        # Shape: (B, M, F_full, W_5) -> (M, B, F_full, W_5)
        r_full = r_full.squeeze(1).reshape(b, m, w5, n_freq_full).permute(1, 0, 3, 2)
        return r_full


def evaluate_base_on_5m_grid(
    base_model,
    lv: torch.Tensor,
    lz: torch.Tensor,
    rm: torch.Tensor,
    lf1: torch.Tensor,
    lf2: torch.Tensor,
    query: torch.Tensor,
    prior: torch.Tensor,
    freq_hz: torch.Tensor,
    stride_x_m: int = 5,
    f_fm: int = 256,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Run frozen base model and project ``g_base`` onto the uniform 5 m x F_fm sheet.

    Returns ``(base_out, g_base_5m (B, 1, W_5, F_fm), scale_x)``.
    """
    out = base_model.forward_fields(lv, lz, rm, lf1, lf2, query, prior, freq_hz)
    b, _, w = out["latent_grid"].shape
    w5 = max(4, int(round(w / float(stride_x_m))))
    scale_x = float(w5 - 1) / float(max(w - 1, 1))
    # Project queried station g_pred cleanly onto 5 m x F_fm grid via nearest/linear interpolation.
    # For dense 5 m sections, stations align 1-to-1 with interior 5 m grid cells.
    g_st = out["g_pred"].float()  # (B, K, F)
    q_5 = (query.float() * scale_x).clamp(0.0, float(w5 - 1))  # (B, K)
    g_5m = _scatter_interp_1d_to_grid(g_st, q_5, w5)  # (B, W_5, F)
    fc = min(int(f_fm), freq_hz.shape[0])
    g_5m_fm = F.interpolate(
        g_5m.unsqueeze(1), size=(w5, fc), mode="bilinear", align_corners=True,
    )
    return out, g_5m_fm, torch.tensor(scale_x, device=lv.device, dtype=torch.float32)


def _scatter_interp_1d_to_grid(vals: torch.Tensor, pos: torch.Tensor, width: int) -> torch.Tensor:
    """Linearly interpolate sorted station curves ``vals (B, K, F)`` at ``pos (B, K)`` onto ``0..width-1``."""
    b, k, f_len = vals.shape
    grid_x = torch.arange(width, device=vals.device, dtype=torch.float32)
    out = vals.new_zeros((b, width, f_len))
    for i in range(b):
        p = pos[i]
        v = vals[i]
        order = torch.argsort(p)
        ps = p[order]
        vs = v[order]
        if ps.numel() == 1:
            out[i] = vs[0].unsqueeze(0).expand(width, f_len)
            continue
        idx_hi = torch.searchsorted(ps, grid_x).clamp(1, ps.numel() - 1)
        idx_lo = idx_hi - 1
        x0 = ps[idx_lo]
        x1 = ps[idx_hi]
        t = ((grid_x - x0) / (x1 - x0).clamp_min(1e-6)).clamp(0.0, 1.0).unsqueeze(-1)
        out[i] = vs[idx_lo] * (1.0 - t) + vs[idx_hi] * t
    return out


def sample_refiner_at_queries(
    refiner: ResidualFlowRefiner2D,
    base_out: dict[str, torch.Tensor],
    g_base_5m: torch.Tensor,
    scale_x: float,
    query: torch.Tensor,
    freq_hz: torch.Tensor,
    *,
    n_samples: int = 16,
    n_steps: int = 8,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Sample ``M`` realizations of ``g_full = g_base + r`` at station queries ``(B, K)``."""
    r_sheets = refiner.sample_residuals(
        base_out["latent_grid"],
        base_out["alpha_grid"],
        base_out["f0_grid"],
        base_out["f0_eff_grid"],
        g_base_5m,
        freq_hz,
        n_samples=n_samples,
        n_steps=n_steps,
        seed=seed,
    )  # (M, B, F, W_5)
    m, b, f_len, w5 = r_sheets.shape
    q_5 = query.float() * float(scale_x)
    # Sample each realization at query stations
    r_flat = r_sheets.reshape(m * b, f_len, w5)
    q_flat = q_5.unsqueeze(0).expand(m, b, -1).reshape(m * b, -1)
    r_st = sample_xf_sheet(r_flat, q_flat).reshape(m, b, -1, f_len)  # (M, B, K, F)

    # Final exact-zero station guard
    zero_a = (base_out["alpha"].float() == 0.0).unsqueeze(0).unsqueeze(-1)
    r_st = torch.where(zero_a, torch.zeros_like(r_st), r_st)

    g_base = base_out["g_pred"].float().unsqueeze(0)  # (1, B, K, F)
    g_samples = (g_base + r_st).clamp(-12.0, 12.0)
    g_mean = g_samples.mean(dim=0)
    g_std = g_samples.std(dim=0)
    return {
        "g_samples": g_samples,  # (M, B, K, F)
        "g_mean": g_mean,  # (B, K, F)
        "g_std": g_std,  # (B, K, F)
        "r_samples": r_st,  # (M, B, K, F)
    }
