"""Physics-aligned spectral readout heads for SeisOperatorV3.

Eliminates the fixed-frequency sqrt(f)-weighted linear POD readout and its
baked-in non-zero ``pod_mean`` (-0.28 at 10 Hz).

Provides three zero-initialized, gate-anchored readouts (all returning bit-exact
g == 0.0 whenever ``alpha == 0.0``):
- ``DimensionlessSpectralHead``: amplitude residual on dimensionless f/f0(x) (Ablation A1).
- ``FrequencyWarpedReadout``: monotone smooth frequency warp phi_x(f) + dimensionless
  amplitude residual (Option D1, shifted-manifold inspired, arXiv:2407.18419v3).
- ``ComplexScatteredReadout``: complex scattered transfer function dH(x, omega) in C
  added linearly to exact complex 1D Rayleigh outcrop H_1D (Option D2, arXiv:2405.01272v3).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint


def interp_1d_curves(curves: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Differentiable linear interpolation of ``curves (B, K, F)`` at float indices ``pos (B, K, F)``.

    Indices are clamped to ``[0, F - 1]`` (boundary value extends smoothly).
    Evaluated in float32 for exact alignment.
    """
    with torch.autocast(device_type=curves.device.type, enabled=False):
        c32 = curves.float()
        f_len = c32.shape[-1]
        p = pos.float().clamp(0.0, float(f_len - 1))
        i0 = p.floor().long()
        i1 = (i0 + 1).clamp(max=f_len - 1)
        t = p - i0.to(dtype=torch.float32)
        v0 = torch.gather(c32, -1, i0)
        v1 = torch.gather(c32, -1, i1)
        return v0 * (1.0 - t) + v1 * t


class ChannelRMSNorm1d(nn.Module):
    """Per-frequency-bin channel RMSNorm over ``dim=1`` (zero cross-frequency coupling).

    Unlike ``GroupNorm`` (which normalizes across all ``F`` frequency bins and
    therefore couples the quiet 0.1-0.4 Hz quasi-static tail to high-frequency
    1-10 Hz resonance peaks), normalizing only across channels at each frequency
    bin ``f`` keeps frequency bands decoupled.
    """

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(1, channels, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=1, keepdim=True) + self.eps)
        return (x.float() * rms).to(dtype=x.dtype) * self.weight + self.bias


def quasistatic_low_gate(
    freq_hz: torch.Tensor,
    f0_eff_hz: torch.Tensor,
    low_cut_ratio: float = 0.22,
) -> torch.Tensor:
    """Elastodynamic quasi-static low-frequency asymptote ``gamma_low(x, f) in (0, 1]``.

    As ``f / f0_eff(x) -> 0`` (wavelength >> basin depth), ``g(x, f) = O((f / f0)^2) -> 0``.
    Returns shape ``(B, K, F)``.
    """
    f_cut = (float(low_cut_ratio) * f0_eff_hz.float().clamp_min(0.05)).unsqueeze(-1)  # (B, K, 1)
    ratio2 = (freq_hz.float().view(1, 1, -1) / f_cut).pow(2)
    return ratio2 / (1.0 + ratio2)


class ReflectSpectralMix1d(nn.Module):
    """Non-periodic 1D spectral mixing along frequency via symmetric mirror extension.

    Mirror-extending ``[x, flip(x)]`` eliminates wraparound between 0.1 Hz and 10 Hz
    while allowing global coupling of multi-bounce harmonics across the spectrum.
    Zero-initialized residual keeps epoch-0 behavior identical to zero.
    """

    def __init__(self, channels: int, modes: int = 64):
        super().__init__()
        self.channels = int(channels)
        self.modes = int(modes)
        scale = 1.0 / max(channels, 1)
        self.weight = nn.Parameter(scale * torch.randn(channels, channels, self.modes, dtype=torch.cfloat))
        self.out_proj = nn.Conv1d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        f_len = x.shape[-1]
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            x_ext = torch.cat([xf, torch.flip(xf, dims=(-1,))], dim=-1)
            x_ft = torch.fft.rfft(x_ext, dim=-1, norm="ortho")
            m = min(self.modes, x_ft.shape[-1])
            out_ft = torch.zeros_like(x_ft)
            out_ft[..., :m] = torch.einsum("bcf,dcf->bdf", x_ft[..., :m], self.weight[..., :m])
            mixed = torch.fft.irfft(out_ft, n=2 * f_len, dim=-1, norm="ortho")[..., :f_len]
            out = xf + self.out_proj(F.gelu(mixed))
        return out.to(dtype=in_dtype)


class _DimlessFreqDecoder1D(nn.Module):
    """FiLM-conditioned 1D spectral conv decoder over dimensionless log(f / f0(x)) and linear-f phase.

    Runs over all ``F`` log-spaced bins simultaneously for every station, using
    replicate-padded 1D convolutions (no periodic wraparound between 0.1 Hz and 10 Hz!).
    Final layer is zero-initialized so epoch-0 residual is identically zero.
    """

    _LAT_TAUS_S = (0.10, 0.25, 0.60, 1.50)

    def __init__(
        self,
        latent_dim: int,
        out_channels: int,
        *,
        extra_in_channels: int = 1,
        hidden: int = 48,
        n_harmonics: int = 4,
        n_layers: int = 3,
        per_bin_norm: bool = True,
        linear_phase_bank: bool = False,
        use_spectral_mix: bool = False,
    ):
        super().__init__()
        self.n_harmonics = int(n_harmonics)
        self.linear_phase_bank = bool(linear_phase_bank)
        # Base inputs: [log(f/f0), log(f/1Hz), sin/cos(2^m*pi*log10(f/f0))]
        n_fourier = 2 * self.n_harmonics
        n_scalar = 2
        if self.linear_phase_bank:
            # Add linear f/10Hz + 4 column-travel-time harmonics (sin/cos) + 4 lateral-transit harmonics (sin/cos)
            n_scalar += 1
            n_fourier += 2 * (4 + len(self._LAT_TAUS_S))
        self.n_fourier = n_fourier
        in_ch = n_scalar + n_fourier + int(extra_in_channels)
        self.in_proj = nn.Conv1d(in_ch, hidden, kernel_size=1)
        if self.linear_phase_bank:
            # Learnable input-dependent amplitude envelope over the multiscale Fourier bank (arXiv:2512.18586v2).
            self.fourier_gate = nn.Sequential(
                nn.Linear(latent_dim, n_fourier),
                nn.Tanh(),
            )
            nn.init.zeros_(self.fourier_gate[0].weight)
            nn.init.zeros_(self.fourier_gate[0].bias)
        else:
            self.fourier_gate = None
        self.film = nn.Sequential(
            nn.Linear(latent_dim, hidden * 2),
            nn.GELU(),
            nn.Linear(hidden * 2, 2 * hidden * n_layers),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Conv1d(
                    hidden,
                    hidden,
                    kernel_size=5,
                    padding=2 * (2**i),
                    dilation=2**i,
                    padding_mode="replicate",
                )
                for i in range(n_layers)
            ]
        )
        self.norms = nn.ModuleList(
            [ChannelRMSNorm1d(hidden) if per_bin_norm else nn.GroupNorm(4, hidden) for _ in range(n_layers)]
        )
        self.spec_mix = ReflectSpectralMix1d(hidden, modes=64) if use_spectral_mix else None
        self.out_proj = nn.Conv1d(hidden, out_channels, kernel_size=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _freq_features(
        self,
        latent: torch.Tensor,
        f0_hz: torch.Tensor,
        freq_hz: torch.Tensor,
        extra: torch.Tensor,
    ) -> torch.Tensor:
        """Build ``(B*K, in_ch, F)`` dimensionless + linear-phase frequency features."""
        b, k = f0_hz.shape
        f_len = freq_hz.shape[0]
        f32 = freq_hz.float().clamp_min(1e-6)  # (F,)
        log_f = torch.log(f32)
        f0_clamped = f0_hz.float().clamp_min(1e-3)
        log_f0 = torch.log(f0_clamped)  # (B, K)
        # Dimensionless log-frequency: 0 at f = f0(x), log(3) at 3*f0(x), etc.
        log_ft = log_f.view(1, 1, f_len) - log_f0.unsqueeze(-1)  # (B, K, F)
        log_fa = log_f.view(1, 1, f_len).expand(b, k, f_len)

        scalars = [log_ft, log_fa]
        fourier: list[torch.Tensor] = []
        for m in range(self.n_harmonics):
            omega = float(2**m) * math.pi * log_ft / math.log(10.0)
            fourier.append(torch.sin(omega))
            fourier.append(torch.cos(omega))

        if self.linear_phase_bank:
            f_lin = f32.view(1, 1, f_len).expand(b, k, f_len)
            scalars.append(f_lin / 10.0)
            # Column quarter-wave travel time tau_soil = 1 / (4 * f0) -> linear-f interference harmonics!
            tau_col = (0.25 / f0_clamped).unsqueeze(-1)  # (B, K, 1)
            for m in range(4):
                phi = 2.0 * math.pi * float(2**m) * f_lin * tau_col
                fourier.append(torch.sin(phi))
                fourier.append(torch.cos(phi))
            # Multi-scale lateral basin transit-time harmonics (linear in f).
            for tau_lat in self._LAT_TAUS_S:
                phi = 2.0 * math.pi * float(tau_lat) * f_lin
                fourier.append(torch.sin(phi))
                fourier.append(torch.cos(phi))

        fourier_t = torch.stack(fourier, dim=2)  # (B, K, n_fourier, F)
        if self.fourier_gate is not None:
            gate = 1.0 + 0.75 * self.fourier_gate(latent.float()).unsqueeze(-1)  # (B, K, n_fourier, 1)
            fourier_t = fourier_t * gate
        scalar_t = torch.stack(scalars, dim=2)  # (B, K, n_scalar, F)
        full = torch.cat([scalar_t, fourier_t, extra.float()], dim=2)
        return full.reshape(b * k, -1, f_len)

    def _decode_chunk(
        self,
        latent_c: torch.Tensor,
        f0_c: torch.Tensor,
        freq_hz: torch.Tensor,
        extra_c: torch.Tensor,
    ) -> torch.Tensor:
        bk = latent_c.shape[0]
        x = self._freq_features(latent_c.unsqueeze(0), f0_c.unsqueeze(0), freq_hz, extra_c.unsqueeze(0))
        h = F.gelu(self.in_proj(x))
        gb_all = self.film(latent_c.float()).reshape(bk, len(self.blocks), 2, -1)
        mid_idx = len(self.blocks) // 2
        for idx, (conv, norm) in enumerate(zip(self.blocks, self.norms)):
            gamma = gb_all[:, idx, 0, :].unsqueeze(-1)
            beta = gb_all[:, idx, 1, :].unsqueeze(-1)
            u = F.gelu(norm(h)) * (1.0 + 0.5 * torch.tanh(gamma)) + beta
            h = h + conv(u)
            if self.spec_mix is not None and idx == mid_idx:
                h = self.spec_mix(h)
        return self.out_proj(F.gelu(h))

    def forward(
        self,
        latent: torch.Tensor,
        f0_hz: torch.Tensor,
        freq_hz: torch.Tensor,
        extra: torch.Tensor,
    ) -> torch.Tensor:
        """Return ``(B, K, out_channels, F)``."""
        b, k, c_lat = latent.shape
        bk = b * k
        chunk = 128
        if bk <= chunk and not (self.training and torch.is_grad_enabled() and bk > 64):
            out = self._decode_chunk(
                latent.reshape(bk, c_lat),
                f0_hz.reshape(bk),
                freq_hz,
                extra.reshape(bk, extra.shape[2], extra.shape[3]),
            )
            return out.reshape(b, k, -1, freq_hz.shape[0])

        lat_f = latent.reshape(bk, c_lat)
        f0_f = f0_hz.reshape(bk)
        ext_f = extra.reshape(bk, extra.shape[2], extra.shape[3])
        pieces = []
        for s in range(0, bk, chunk):
            e = min(s + chunk, bk)
            if self.training and torch.is_grad_enabled():
                pieces.append(
                    _grad_checkpoint(self._decode_chunk, lat_f[s:e], f0_f[s:e], freq_hz, ext_f[s:e], use_reentrant=False)
                )
            else:
                pieces.append(self._decode_chunk(lat_f[s:e], f0_f[s:e], freq_hz, ext_f[s:e]))
        return torch.cat(pieces, dim=0).reshape(b, k, -1, freq_hz.shape[0])


class DimensionlessSpectralHead(nn.Module):
    """Gate-anchored dimensionless-f/f0 amplitude residual readout (Ablation A1).

    Outputs ``g = alpha * delta_a(h(x), f/f0(x), f)``.
    """

    def __init__(
        self,
        latent_dim: int,
        *,
        hidden: int = 48,
        log_clamp: float = 12.0,
        per_bin_norm: bool = True,
        use_low_freq_gate: bool = True,
        low_cut_ratio: float = 0.22,
    ):
        super().__init__()
        self.log_clamp = float(log_clamp)
        self.use_low_freq_gate = bool(use_low_freq_gate)
        self.low_cut_ratio = float(low_cut_ratio)
        self.decoder = _DimlessFreqDecoder1D(
            latent_dim, out_channels=1, extra_in_channels=1, hidden=hidden, per_bin_norm=per_bin_norm,
        )

    def forward(
        self,
        latent: torch.Tensor,
        alpha: torch.Tensor,
        f0_hz: torch.Tensor,
        prior_log_tf: torch.Tensor,
        freq_hz: torch.Tensor,
        *,
        f0_eff_hz: torch.Tensor | None = None,
        **_kwargs,
    ) -> dict[str, torch.Tensor]:
        with torch.autocast(device_type=latent.device.type, enabled=False):
            extra = prior_log_tf.float().unsqueeze(2)
            raw = self.decoder(latent, f0_hz, freq_hz, extra).squeeze(2)  # (B, K, F)
            eff_alpha = alpha.float()
            if self.use_low_freq_gate:
                f0_ref = f0_hz if f0_eff_hz is None else f0_eff_hz
                eff_alpha = eff_alpha * quasistatic_low_gate(freq_hz, f0_ref, self.low_cut_ratio)
            g_pred = (eff_alpha * raw).clamp(-self.log_clamp, self.log_clamp)
            log_tf_pred = (prior_log_tf.float() + g_pred).clamp(-20.0, 20.0)
            return {
                "g_pred": g_pred,
                "log_tf_pred": log_tf_pred,
                "warp_delta": torch.zeros_like(g_pred),
            }


class FrequencyWarpedReadout(nn.Module):
    """Shifted-manifold frequency-warped + dimensionless amplitude readout (Option D1).

    Decomposes 2D site response into:
    1. A strictly monotone smooth log-frequency diffeomorphism ``phi_x(f)`` applied
       to the exact 1D Rayleigh outcrop curve (handling Bard & Bouchon basin
       stiffening without razor-sharp +/-0.8 antisymmetric dipoles), and
    2. A smooth dimensionless-frequency amplitude modulation ``delta_a(x, f/f0(x))``.

    Both warp and amplitude modulation are multiplied by ``alpha(x)`` (and optional
    quasi-static low-frequency asymptote ``gamma_low(x, f)``) and zero-initialized,
    guaranteeing ``phi_x(f) == f`` and ``g_pred == 0.0`` identically on any 1D
    medium, outcropping bedrock flank, or at epoch 0.
    """

    def __init__(
        self,
        latent_dim: int,
        *,
        n_knots: int = 16,
        max_shift_norm: float = 0.15,
        max_slope_mod: float = 0.45,
        hidden: int = 48,
        log_clamp: float = 12.0,
        per_bin_norm: bool = True,
        pin_boundaries: bool = True,
        pin_low_only: bool = False,
        use_low_freq_gate: bool = True,
        low_cut_ratio: float = 0.22,
        v3_2: bool = False,
    ):
        super().__init__()
        self.n_knots = int(n_knots)
        self.max_shift_norm = float(max_shift_norm)
        self.max_slope_mod = float(max_slope_mod)
        self.log_clamp = float(log_clamp)
        self.pin_boundaries = bool(pin_boundaries)
        self.pin_low_only = bool(pin_low_only or v3_2)
        self.use_low_freq_gate = bool(use_low_freq_gate)
        self.low_cut_ratio = float(low_cut_ratio)
        self.v3_2 = bool(v3_2)

        # Predicts 1 global log-f shift + n_knots local slope modulations.
        self.warp_net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, 1 + self.n_knots),
        )
        nn.init.zeros_(self.warp_net[-1].weight)
        nn.init.zeros_(self.warp_net[-1].bias)

        dec_hidden = max(int(hidden), 96) if self.v3_2 else int(hidden)
        self.amp_decoder = _DimlessFreqDecoder1D(
            latent_dim,
            out_channels=1,
            extra_in_channels=2,  # warped_prior + raw_prior
            hidden=dec_hidden,
            n_harmonics=7 if self.v3_2 else 4,
            n_layers=5 if self.v3_2 else 3,
            per_bin_norm=per_bin_norm,
            linear_phase_bank=self.v3_2,
            use_spectral_mix=self.v3_2,
        )

    def compute_warp(
        self,
        latent: torch.Tensor,
        alpha: torch.Tensor,
        n_freq: int,
        *,
        low_gate: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(warped_u (B, K, F), delta_u (B, K, F))`` on normalized ``u in [0, 1]``.

        Guaranteed:
            - ``d(warped_u)/du > 0`` (strictly monotone).
            - ``delta_u == 0.0`` identically when ``alpha == 0.0``.
        """
        b, k, _ = latent.shape
        raw = self.warp_net(latent.float())  # (B, K, 1 + M)
        shift0 = self.max_shift_norm * torch.tanh(raw[..., :1])  # (B, K, 1)
        slope_knots = self.max_slope_mod * torch.tanh(raw[..., 1:])  # (B, K, M)
        # Upsample slope modulation smoothly onto the F log-spaced bins.
        slope = F.interpolate(
            slope_knots.reshape(b * k, 1, self.n_knots),
            size=n_freq,
            mode="linear",
            align_corners=True,
        ).reshape(b, k, n_freq)
        du = 1.0 / max(n_freq - 1, 1)
        u = torch.linspace(0.0, 1.0, n_freq, device=latent.device, dtype=torch.float32).view(1, 1, n_freq)
        if self.pin_low_only:
            # One-sided low-frequency pin: zero at quasi-static u=0, free at high-f u=1 (10 Hz)!
            # Keep d(warped_u)/du > 0 by bounding |d(raw_delta)/du| < 0.75.
            pin_env = low_gate if low_gate is not None else torch.clamp(u / 0.15, 0.0, 1.0)
            integral = torch.cumsum(slope, dim=-1) * du
            integral = integral - integral[..., :1]
            raw_delta = pin_env * (shift0 + 0.5 * integral)
            delta_u = alpha.float() * raw_delta
        elif self.pin_boundaries:
            # Legacy v3.1 two-sided boundary-pinned warp (pins u=1 to 0).
            slope_zm = slope - slope.mean(dim=-1, keepdim=True)
            integral = torch.cumsum(slope_zm, dim=-1) * du
            integral = integral - integral[..., :1] - u * (integral[..., -1:] - integral[..., :1])
            pin_env = 4.0 * u * (1.0 - u)
            raw_delta = shift0 * pin_env + 0.5 * integral
            if low_gate is not None:
                raw_delta = raw_delta * (0.25 + 0.75 * low_gate)
            delta_u = alpha.float() * raw_delta
        else:
            integral = torch.cumsum(slope, dim=-1) * du
            integral = integral - integral.mean(dim=-1, keepdim=True)
            delta_u = alpha.float() * (shift0 + integral)
        warped_u = u + delta_u
        return warped_u, delta_u

    def forward(
        self,
        latent: torch.Tensor,
        alpha: torch.Tensor,
        f0_hz: torch.Tensor,
        prior_log_tf: torch.Tensor,
        freq_hz: torch.Tensor,
        *,
        f0_eff_hz: torch.Tensor | None = None,
        **_kwargs,
    ) -> dict[str, torch.Tensor]:
        with torch.autocast(device_type=latent.device.type, enabled=False):
            n_freq = freq_hz.shape[0]
            prior32 = prior_log_tf.float()
            low_gate = None
            if self.use_low_freq_gate:
                f0_ref = f0_hz if f0_eff_hz is None else f0_eff_hz
                low_gate = quasistatic_low_gate(freq_hz, f0_ref, self.low_cut_ratio)
            warped_u, delta_u = self.compute_warp(latent, alpha, n_freq, low_gate=low_gate)
            # Compute index directly from exact integer grid so delta_u == 0 -> bit-exact identity!
            idx_base = torch.arange(n_freq, device=latent.device, dtype=torch.float32).view(1, 1, n_freq)
            pos = idx_base + delta_u * float(n_freq - 1)
            warped_prior = interp_1d_curves(prior32, pos)

            extra = torch.stack([warped_prior, prior32], dim=2)  # (B, K, 2, F)
            delta_a = self.amp_decoder(latent, f0_hz, freq_hz, extra).squeeze(2)
            eff_alpha = alpha.float() if low_gate is None else (alpha.float() * low_gate)
            log_tf_pred = (warped_prior + eff_alpha * delta_a).clamp(-20.0, 20.0)
            g_pred = (log_tf_pred - prior32).clamp(-self.log_clamp, self.log_clamp)
            # Re-sync log_tf_pred with clamped g_pred so log_tf == prior + g exactly.
            log_tf_pred = prior32 + g_pred
            return {
                "g_pred": g_pred,
                "log_tf_pred": log_tf_pred,
                "warped_prior": warped_prior,
                "warped_u": warped_u,
                "warp_delta": delta_u,
            }


class ComplexScatteredReadout(nn.Module):
    """Complex scattered transfer function readout (Option D2, arXiv:2405.01272v3).

    Predicts complex scattered wavefield ``Delta_H(x, omega) in C`` on
    dimensionless ``f / f0(x)`` and adds it linearly to the exact complex 1D
    Rayleigh outcrop ``H_1D(x, omega)``:
        ``H_2D_hat = H_1D + alpha(x) * Delta_H(x, omega)``
    Preserves linear wave superposition and eliminates log-notch singularities.
    """

    def __init__(
        self,
        latent_dim: int,
        *,
        hidden: int = 48,
        log_clamp: float = 12.0,
        amp_floor: float = 1e-6,
        per_bin_norm: bool = True,
        use_low_freq_gate: bool = True,
        low_cut_ratio: float = 0.22,
    ):
        super().__init__()
        self.log_clamp = float(log_clamp)
        self.amp_floor = float(amp_floor)
        self.use_low_freq_gate = bool(use_low_freq_gate)
        self.low_cut_ratio = float(low_cut_ratio)
        # Extra channels: Re(H_1D), Im(H_1D), log|H_1D|
        self.decoder = _DimlessFreqDecoder1D(
            latent_dim, out_channels=2, extra_in_channels=3, hidden=hidden, per_bin_norm=per_bin_norm,
        )

    def forward(
        self,
        latent: torch.Tensor,
        alpha: torch.Tensor,
        f0_hz: torch.Tensor,
        prior_log_tf: torch.Tensor,
        freq_hz: torch.Tensor,
        *,
        prior_complex: torch.Tensor | None = None,
        f0_eff_hz: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if prior_complex is None:
            raise ValueError("ComplexScatteredReadout requires prior_complex (B, K, F, 2)")
        with torch.autocast(device_type=latent.device.type, enabled=False):
            p_c = prior_complex.float()  # (B, K, F, 2)
            p_re = p_c[..., 0]
            p_im = p_c[..., 1]
            p_amp = torch.sqrt((p_re * p_re + p_im * p_im).clamp_min(self.amp_floor**2))
            p_log = torch.log(p_amp)

            extra = torch.stack([p_re, p_im, p_log], dim=2)  # (B, K, 3, F)
            raw_dh = self.decoder(latent, f0_hz, freq_hz, extra)  # (B, K, 2, F)
            eff_alpha = alpha.float()
            if self.use_low_freq_gate:
                f0_ref = f0_hz if f0_eff_hz is None else f0_eff_hz
                eff_alpha = eff_alpha * quasistatic_low_gate(freq_hz, f0_ref, self.low_cut_ratio)
            dh_re = eff_alpha * raw_dh[:, :, 0, :]
            dh_im = eff_alpha * raw_dh[:, :, 1, :]
            h_re = p_re + dh_re
            h_im = p_im + dh_im
            pred_complex = torch.stack([h_re, h_im], dim=-1)  # (B, K, F, 2)
            pred_amp = torch.sqrt((h_re * h_re + h_im * h_im).clamp_min(self.amp_floor**2))
            log_tf_pred = torch.log(pred_amp)
            g_pred = (log_tf_pred - p_log).clamp(-self.log_clamp, self.log_clamp)
            # Keep exact identity g == 0 when alpha == 0 (avoid float rounding in log(sqrt(re^2+im^2))-log(amp)).
            zero_gate = alpha.float() == 0.0
            g_pred = torch.where(zero_gate, torch.zeros_like(g_pred), g_pred)
            log_tf_pred = torch.where(zero_gate, prior_log_tf.float(), p_log + g_pred)
            return {
                "g_pred": g_pred,
                "log_tf_pred": log_tf_pred,
                "complex_pred": pred_complex,
                "warp_delta": torch.zeros_like(g_pred),
            }
