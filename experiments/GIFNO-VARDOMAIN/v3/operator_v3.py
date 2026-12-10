"""Unified SeisOperatorV3 model wiring invariants, 2D CNO backbone, and spectral heads.

Drop-in compatible with the existing ``encoding="metric"`` 11-channel tensor
produced by ``encoding.py`` and ``data.py`` — while strictly ignoring ``CH_X``
and global ``CH_LOG_LX`` — and also directly callable from raw ``(vs, zeta)``
fields of arbitrary width.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from .cno_operator import SeisCNO2D
from .cno_operator_v4 import SeisCNO2Dv4
from .joint_xf_head import JointXFSurfaceWaveHead
from .physics_invariants import (
    LateralHeterogeneityGate,
    LocalContextStats,
    ODD_PARITY_CHANNELS,
    PHYS_CHANNELS,
    ParityEquivariantWrapper,
    TravelTimeCoords,
    VS_REF_MPS,
    ZETA_REF,
    replicate_box_mean_1d,
    resolved_frequency_hz,
)
from .spectral_heads import (
    ComplexScatteredReadout,
    DimensionlessSpectralHead,
    FrequencyWarpedReadout,
)

# Metric canvas channel indices in encoding.py (read-only subset; CH_X and CH_LOG_LX ignored).
_ENC_LOG_VS = 0
_ENC_LOG_ZETA = 1
_ENC_ROW_MASK = 2
_ENC_LOG_F1 = 9
_ENC_LOG_F2 = 10


def sample_1d_grid(field: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """Float32 linear sample of ``field (B, C, W)`` at float columns ``query (B, K)`` -> ``(B, K, C)``."""
    with torch.autocast(device_type=field.device.type, enabled=False):
        f32 = field.float()
        q32 = query.float()
        width = f32.shape[-1]
        q = q32.clamp(0.0, float(width - 1))
        q0 = q.floor().long()
        q1 = (q0 + 1).clamp(max=width - 1)
        t = (q - q0.to(dtype=torch.float32)).unsqueeze(-1)
        b, c, _ = f32.shape
        k = q.shape[1]
        v0 = torch.gather(f32, 2, q0[:, None, :].expand(b, c, k)).transpose(1, 2)
        v1 = torch.gather(f32, 2, q1[:, None, :].expand(b, c, k)).transpose(1, 2)
        return v0 * (1.0 - t) + v1 * t


class SeisOperatorV3(nn.Module):
    """Physics-consistent 2D elastodynamic site-response operator.

    Combines:
    1. ``TravelTimeCoords`` + ``LocalContextStats`` (translation-invariant, no CH_X / global W).
    2. ``LateralHeterogeneityGate`` (bit-exact 0.0 on 1D columns and distant rock flanks).
    3. ``ParityEquivariantWrapper(SeisCNO2D)`` (full 2D non-periodic CNO + exact Z2 mirror symmetry).
    4. Zero-initialized spectral head: ``warped`` (D1), ``complex`` (D2), or ``simple_dimless`` (A1).
    """

    def __init__(
        self,
        *,
        readout: str = "warped",
        base_channels: int = 32,
        n_scatter_steps: int = 2,
        use_reflect_spectral: bool = False,
        parity_equivariant: bool = True,
        head_hidden: int = 48,
        dx_m: float = 1.0,
        dz_m: float = 1.0,
        gate_radii_m: tuple[int, ...] = (50, 200, 600, 1200),
        v3_1: bool = True,
        arch_version: str | None = None,
        xf_hidden: int = 64,
        f_coarse: int = 192,
        use_rayleigh_anchors: bool = True,
        band_split_mode: str = "none",
        coarse_contrast_radius_m: float = 500.0,
        alpha_mask_attn: bool = False,
        min_decay_per_cell: float = 0.0,
        ablate_channels: Sequence[int] = (),
    ):
        super().__init__()
        if readout not in ("warped", "complex", "simple_dimless"):
            raise ValueError(f"readout must be 'warped', 'complex', or 'simple_dimless', got {readout!r}")
        if arch_version is None:
            arch_version = "v3_1" if bool(v3_1) else "v3_0"
        if arch_version not in ("v3_0", "v3_1", "v3_2", "v4"):
            raise ValueError(f"arch_version must be 'v3_0', 'v3_1', 'v3_2', or 'v4', got {arch_version!r}")
        self.arch_version = str(arch_version)
        self.readout_kind = readout
        self.parity_equivariant = bool(parity_equivariant)
        self.dx_m = float(dx_m)
        self.dz_m = float(dz_m)
        self.v3_1 = self.arch_version != "v3_0"
        self.v3_2 = self.arch_version in ("v3_2", "v4")
        self.is_v4 = self.arch_version == "v4"
        self.use_rayleigh_anchors = bool(use_rayleigh_anchors)
        self.band_split_mode = str(band_split_mode)
        self.coarse_contrast_radius_m = float(coarse_contrast_radius_m)
        self.alpha_mask_attn = bool(alpha_mask_attn)
        self.min_decay_per_cell = float(min_decay_per_cell)
        ablate_tuple = tuple(sorted({int(c) for c in ablate_channels}))
        for ch in ablate_tuple:
            if not (0 <= ch < PHYS_CHANNELS):
                raise ValueError(f"ablate_channels index {ch} out of range [0, {PHYS_CHANNELS})")
        self.ablate_channels = ablate_tuple
        mask = torch.ones((1, PHYS_CHANNELS, 1, 1), dtype=torch.float32)
        for ch in ablate_tuple:
            mask[:, ch] = 0.0
        self.register_buffer("encoder_channel_mask", mask, persistent=False)

        self.coords = TravelTimeCoords(
            dz_m=dz_m, dx_m=dx_m, continuous_h0=self.v3_1, use_rayleigh_anchors=self.use_rayleigh_anchors,
        )
        self.local_ctx = LocalContextStats(dx_m=dx_m, include_curvature=self.v3_1)
        self.gate = LateralHeterogeneityGate(
            radii_m=gate_radii_m, dx_m=dx_m, use_soil_compliance_gate=self.v3_1,
        )

        if self.is_v4:
            core: nn.Module = SeisCNO2Dv4(
                in_channels=PHYS_CHANNELS,
                cond_dim=self.local_ctx.out_dim,
                base_channels=base_channels,
                n_scatter_steps=n_scatter_steps,
                dx_m=dx_m,
                surface_coupling=True,
                coarse_contrast_radius_m=self.coarse_contrast_radius_m,
            )
        else:
            core = SeisCNO2D(
                in_channels=PHYS_CHANNELS,
                cond_dim=self.local_ctx.out_dim,
                base_channels=base_channels,
                n_scatter_steps=n_scatter_steps,
                use_reflect_spectral=use_reflect_spectral,
                dx_m=dx_m,
                surface_coupling=self.v3_1,
            )
        self.core = core
        self.encoder: nn.Module = (
            ParityEquivariantWrapper(core, odd_channels=ODD_PARITY_CHANNELS, checkpoint_train=self.v3_2)
            if self.parity_equivariant
            else core
        )
        latent_dim = core.out_dim
        if self.is_v4 and readout == "warped":
            self.head: nn.Module = JointXFSurfaceWaveHead(
                latent_dim,
                stride_x_m=5,
                f_coarse=int(f_coarse),
                xf_hidden=int(xf_hidden),
                head_hidden=max(int(head_hidden), 96),
                parity_equivariant=self.parity_equivariant,
                band_split_mode=self.band_split_mode,
                alpha_mask_attn=self.alpha_mask_attn,
                min_decay_per_cell=self.min_decay_per_cell,
            )
        elif readout == "warped":
            self.head = FrequencyWarpedReadout(
                latent_dim,
                hidden=head_hidden,
                per_bin_norm=self.v3_1,
                pin_boundaries=self.v3_1 and not self.v3_2,
                pin_low_only=self.v3_2,
                use_low_freq_gate=self.v3_1,
                v3_2=self.v3_2,
            )
        elif readout == "complex":
            self.head = ComplexScatteredReadout(
                latent_dim,
                hidden=head_hidden,
                per_bin_norm=self.v3_1,
                use_low_freq_gate=self.v3_1,
            )
        else:
            self.head = DimensionlessSpectralHead(
                latent_dim,
                hidden=head_hidden,
                per_bin_norm=self.v3_1,
                use_low_freq_gate=self.v3_1,
            )

    def set_scatter_steps(self, n_steps: int) -> None:
        """Dynamically adjust SC-NO unroll depth (Train-and-Unroll curriculum)."""
        if hasattr(self.core, "set_scatter_steps"):
            self.core.set_scatter_steps(n_steps)

    def unpack_canvas(
        self,
        x_canvas: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract ``(log_vs, log_zeta, row_mask, log_f1, log_f2)`` from a metric canvas."""
        log_vs = x_canvas[:, _ENC_LOG_VS]
        log_zeta = x_canvas[:, _ENC_LOG_ZETA]
        row_mask = x_canvas[:, _ENC_ROW_MASK]
        log_f1 = x_canvas[:, _ENC_LOG_F1, 0, 0]
        log_f2 = x_canvas[:, _ENC_LOG_F2, 0, 0]
        return log_vs, log_zeta, row_mask, log_f1, log_f2

    def encode_fields(
        self,
        log_vs: torch.Tensor,
        log_zeta: torch.Tensor,
        row_mask: torch.Tensor,
        log_f1: torch.Tensor,
        log_f2: torch.Tensor,
        *,
        dx_m: float | None = None,
        dz_m: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode 2D fields -> ``(latent_grid (B, C, W), alpha_grid (B, 1, W), f0_grid (B, W), f_res_grid (B, W))``."""
        dx = self.dx_m if dx_m is None else float(dx_m)
        dz = self.dz_m if dz_m is None else float(dz_m)
        feats, f0_grid, tau_soil_raw = self.coords(log_vs, log_zeta, row_mask, log_f1, log_f2, dz_m=dz, dx_m=dx)
        cond = self.local_ctx(feats, dx_m=dx)
        alpha_grid = self.gate(log_vs, log_zeta, row_mask, tau_soil_raw=tau_soil_raw, dx_m=dx)  # (B, 1, W)
        feats_enc = feats * self.encoder_channel_mask.to(dtype=feats.dtype, device=feats.device)
        latent_grid = self.encoder(feats_enc, cond)  # (B, C, W)
        vs = VS_REF_MPS * torch.exp(log_vs.float().clamp(-6.0, 6.0))
        f_res_grid = resolved_frequency_hz(vs, row_mask, dx_m=dx)  # (B, W)
        return latent_grid, alpha_grid, f0_grid, f_res_grid

    def forward_fields(
        self,
        log_vs: torch.Tensor,
        log_zeta: torch.Tensor,
        row_mask: torch.Tensor,
        log_f1: torch.Tensor,
        log_f2: torch.Tensor,
        query: torch.Tensor,
        prior_log_tf: torch.Tensor,
        freq_hz: torch.Tensor,
        *,
        prior_complex: torch.Tensor | None = None,
        dx_m: float | None = None,
        dz_m: float | None = None,
    ) -> dict[str, torch.Tensor]:
        dx = self.dx_m if dx_m is None else float(dx_m)
        latent_grid, alpha_grid, f0_grid, f_res_grid = self.encode_fields(
            log_vs, log_zeta, row_mask, log_f1, log_f2, dx_m=dx_m, dz_m=dz_m,
        )
        if query.ndim == 1:
            query = query.unsqueeze(0)
        station_latent = sample_1d_grid(latent_grid, query)  # (B, K, C)
        station_alpha = sample_1d_grid(alpha_grid, query)  # (B, K, 1)
        station_f0 = sample_1d_grid(f0_grid.unsqueeze(1), query).squeeze(-1)  # (B, K)
        station_f_res = sample_1d_grid(f_res_grid.unsqueeze(1), query).squeeze(-1)  # (B, K)

        # Basin-effective fundamental frequency f0_eff(x) = min(f0(x), exp(box_mean(log f0, r_basin)))
        # so shallow edge columns next to a deep basin transmit the deep basin's f0 mode.
        r_basin = max(1, int(round(self.coarse_contrast_radius_m / dx)))
        log_f0_local = replicate_box_mean_1d(torch.log(f0_grid.float().clamp_min(0.05)), r_basin)
        f0_eff_grid = torch.minimum(f0_grid.float(), torch.exp(log_f0_local))
        station_f0_eff = sample_1d_grid(f0_eff_grid.unsqueeze(1), query).squeeze(-1)

        head_kwargs = dict(
            prior_complex=prior_complex,
            f0_eff_hz=station_f0_eff,
        )
        if self.is_v4 and self.readout_kind == "warped":
            head_kwargs.update(
                latent_grid=latent_grid,
                alpha_grid=alpha_grid,
                f0_grid=f0_grid,
                query=query,
            )
        out = self.head(
            station_latent,
            station_alpha,
            station_f0,
            prior_log_tf,
            freq_hz,
            **head_kwargs,
        )
        out["alpha"] = station_alpha.squeeze(-1)
        out["f0_hz"] = station_f0
        out["f0_eff_hz"] = station_f0_eff
        out["f_res_hz"] = station_f_res
        out["latent_grid"] = latent_grid
        out["alpha_grid"] = alpha_grid
        out["f0_grid"] = f0_grid
        out["f0_eff_grid"] = f0_eff_grid
        return out

    def forward(
        self,
        x_canvas: torch.Tensor,
        query: torch.Tensor,
        prior_log_tf: torch.Tensor,
        freq_hz: torch.Tensor,
        *,
        prior_complex: torch.Tensor | None = None,
        dx_m: float | None = None,
        dz_m: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass from an ``encoding='metric'`` canvas ``(B, C, H, W)``."""
        log_vs, log_zeta, row_mask, log_f1, log_f2 = self.unpack_canvas(x_canvas)
        return self.forward_fields(
            log_vs,
            log_zeta,
            row_mask,
            log_f1,
            log_f2,
            query,
            prior_log_tf,
            freq_hz,
            prior_complex=prior_complex,
            dx_m=dx_m,
            dz_m=dz_m,
        )


def fields_from_raw(
    vs: torch.Tensor,
    zeta: torch.Tensor,
    row_mask: torch.Tensor,
    f1_hz: torch.Tensor,
    f2_hz: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert raw physical ``(vs, zeta, row_mask, f1_hz, f2_hz)`` to normalized inputs."""
    log_vs = torch.log(vs.float().clamp_min(1.0) / VS_REF_MPS)
    log_zeta = torch.log(zeta.float().clamp_min(1e-6) / ZETA_REF)
    log_f1 = torch.log(f1_hz.float().clamp_min(1e-6))
    log_f2 = torch.log(f2_hz.float().clamp_min(1e-6))
    return log_vs, log_zeta, row_mask.float(), log_f1, log_f2
