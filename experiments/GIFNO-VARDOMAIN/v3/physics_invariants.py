"""Exact physical invariants for the v3 2D site-response operator.

Provides:
- ``LateralHeterogeneityGate``: multi-scale symmetric total-variation gate
  that returns bit-exact 0.0 on any 1D stratified medium (homogeneous half-space,
  cov0 repeated column, or distant rock flank).
- ``TravelTimeCoords``: translation-invariant 2D physical + vertical travel-time
  coordinates (no absolute x, no global window width), preserving signed lateral
  velocity gradient for dip polarity.
- ``LocalContextStats``: strictly local multi-scale box statistics (replaces
  global ``SiteFiLM``).
- ``ParityEquivariantWrapper``: exact Z2 horizontal reflection equivariance via
  Reynolds symmetrization with odd-parity sign flip.
- ``resolved_frequency_mask``: per-station FE resolution cutoff f <= Vs_min / (ppw * dx).
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

VS_REF_MPS = 400.0
ZETA_REF = 0.02
DEPTH_REF_M = 256.0
TAU_REF_S = 0.5
F0_REF_HZ = 1.0
F_REF_HZ = 1.0

# Channel layout emitted by TravelTimeCoords.
CH_LOG_VS = 0
CH_LOG_ZETA = 1
CH_ROW_MASK = 2
CH_Z_NORM = 3
CH_TTS_NORM = 4
CH_TTS_FRAC = 5
# Backward-compatible aliases for legacy checkpoints/scripts:
CH_TAU_NORM = CH_TTS_NORM
CH_TAU_FRAC = CH_TTS_FRAC
CH_DZ_LOG_VS = 6
CH_DX_LOG_VS = 7  # Odd parity under horizontal reflection!
CH_COL_LOG_F0 = 8
CH_COL_LOG_IMP = 9
CH_RAY_LOG_F1 = 10
CH_RAY_LOG_F2 = 11

PHYS_CHANNELS = 12
ODD_PARITY_CHANNELS = (CH_DX_LOG_VS,)

PHYS_CHANNEL_NAMES: tuple[str, ...] = (
    "log_vs",
    "log_zeta",
    "row_mask",
    "z_norm",
    "tts_norm",
    "tts_frac",
    "dz_log_vs",
    "dx_log_vs",
    "col_log_f0",
    "col_log_imp",
    "ray_log_f1",
    "ray_log_f2",
)

CHANNEL_ABLATION_GROUPS: dict[str, tuple[int, ...]] = {
    "tts": (CH_TTS_NORM, CH_TTS_FRAC),
    "tau": (CH_TTS_NORM, CH_TTS_FRAC),  # legacy alias
    "z_tts_norm": (CH_Z_NORM, CH_TTS_NORM),
    "z_tau_norm": (CH_Z_NORM, CH_TTS_NORM),  # legacy alias
    "grad": (CH_DZ_LOG_VS, CH_DX_LOG_VS),
    "col_stats": (CH_COL_LOG_F0, CH_COL_LOG_IMP),
    "minimal": (
        CH_TTS_NORM,
        CH_TTS_FRAC,
        CH_DZ_LOG_VS,
        CH_DX_LOG_VS,
        CH_COL_LOG_F0,
        CH_COL_LOG_IMP,
    ),
}


def resolve_ablation_channels(groups: Sequence[str] | str | None) -> tuple[int, ...]:
    """Resolve named ablation groups (or comma-separated string) into sorted channel indices."""
    if not groups:
        return ()
    items = [g.strip() for g in groups.split(",")] if isinstance(groups, str) else [str(g).strip() for g in groups]
    channels: set[int] = set()
    for name in items:
        if not name:
            continue
        if name not in CHANNEL_ABLATION_GROUPS:
            valid = ", ".join(sorted(CHANNEL_ABLATION_GROUPS))
            raise ValueError(f"Unknown ablation group {name!r}; expected one of: {valid}")
        channels.update(CHANNEL_ABLATION_GROUPS[name])
    return tuple(sorted(channels))


def replicate_box_mean_1d(x: torch.Tensor, radius: int) -> torch.Tensor:
    """Symmetric replicate-padded 1D box average over ``[i - radius, i + radius]``.

    Runs in O(numel) via prefix sums regardless of ``radius``. Exact symmetric
    stencil around every column ``i`` and preserves constant signals exactly.
    ``x`` has shape ``(..., W)``.
    """
    r = int(radius)
    if r <= 0:
        return x
    width = x.shape[-1]
    padded = F.pad(x.float(), (r, r), mode="replicate")
    zero = torch.zeros(*padded.shape[:-1], 1, device=padded.device, dtype=torch.float64)
    csum = torch.cat([zero, padded.to(torch.float64).cumsum(dim=-1)], dim=-1)
    win = 2 * r + 1
    out = (csum[..., win : win + width] - csum[..., :width]) / float(win)
    return out.to(dtype=x.dtype)


def symmetric_tv_1d(u: torch.Tensor, radius: int) -> torch.Tensor:
    """Symmetric lateral total variation over ``r`` edges left and ``r`` edges right.

    For a signal ``u`` of shape ``(..., W)``, computes the sum of ``|u[j+1] - u[j]|``
    across the ``2 * radius`` nearest edges centered on each column ``i`` (using
    replicate boundary extension, whose exterior edges are identically 0).

    Key guarantees:
    1. Bit-exact 0.0 whenever ``u`` is laterally constant inside ``[i - r, i + r]``.
    2. Exact horizontal reflection symmetry: ``tv(flip(u)) == flip(tv(u))``.
    3. Resolution-invariant magnitude for ramps and sharp walls.
    """
    r = int(radius)
    if r <= 0 or u.shape[-1] <= 1:
        return torch.zeros_like(u)
    width = u.shape[-1]
    u32 = u.float()
    # Adjacent differences: shape (..., W - 1), exact 0.0 when adjacent columns match.
    edges = (u32[..., 1:] - u32[..., :-1]).abs()
    # Replicate-extending u by r columns adds r zero-edges on each side.
    # Total edges = W - 1 + 2r. For column i, symmetric 2r edges span [i, i + 2r).
    edges_pad = F.pad(edges, (r, r), mode="constant", value=0.0)
    zero = torch.zeros(*edges_pad.shape[:-1], 1, device=edges_pad.device, dtype=torch.float64)
    csum = torch.cat([zero, edges_pad.to(torch.float64).cumsum(dim=-1)], dim=-1)
    span = 2 * r
    tv = csum[..., span : span + width] - csum[..., :width]
    # Guard against negative rounding noise (never possible for non-negative edges,
    # but clamp_min(0.0) keeps exact non-negativity).
    return tv.clamp_min(0.0).to(dtype=u.dtype)


class LateralHeterogeneityGate(nn.Module):
    """Exact 1D-limit multiplicative gate ``alpha(x) in [0, 1)``.

    Computes multi-scale symmetric lateral total variation ``eta(x)`` of
    ``(log Vs, log zeta)`` averaged over active depth rows across physical radii
    ``radii_m``. Returns ``alpha(x) = tanh(softplus(kappa) * eta(x))``.

    Mathematical guarantee:
        For any 1D stratified medium (homogeneous half-space, cov0 repeated
        column, or rock flank farther than ``max(radii_m)`` from a basin wall),
        ``eta(x) == 0.0`` identically -> ``alpha(x) == 0.0`` identically, regardless
        of learned weights.
    """

    def __init__(
        self,
        radii_m: Sequence[int] = (50, 200, 600, 1200),
        init_kappa: float = 8.0,
        dx_m: float = 1.0,
        soil_gate_radius_m: int = 25,
        init_soil_kappa: float = 120.0,
        use_soil_compliance_gate: bool = True,
    ):
        super().__init__()
        self.radii_m = tuple(int(r) for r in radii_m)
        self.dx_m = float(dx_m)
        self.soil_gate_radius_m = int(soil_gate_radius_m)
        self.use_soil_compliance_gate = bool(use_soil_compliance_gate)
        self.scale_logits = nn.Parameter(torch.zeros(len(self.radii_m)))
        # softplus(raw_kappa) == init_kappa at initialization
        raw_k = math.log(math.expm1(max(float(init_kappa), 1e-3)))
        self.raw_kappa = nn.Parameter(torch.tensor(raw_k, dtype=torch.float32))
        self.raw_zeta_weight = nn.Parameter(torch.tensor(math.log(math.expm1(0.25)), dtype=torch.float32))
        if self.use_soil_compliance_gate:
            raw_sk = math.log(math.expm1(max(float(init_soil_kappa), 1.0)))
            self.raw_soil_kappa = nn.Parameter(torch.tensor(raw_sk, dtype=torch.float32))

    def heterogeneity(
        self,
        log_vs: torch.Tensor,
        log_zeta: torch.Tensor,
        row_mask: torch.Tensor,
        *,
        dx_m: float | None = None,
    ) -> torch.Tensor:
        """Return dimensionless lateral heterogeneity ``eta`` of shape ``(B, 1, W)``."""
        dx = self.dx_m if dx_m is None else float(dx_m)
        with torch.autocast(device_type=log_vs.device.type, enabled=False):
            lv = log_vs.float()
            lz = log_zeta.float()
            mask = (row_mask > 0.5).float()
            den = mask.sum(dim=1).clamp_min(1.0)  # (B, W)
            zw = F.softplus(self.raw_zeta_weight.float())
            weights = F.softmax(self.scale_logits.float(), dim=0)
            eta = torch.zeros(lv.shape[0], lv.shape[-1], device=lv.device, dtype=torch.float32)
            for idx, radius_m in enumerate(self.radii_m):
                r_cells = max(1, int(round(radius_m / dx)))
                tv_vs = symmetric_tv_1d(lv, r_cells)
                tv_ze = symmetric_tv_1d(lz, r_cells)
                # Depth average over active rows only.
                col_tv = ((tv_vs + zw * tv_ze) * mask).sum(dim=1) / den
                eta = eta + weights[idx] * col_tv
            return eta.unsqueeze(1)  # (B, 1, W)

    def forward(
        self,
        log_vs: torch.Tensor,
        log_zeta: torch.Tensor,
        row_mask: torch.Tensor,
        *,
        tau_soil_raw: torch.Tensor | None = None,
        dx_m: float | None = None,
    ) -> torch.Tensor:
        """Return multiplicative gate ``alpha`` in ``[0, 1)`` of shape ``(B, 1, W)``.

        When ``use_soil_compliance_gate`` is True and ``tau_soil_raw`` is provided,
        multiplies the lateral TV gate by the local soil-compliance gate
        ``psi_soil(x) = tanh(kappa_soil * box_mean(tau_soil_raw, r_soil))``,
        guaranteeing bit-exact ``alpha == 0.0`` on outcropping bedrock flanks
        (``H == 0`` for ``> r_soil`` m) as well as on any 1D stratified column.
        """
        dx = self.dx_m if dx_m is None else float(dx_m)
        with torch.autocast(device_type=log_vs.device.type, enabled=False):
            eta = self.heterogeneity(log_vs, log_zeta, row_mask, dx_m=dx)
            kappa = F.softplus(self.raw_kappa.float())
            alpha_lat = torch.tanh(kappa * eta)
            if self.use_soil_compliance_gate and tau_soil_raw is not None:
                r_soil = max(1, int(round(self.soil_gate_radius_m / dx)))
                local_tau = replicate_box_mean_1d(tau_soil_raw.float(), r_soil)
                k_soil = F.softplus(self.raw_soil_kappa.float())
                psi_soil = torch.tanh(k_soil * local_tau)
                return alpha_lat * psi_soil
            return alpha_lat


def compute_column_physics(
    vs: torch.Tensor,
    row_mask: torch.Tensor,
    dz_m: float = 1.0,
    *,
    continuous_h0: bool = True,
    tau_floor_s: float = 0.005,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute vertical travel-time field and per-column 1D site invariants.

    Args:
        vs: ``(B, H, W)`` shear-wave velocity [m/s].
        row_mask: ``(B, H, W)`` active mesh indicator (1 in mesh, 0 in half-space pad).
        dz_m: vertical cell size [m].
        continuous_h0: if True (v3.1 default), never falls back to the full bedrock
            column when ``H == 0``; instead ``tau_soil_raw -> 0.0`` and
            ``tau_soil = tau_soil_raw + tau_floor_s`` smoothly as ``H -> 0``.

    Returns:
        tau: ``(B, H, W)`` cumulative one-way vertical shear-wave travel time [s].
        tau_soil: ``(B, 1, W)`` regularized soil-column travel time [s].
        f0_hz: ``(B, 1, W)`` quarter-wavelength fundamental frequency ``1 / (4 * tau_soil)`` [Hz].
        imp_ratio: ``(B, 1, W)`` bedrock-to-soil velocity contrast ``Vs_rock / Vs_soil_mean``.
        tau_soil_raw: ``(B, 1, W)`` exact unregularized soil travel time (0.0 on outcropping rock).
    """
    with torch.autocast(device_type=vs.device.type, enabled=False):
        vs32 = vs.float().clamp_min(10.0)
        mask = (row_mask > 0.5)
        dtau = float(dz_m) / vs32  # (B, H, W)
        # Cell-center cumulative travel time: integral from 0 to (i + 0.5)*dz.
        tau_edge = torch.cumsum(dtau, dim=1)
        tau = tau_edge - 0.5 * dtau

        # Estimate bedrock velocity from the bottom active row of each column.
        active_count = mask.sum(dim=1).clamp_min(1)  # (B, W)
        bot_idx = (active_count - 1).clamp_min(0).unsqueeze(1)  # (B, 1, W)
        vs_bot = torch.gather(vs32, 1, bot_idx)  # (B, 1, W)
        vs_top = vs32[:, :1, :]
        thresh = 0.5 * (vs_top + vs_bot)
        has_contrast = (vs_bot > vs_top * 1.15)
        soil_mask = mask & (vs32 < thresh) & has_contrast
        soil_f = soil_mask.float()
        tau_soil_raw = (dtau * soil_f).sum(dim=1, keepdim=True).clamp_min(0.0)

        if continuous_h0:
            # Smoothly approach tau_floor_s (f0 -> 50 Hz) as H -> 0 with zero jump at H = 0!
            tau_soil = tau_soil_raw + float(tau_floor_s)
            f0_hz = (0.25 / tau_soil).clamp(0.05, 50.0)
            soil_cells = soil_f.sum(dim=1, keepdim=True)
            vs_soil_mean = torch.where(
                soil_cells > 0.5,
                (vs32 * soil_f).sum(dim=1, keepdim=True) / soil_cells.clamp_min(1.0),
                vs_top,
            )
            imp_ratio = (vs_bot / vs_soil_mean.clamp_min(10.0)).clamp(1.0, 50.0)
        else:
            # Legacy v3.0 fallback for old checkpoint evaluation compatibility.
            any_soil = soil_mask.any(dim=1, keepdim=True)
            eff_mask = torch.where(any_soil, soil_mask, mask).float()
            tau_soil = (dtau * eff_mask).sum(dim=1, keepdim=True).clamp_min(1e-3)
            f0_hz = (0.25 / tau_soil).clamp(0.05, 50.0)
            vs_soil_mean = (vs32 * eff_mask).sum(dim=1, keepdim=True) / eff_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            imp_ratio = (vs_bot / vs_soil_mean.clamp_min(10.0)).clamp(0.5, 50.0)
        return tau, tau_soil, f0_hz, imp_ratio, tau_soil_raw


class TravelTimeCoords(nn.Module):
    """Build strictly translation-invariant 2D physical + travel-time channels.

    Drops absolute ``CH_X`` and global ``CH_LOG_LX`` entirely. Computes exact
    vertical travel time ``tau(z, x)``, dimensionless depth-in-wavelength
    ``tau(z, x) / tau_soil(x)``, vertical contact gradient ``d_z log Vs``, and
    signed horizontal gradient ``d_x log Vs`` (odd parity under x-flip).
    """

    def __init__(
        self,
        dz_m: float = 1.0,
        dx_m: float = 1.0,
        *,
        continuous_h0: bool = True,
        use_rayleigh_anchors: bool = True,
    ):
        super().__init__()
        self.dz_m = float(dz_m)
        self.dx_m = float(dx_m)
        self.continuous_h0 = bool(continuous_h0)
        self.use_rayleigh_anchors = bool(use_rayleigh_anchors)

    def forward(
        self,
        log_vs: torch.Tensor,
        log_zeta: torch.Tensor,
        row_mask: torch.Tensor,
        log_f1: torch.Tensor,
        log_f2: torch.Tensor,
        *,
        dz_m: float | None = None,
        dx_m: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(features (B, 12, H, W), f0_hz (B, W), tau_soil_raw (B, 1, W))``."""
        dz = self.dz_m if dz_m is None else float(dz_m)
        dx = self.dx_m if dx_m is None else float(dx_m)
        with torch.autocast(device_type=log_vs.device.type, enabled=False):
            lv = log_vs.float()
            lz = log_zeta.float()
            rm = (row_mask > 0.5).float()
            b, h, w = lv.shape
            vs = VS_REF_MPS * torch.exp(lv.clamp(-6.0, 6.0))
            tau, tau_soil, f0_hz, imp_ratio, tau_soil_raw = compute_column_physics(
                vs, rm, dz_m=dz, continuous_h0=self.continuous_h0,
            )

            z = (torch.arange(h, device=lv.device, dtype=torch.float32) + 0.5) * dz / DEPTH_REF_M
            z_grid = z.view(1, h, 1).expand(b, h, w)
            tau_norm = (tau / TAU_REF_S).clamp(0.0, 10.0)
            tau_frac = (tau / tau_soil).clamp(0.0, 4.0)

            # Central finite differences with replicate padding:
            # dz is even parity under x-flip; dx is strictly odd parity under x-flip!
            lv_z = F.pad(lv, (0, 0, 1, 1), mode="replicate")
            dz_lv = (lv_z[:, 2:, :] - lv_z[:, :-2, :]) / (2.0 * dz)
            lv_x = F.pad(lv, (1, 1, 0, 0), mode="replicate")
            dx_lv = (lv_x[:, :, 2:] - lv_x[:, :, :-2]) / (2.0 * dx)

            log_f0 = torch.log(f0_hz / F0_REF_HZ).expand(b, h, w)
            log_imp = torch.log(imp_ratio).expand(b, h, w)

            # Broadcast scalar/1D Rayleigh anchors to (B, H, W), or zero out if disabled to prevent dataset shortcuts.
            if self.use_rayleigh_anchors:
                lf1 = _broadcast_hw(log_f1.float(), b, h, w)
                lf2 = _broadcast_hw(log_f2.float(), b, h, w)
            else:
                lf1 = torch.zeros_like(log_f0)
                lf2 = torch.zeros_like(log_f0)

            feats = torch.stack(
                [lv, lz, rm, z_grid, tau_norm, tau_frac, dz_lv, dx_lv, log_f0, log_imp, lf1, lf2],
                dim=1,
            )
            return feats, f0_hz.squeeze(1), tau_soil_raw


def _broadcast_hw(val: torch.Tensor, b: int, h: int, w: int) -> torch.Tensor:
    if val.ndim == 0:
        return val.view(1, 1, 1).expand(b, h, w)
    if val.ndim == 1:
        return val.view(b, 1, 1).expand(b, h, w)
    if val.ndim == 2:
        return val.unsqueeze(1).expand(b, h, w)
    return val.expand(b, h, w)


class LocalContextStats(nn.Module):
    """Strictly local multi-scale context vector per column (replaces global SiteFiLM).

    Pools ``(col_log_f0, col_log_imp, surface_log_zeta, active_log_H)`` over symmetric
    replicate-padded local windows of half-widths ``(125, 250, 500) m`` plus optional
    explicit basin-focusing curvature contrasts ``(log_f0 - box_mean(log_f0), log_imp - box_mean(log_imp))``
    and constant ``(log_f1, log_f2)``.
    """

    def __init__(
        self,
        radii_m: Sequence[int] = (125, 250, 500),
        dx_m: float = 1.0,
        *,
        include_curvature: bool = True,
    ):
        super().__init__()
        self.radii_m = tuple(int(r) for r in radii_m)
        self.dx_m = float(dx_m)
        self.include_curvature = bool(include_curvature)
        per_scale = 6 if self.include_curvature else 4
        self.out_dim = per_scale * len(self.radii_m) + 2

    def forward(self, feats: torch.Tensor, *, dx_m: float | None = None) -> torch.Tensor:
        """``feats (B, 12, H, W)`` -> local context ``(B, out_dim, W)``."""
        dx = self.dx_m if dx_m is None else float(dx_m)
        with torch.autocast(device_type=feats.device.type, enabled=False):
            f32 = feats.float()
            log_f0 = f32[:, CH_COL_LOG_F0, 0, :]  # (B, W)
            log_imp = f32[:, CH_COL_LOG_IMP, 0, :]
            rm = f32[:, CH_ROW_MASK]  # (B, H, W)
            den = rm.sum(dim=1).clamp_min(1.0)
            mean_lz = (f32[:, CH_LOG_ZETA] * rm).sum(dim=1) / den
            log_h = torch.log((den * dx).clamp_min(1.0) / DEPTH_REF_M)
            base = torch.stack([log_f0, log_imp, mean_lz, log_h], dim=1)  # (B, 4, W)
            pieces = []
            for r in self.radii_m:
                r_cells = max(1, int(round(r / dx)))
                box = replicate_box_mean_1d(base, r_cells)
                pieces.append(box)
                if self.include_curvature:
                    # Basin-focusing contrast: negative in a focusing bowl (f0 < neighbor mean),
                    # positive over a defocusing ridge/saddle (f0 > neighbor mean), 0 on 1D columns.
                    df0 = (log_f0 - box[:, 0, :]).unsqueeze(1)
                    dimp = (log_imp - box[:, 1, :]).unsqueeze(1)
                    pieces.append(torch.cat([df0, dimp], dim=1))
            lf1 = f32[:, CH_RAY_LOG_F1, 0, :].unsqueeze(1)
            lf2 = f32[:, CH_RAY_LOG_F2, 0, :].unsqueeze(1)
            return torch.cat([*pieces, lf1, lf2], dim=1)  # (B, out_dim, W)


class ParityEquivariantWrapper(nn.Module):
    """Exact Z2 horizontal reflection equivariance via Reynolds symmetrization.

    Wraps any 2D->1D(x) spatial encoder ``core(feats, cond) -> (B, C, W)``.
    Under horizontal flip ``x -> W - 1 - x``, odd-parity channels (``d_x log Vs``)
    negate, and the output feature map is flipped back and averaged:
        ``y_eq(u) = 0.5 * (core(u) + flip_x(core(R_x u)))``
    Uses gradient checkpointing during training so the two orientations do not
    double peak activation VRAM.
    """

    def __init__(self, core: nn.Module, odd_channels: Sequence[int] = ODD_PARITY_CHANNELS, checkpoint_train: bool = False):
        super().__init__()
        self.core = core
        self.odd_channels = tuple(int(c) for c in odd_channels)
        self.checkpoint_train = bool(checkpoint_train)

    def flip_features(self, feats: torch.Tensor) -> torch.Tensor:
        xf = torch.flip(feats, dims=(-1,))
        if self.odd_channels:
            xf = xf.clone()
            xf[:, list(self.odd_channels)] = -xf[:, list(self.odd_channels)]
        return xf

    def forward(self, feats: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        feats_f = self.flip_features(feats)
        cond_f = None if cond is None else torch.flip(cond, dims=(-1,))
        if self.training and self.checkpoint_train and torch.is_grad_enabled():
            y_pos = _grad_checkpoint(self.core, feats, cond, use_reentrant=False)
            y_neg = torch.flip(_grad_checkpoint(self.core, feats_f, cond_f, use_reentrant=False), dims=(-1,))
        else:
            y_pos = self.core(feats, cond)
            y_neg = torch.flip(self.core(feats_f, cond_f), dims=(-1,))
        return 0.5 * (y_pos + y_neg)


def resolved_frequency_hz(
    vs: torch.Tensor,
    row_mask: torch.Tensor,
    *,
    dx_m: float = 1.0,
    ppw_min: float = 10.0,
    f_max_hz: float = 10.0,
) -> torch.Tensor:
    """Per-column resolved FE frequency ``f_res(x) = min(f_max, Vs_min(x) / (ppw_min * dx))``.

    Args:
        vs: ``(B, H, W)`` shear-wave velocity [m/s].
        row_mask: ``(B, H, W)`` active mesh indicator.

    Returns:
        ``(B, W)`` resolved frequency limit in Hz.
    """
    with torch.autocast(device_type=vs.device.type, enabled=False):
        active = row_mask > 0.5
        vs_masked = torch.where(active, vs.float(), torch.full_like(vs.float(), 1e9))
        vs_min = vs_masked.amin(dim=1)  # (B, W)
        # Fallback if an entire column is unmasked.
        vs_min = torch.where(active.any(dim=1), vs_min, vs.float().amin(dim=1))
        return (vs_min / (float(ppw_min) * float(dx_m))).clamp(max=float(f_max_hz))


def resolved_frequency_mask(
    f_res_station: torch.Tensor,
    freq_hz: torch.Tensor,
) -> torch.Tensor:
    """Boolean mask ``(B, K, F)`` True where ``freq_hz <= f_res_station``."""
    return freq_hz.view(1, 1, -1) <= f_res_station.unsqueeze(-1)
