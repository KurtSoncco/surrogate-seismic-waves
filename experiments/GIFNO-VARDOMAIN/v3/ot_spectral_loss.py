"""Shift-tolerant, dispersion-masked spectral loss with 1D Optimal Transport.

Addresses two core failure modes from the critique:
1. Drops ``sqrt(f)`` weighting (which weighted 10 Hz variance 100x heavier than
   0.1 Hz), using uniform per-log-decade weighting masked strictly to
   ``f <= f_res(x) = Vs_min(x) / (10 * dx)``.
2. Breaks the pointwise double-penalty trap (which shrinks shifted resonance
   peaks toward g = 0) by combining multi-scale Gaussian-smoothed log-L1 with
   exact closed-form 1D Wasserstein-1 (Optimal Transport) loss on normalized
   spectral amplitude distributions (Engquist & Yang, arXiv:2002.00031v3;
   Sambridge et al., arXiv:2204.14027v1).
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_kernel_1d(sigma_bins: float, device: torch.device) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * float(sigma_bins))))
    x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / max(float(sigma_bins), 1e-3)) ** 2)
    k = k / k.sum()
    return k.view(1, 1, -1)


def _masked_smooth_1d(vals: torch.Tensor, mask: torch.Tensor, sigma_bins: float) -> torch.Tensor:
    """Normalized replicate-padded Gaussian smooth along the last (frequency) axis."""
    b, k, f_len = vals.shape
    kern = _gaussian_kernel_1d(sigma_bins, vals.device)
    rad = kern.shape[-1] // 2
    v = (vals * mask).reshape(b * k, 1, f_len)
    m = mask.reshape(b * k, 1, f_len)
    num = F.conv1d(F.pad(v, (rad, rad), mode="replicate"), kern)
    den = F.conv1d(F.pad(m, (rad, rad), mode="replicate"), kern).clamp_min(1e-6)
    return (num / den).reshape(b, k, f_len)


def wasserstein_1d_spectral_loss(
    pred_log_tf: torch.Tensor,
    true_log_tf: torch.Tensor,
    mask: torch.Tensor,
    *,
    temp: float = 1.0,
) -> torch.Tensor:
    """Exact closed-form 1D Wasserstein-1 (CDF L1) loss on masked spectral amplitude.

    Turns each station's spectrum ``|TF(f)|^temp`` inside the resolved mask
    ``f <= f_res`` into a probability distribution over the log-frequency grid
    and computes ``mean(|CDF_pred - CDF_true|)``. Strictly convex with respect
    to a frequency shift ``Delta log f`` — pulling shifted resonance peaks
    together instead of shrinking them to zero.
    """
    with torch.autocast(device_type=pred_log_tf.device.type, enabled=False):
        m = mask.float()
        # Shift by per-station max inside mask for numerical stability before exp.
        p_log = (pred_log_tf.float() * float(temp)).clamp(-15.0, 15.0)
        t_log = (true_log_tf.float() * float(temp)).clamp(-15.0, 15.0)
        p_w = torch.exp(p_log) * m
        t_w = torch.exp(t_log) * m
        p_sum = p_w.sum(dim=-1, keepdim=True)
        t_sum = t_w.sum(dim=-1, keepdim=True)
        station_valid = (m.sum(dim=-1) > 1.0) & (t_sum.squeeze(-1) > 1e-8)
        if not station_valid.any():
            return pred_log_tf.new_zeros((), dtype=torch.float32)
        p_pdf = p_w / p_sum.clamp_min(1e-8)
        t_pdf = t_w / t_sum.clamp_min(1e-8)
        p_cdf = torch.cumsum(p_pdf, dim=-1)
        t_cdf = torch.cumsum(t_pdf, dim=-1)
        # Average CDF gap over resolved bins per station, then over valid stations.
        w1_per_station = ((p_cdf - t_cdf).abs() * m).sum(dim=-1) / m.sum(dim=-1).clamp_min(1.0)
        sv = station_valid.float()
        return (w1_per_station * sv).sum() / sv.sum().clamp_min(1.0)


def windowed_wasserstein_1d_loss(
    pred_log_tf: torch.Tensor,
    true_log_tf: torch.Tensor,
    mask: torch.Tensor,
    freq_hz: torch.Tensor,
    windows: Sequence[tuple[float, float]] = ((0.4, 1.5), (1.0, 3.0), (2.0, 5.5), (4.0, 10.0)),
    *,
    temp: float = 1.0,
) -> torch.Tensor:
    """Band-local 1D Wasserstein-1 loss across overlapping frequency windows.

    Unlike a single global 0.1-10 Hz CDF (dominated by the fundamental f0 peak),
    evaluating 1D OT inside overlapping mid/high sub-bands provides direct,
    shift-tolerant alignment gradients to 2.5-10 Hz basin interference fringes.
    """
    terms = []
    f32 = freq_hz.float().view(1, 1, -1)
    for lo, hi in windows:
        wm = mask.float() * ((f32 >= float(lo)) & (f32 <= float(hi))).float()
        if float(wm.sum().item()) > 0.0:
            terms.append(wasserstein_1d_spectral_loss(pred_log_tf, true_log_tf, wm, temp=temp))
    if not terms:
        return pred_log_tf.new_zeros((), dtype=torch.float32)
    return torch.stack(terms).mean()


def _band_weight_curve(
    freq_hz: torch.Tensor,
    band_weights: tuple[float, float, float],
) -> torch.Tensor:
    """Return ``(1, 1, F)`` per-bin weights for (low <0.4, mid 0.4-2.5, high >=2.5 Hz)."""
    w_lo, w_mid, w_hi = (float(x) for x in band_weights)
    f32 = freq_hz.float()
    w = torch.full_like(f32, w_mid)
    w = torch.where(f32 < 0.4, torch.full_like(f32, w_lo), w)
    w = torch.where(f32 >= 2.5, torch.full_like(f32, w_hi), w)
    return w.view(1, 1, -1)


def _station_calib_term(pred_g: torch.Tensor, true_g: torch.Tensor, mf: torch.Tensor) -> torch.Tensor:
    pg = pred_g * mf
    tg = true_g * mf
    m_cnt = mf.sum(dim=-1).clamp_min(1.0)
    p_rms = torch.sqrt((pg * pg).sum(dim=-1) / m_cnt + 1e-6)
    t_rms = torch.sqrt((tg * tg).sum(dim=-1) / m_cnt + 1e-6)
    t_var = (tg * tg).sum(dim=-1) / m_cnt
    cov = (pg * tg).sum(dim=-1) / m_cnt
    slope = cov / (t_var + 1e-4)
    sv = (mf.sum(dim=-1) > 1.0).float()
    station_calib = (p_rms - t_rms).abs() + F.relu(1.0 - slope) * t_rms
    return (station_calib * sv).sum() / sv.sum().clamp_min(1.0)


class ShiftAwareSpectralLoss(nn.Module):
    """Band-reweighted masked log-L1 + focal 2D + per-band/fine calibration + H1_f + multi-scale smooth + windowed 1D OT."""

    def __init__(
        self,
        *,
        lambda_ms: float = 0.25,
        lambda_ot: float = 0.50,
        lambda_wot: float = 0.0,
        lambda_h1: float = 0.0,
        lambda_warp: float = 0.05,
        lambda_complex: float = 0.50,
        focal_beta: float = 1.25,
        focal_scale: float = 0.20,
        lambda_calib: float = 0.15,
        lambda_spatial_std: float = 0.0,
        per_band_calib: bool = False,
        band_weights: tuple[float, float, float] | None = None,
        smooth_sigmas_bins: Sequence[float] = (10.0, 30.0, 75.0),
    ):
        super().__init__()
        self.lambda_ms = float(lambda_ms)
        self.lambda_ot = float(lambda_ot)
        self.lambda_wot = float(lambda_wot)
        self.lambda_h1 = float(lambda_h1)
        self.lambda_warp = float(lambda_warp)
        self.lambda_complex = float(lambda_complex)
        self.focal_beta = float(focal_beta)
        self.focal_scale = max(float(focal_scale), 1e-3)
        self.lambda_calib = float(lambda_calib)
        self.lambda_spatial_std = float(lambda_spatial_std)
        self.per_band_calib = bool(per_band_calib)
        self.band_weights = tuple(float(x) for x in band_weights) if band_weights is not None else None
        self.smooth_sigmas_bins = tuple(float(s) for s in smooth_sigmas_bins)

    def forward(
        self,
        out: dict[str, torch.Tensor],
        target_log_tf: torch.Tensor,
        valid: torch.Tensor,
        f_res_mask: torch.Tensor | None = None,
        *,
        target_complex: torch.Tensor | None = None,
        freq_hz: torch.Tensor | None = None,
        high_weight_scale: float = 1.0,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return ``(total_loss, parts_dict)``."""
        with torch.autocast(device_type=target_log_tf.device.type, enabled=False):
            pred_log = out["log_tf_pred"].float()
            true_log = target_log_tf.float()
            pred_g = out.get("g_pred", pred_log - true_log).float()
            prior_log = pred_log - pred_g
            true_g = true_log - prior_log

            mask = valid.to(dtype=torch.bool).unsqueeze(-1).expand_as(pred_log)
            if f_res_mask is not None:
                mask = mask & f_res_mask.to(dtype=torch.bool)
            mf = mask.float()
            denom = mf.sum().clamp_min(1.0)

            if self.band_weights is not None and freq_hz is not None:
                bw_cfg = (
                    self.band_weights[0],
                    self.band_weights[1],
                    self.band_weights[2] * float(high_weight_scale),
                )
                bw = _band_weight_curve(freq_hz, bw_cfg)
            else:
                bw = pred_log.new_ones((1, 1, pred_log.shape[-1]))
            w_mf = mf * bw

            # 1. Primary band-weighted masked log-L1 + focal 2D-amplification weighting.
            abs_err = (pred_log - true_log).abs()
            log_l1 = (abs_err * mf).sum() / denom
            if self.focal_beta > 0.0:
                w_focal = (1.0 + self.focal_beta * torch.tanh(true_g.abs() / self.focal_scale)) * w_mf
                primary_l1 = (abs_err * w_focal).sum() / w_focal.sum().clamp_min(1.0)
            else:
                primary_l1 = (abs_err * w_mf).sum() / w_mf.sum().clamp_min(1.0)

            # 1b. Amplitude & fine-oscillation calibration (counters L1 shrinkage toward g = 0).
            if self.lambda_calib > 0.0:
                if self.per_band_calib and freq_hz is not None:
                    f32 = freq_hz.float().view(1, 1, -1)
                    mid_mf = mf * ((f32 >= 0.4) & (f32 < 2.5)).float()
                    hi_mf = mf * (f32 >= 2.5).float()
                    c_mid = _station_calib_term(pred_g, true_g, mid_mf)
                    c_hi = _station_calib_term(pred_g, true_g, hi_mf)
                    # Fine high-frequency oscillation energy matching (counters envelope-only collapse).
                    p_env = _masked_smooth_1d(pred_g, mf, 20.0)
                    t_env = _masked_smooth_1d(true_g, mf, 20.0)
                    c_fine = _station_calib_term(pred_g - p_env, true_g - t_env, hi_mf)
                    calib_loss = 0.30 * c_mid + 0.40 * c_hi + 0.30 * c_fine
                else:
                    calib_loss = _station_calib_term(pred_g, true_g, mf)
            else:
                calib_loss = pred_log.new_zeros(())

            # 1c. Empirical Sobolev H1 frequency-derivative loss (arXiv:2210.10890v3, 2602.19265v1).
            if self.lambda_h1 > 0.0 and pred_log.shape[-1] > 1:
                dp = torch.diff(pred_g, dim=-1)
                dt = torch.diff(true_g, dim=-1)
                dm = mf[..., 1:] * mf[..., :-1] * bw[..., 1:]
                # Normalize by target gradient magnitude scale so H1 is balanced with log_l1.
                dt_scale = ((dt.abs() * dm).sum() / dm.sum().clamp_min(1.0)).detach().clamp_min(1e-3)
                h1_loss = ((dp - dt).abs() * dm).sum() / (dm.sum().clamp_min(1.0) * dt_scale) * 0.15
            else:
                h1_loss = pred_log.new_zeros(())

            # 1d. Across-station spatial log-std matching on log|TF| (closes PSHA variance collapse).
            if self.lambda_spatial_std > 0.0 and pred_log.shape[1] >= 4:
                n_k = mf.sum(dim=1)  # (B, F)
                n_k_safe = n_k.unsqueeze(1).clamp_min(1.0)
                p_mu = (pred_log * mf).sum(dim=1, keepdim=True) / n_k_safe
                t_mu = (true_log * mf).sum(dim=1, keepdim=True) / n_k_safe
                denom_k = (n_k - 1.0).clamp_min(1.0)
                p_sp_std = torch.sqrt((((pred_log - p_mu) ** 2) * mf).sum(dim=1) / denom_k + 1e-6)
                t_sp_std = torch.sqrt((((true_log - t_mu) ** 2) * mf).sum(dim=1) / denom_k + 1e-6)
                sp_active = (n_k >= 4.0).float() * bw[:, 0, :]
                spatial_std_loss = ((p_sp_std - t_sp_std).abs() * sp_active).sum() / sp_active.sum().clamp_min(1.0)
            else:
                spatial_std_loss = pred_log.new_zeros(())

            # 2. Multi-scale Gaussian-smoothed log-L1 along log-f.
            if self.lambda_ms > 0.0 and self.smooth_sigmas_bins:
                ms_terms = []
                for sigma in self.smooth_sigmas_bins:
                    sp = _masked_smooth_1d(pred_log, mf, sigma)
                    st = _masked_smooth_1d(true_log, mf, sigma)
                    ms_terms.append(((sp - st).abs() * w_mf).sum() / w_mf.sum().clamp_min(1.0))
                ms_l1 = torch.stack(ms_terms).mean()
            else:
                ms_l1 = pred_log.new_zeros(())

            # 3. Global + band-local windowed 1D Wasserstein-1 Optimal Transport loss.
            if self.lambda_ot > 0.0:
                ot_w1 = wasserstein_1d_spectral_loss(pred_log, true_log, mf)
            else:
                ot_w1 = pred_log.new_zeros(())

            if self.lambda_wot > 0.0 and freq_hz is not None:
                wot_w1 = windowed_wasserstein_1d_loss(pred_log, true_log, mf, freq_hz)
            else:
                wot_w1 = pred_log.new_zeros(())

            # 4. Smoothness regularization on frequency warp delta_u(log f).
            warp_delta = out.get("warp_delta")
            if self.lambda_warp > 0.0 and warp_delta is not None and warp_delta.shape[-1] > 1:
                diff = torch.diff(warp_delta.float(), dim=-1) * float(warp_delta.shape[-1] - 1)
                wm = mf[..., 1:] * mf[..., :-1]
                warp_reg = ((diff * diff) * wm).sum() / wm.sum().clamp_min(1.0)
            else:
                warp_reg = pred_log.new_zeros(())

            # 5. Normalized complex L1 when predicting complex scattered TF (Option D2).
            complex_pred = out.get("complex_pred")
            if self.lambda_complex > 0.0 and complex_pred is not None and target_complex is not None:
                cp = complex_pred.float()
                ct = target_complex.float()
                diff_c = cp - ct
                err_mag = torch.sqrt((diff_c[..., 0] ** 2 + diff_c[..., 1] ** 2) + 1e-12)
                true_mag = torch.sqrt((ct[..., 0] ** 2 + ct[..., 1] ** 2) + 1e-12)
                rel_c = err_mag / (true_mag + 0.5)
                complex_l1 = (rel_c * mf).sum() / denom
            else:
                complex_l1 = pred_log.new_zeros(())

            # 6. Overlap consistency regularization for smooth multi-band A+B blends.
            overlap_reg = out.get("overlap_reg")
            overlap_term = overlap_reg.float() if overlap_reg is not None else pred_log.new_zeros(())

            total = (
                primary_l1
                + self.lambda_calib * calib_loss
                + self.lambda_spatial_std * spatial_std_loss
                + self.lambda_h1 * h1_loss
                + self.lambda_ms * ms_l1
                + self.lambda_ot * ot_w1
                + self.lambda_wot * wot_w1
                + self.lambda_warp * warp_reg
                + self.lambda_complex * complex_l1
                + 0.02 * overlap_term
            )
            parts = {
                "total": total,
                "log_l1": log_l1,
                "calib": calib_loss,
                "spatial_std": spatial_std_loss,
                "h1_f": h1_loss,
                "ms_l1": ms_l1,
                "ot_w1": ot_w1,
                "wot_w1": wot_w1,
                "warp_reg": warp_reg,
                "complex_l1": complex_l1,
            }
            return total, parts
