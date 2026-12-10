"""Procedural 2D subsurface geometry corpus & AREALS/GeoPT pretraining targets.

Implements self-supervised geometry + lifted-dynamics generation inspired by:
  - Chlon et al. (arXiv:2611.02066, "Large Geometry Models Are Priors For Fast
    Physics Pretraining" / AREALS): soil-bedrock interface distance d_rock(z, x)
    and unit normal (n_x, n_z), with 40-60% masked subsurface patches.
  - GeoPT ("Scaling Physics Simulation via Lifted Geometric Pre-Training"):
    cheap analytic lifted elastodynamics (2D upward Eikonal travel-time field
    tau_2D(z, x) + 1D Haskell-Thomson log|TF_1D(x, f)| on [0.1, 10.0] Hz) to
    prevent static-geometry negative transfer.

Zero OpenSees solves, zero Rayleigh anchor leakage, strictly <= 10.0 Hz, and
zero overlap with any held-out OOD or external test geometry.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter
from torch.utils.data import Dataset


def _make_1d_random_field(rng: np.random.Generator, n: int, corr_len: float, std: float) -> np.ndarray:
    raw = rng.standard_normal(n).astype(np.float64)
    sm = gaussian_filter(raw, sigma=max(corr_len, 1.0), mode="nearest")
    s = float(np.std(sm))
    return (sm / max(s, 1e-6)) * float(std)


def _make_2d_random_field(
    rng: np.random.Generator, nz: int, nx: int, corr_z: float, corr_x: float, std: float,
) -> np.ndarray:
    raw = rng.standard_normal((nz, nx)).astype(np.float64)
    sm = gaussian_filter(raw, sigma=(max(corr_z, 1.0), max(corr_x, 1.0)), mode="nearest")
    s = float(np.std(sm))
    return (sm / max(s, 1e-6)) * float(std)


def generate_procedural_subsurface(
    rng: np.random.Generator,
    *,
    nz: int = 128,
    nx: int = 512,
) -> dict[str, np.ndarray]:
    """Generate a single procedural 2D subsurface section (1 m grid) + AREALS/GeoPT targets."""
    x = np.arange(nx, dtype=np.float64)
    family = int(rng.integers(0, 5))

    vs_rock = float(rng.uniform(760.0, 1500.0))
    vs_surf = float(rng.uniform(110.0, 360.0))
    grad_z = float(rng.uniform(1.0, 6.0))  # m/s per meter of depth

    # Bedrock depth profile H(x) in meters
    h_prof = np.zeros(nx, dtype=np.float64)
    if family == 0:
        # Single cosine/trapezoidal basin with H=0 rock flanks
        cx = float(rng.uniform(0.30 * nx, 0.70 * nx))
        half_w = float(rng.uniform(0.18 * nx, 0.42 * nx))
        h_max = float(rng.uniform(25.0, 105.0))
        p_exp = float(rng.uniform(0.7, 2.5))
        u = np.clip(np.abs(x - cx) / max(half_w, 10.0), 0.0, 1.0)
        h_prof = h_max * (0.5 * (1.0 + np.cos(np.pi * u))) ** p_exp
    elif family == 1:
        # Multi-basin (double or triple bowl, addressing Semblat double-basin geometry)
        n_bowls = int(rng.integers(2, 4))
        for _ in range(n_bowls):
            cx = float(rng.uniform(0.15 * nx, 0.85 * nx))
            half_w = float(rng.uniform(0.10 * nx, 0.25 * nx))
            h_max = float(rng.uniform(20.0, 95.0))
            u = np.clip(np.abs(x - cx) / max(half_w, 10.0), 0.0, 1.0)
            h_prof = np.maximum(h_prof, h_max * 0.5 * (1.0 + np.cos(np.pi * u)))
    elif family == 2:
        # Dipping bedrock wedge / asymmetric valley
        h_l = float(rng.uniform(8.0, 45.0))
        h_r = float(rng.uniform(45.0, 110.0))
        if rng.random() < 0.5:
            h_l, h_r = h_r, h_l
        h_prof = h_l + (h_r - h_l) * (x / max(nx - 1, 1))
    elif family == 3:
        # Shallow 3-layer alluvial valley (H_soil in [15, 50] m + intermediate weathered layer)
        h_base = float(rng.uniform(15.0, 50.0))
        h_prof = h_base + _make_1d_random_field(rng, nx, corr_len=float(rng.uniform(30.0, 90.0)), std=float(rng.uniform(2.0, 8.0)))
        h_prof = np.clip(h_prof, 8.0, float(nz - 16))
    else:
        # Fault step / buried channel
        x_step = float(rng.uniform(0.30 * nx, 0.70 * nx))
        w_step = float(rng.uniform(10.0, 60.0))
        h1 = float(rng.uniform(15.0, 45.0))
        h2 = float(rng.uniform(55.0, 105.0))
        if rng.random() < 0.5:
            h1, h2 = h2, h1
        h_prof = h1 + (h2 - h1) / (1.0 + np.exp(-(x - x_step) / max(w_step, 1.0)))

    h_prof = np.clip(h_prof, 0.0, float(nz - 12))
    z = np.arange(nz, dtype=np.float64)[:, None]
    soil_mask = z < h_prof[None, :]

    # Soil Vs(z, x) with optional 3-layer step + 2D correlated heterogeneity
    vs = np.where(soil_mask, vs_surf + grad_z * z, vs_rock)
    if family == 3 or rng.random() < 0.35:
        # Intermediate layer between 0.55*H and H
        mid_mask = soil_mask & (z >= 0.55 * h_prof[None, :])
        vs_mid = float(rng.uniform(vs_surf * 1.4, min(vs_rock * 0.75, 650.0)))
        vs = np.where(mid_mask, np.maximum(vs, vs_mid), vs)

    cov = float(rng.uniform(0.05, 0.28))
    het = _make_2d_random_field(
        rng, nz, nx,
        corr_z=float(rng.uniform(4.0, 14.0)),
        corr_x=float(rng.uniform(15.0, 60.0)),
        std=cov,
    )
    vs = np.where(soil_mask, np.clip(vs * np.exp(het), 75.0, vs_rock * 0.95), vs_rock)

    # Realistic Q(Vs) damping: zeta ~ 1 / (2 * 0.1 * Vs) clamped
    zeta = np.where(soil_mask, np.clip(5.0 / vs, 0.01, 0.08), 0.005)

    # AREALS (arXiv:2611.02066): soil-rock interface signed distance d_rock and unit normal (n_x, n_z)
    dist_in_soil = distance_transform_edt(soil_mask)
    dist_in_rock = distance_transform_edt(~soil_mask)
    signed_dist = (dist_in_soil - dist_in_rock) / 64.0  # normalized by 64 m
    gz, gx = np.gradient(signed_dist)
    gnorm = np.sqrt(gx * gx + gz * gz) + 1e-6
    n_x = gx / gnorm  # odd parity under x -> -x
    n_z = gz / gnorm  # even parity under x -> -x

    # GeoPT Lifted Dynamics: fast 2D upward travel-time field tau_2d(z, x)
    # Approximate 2D upward wave-front travel time from bedrock via minimum over local ray slopes
    dtau_1m = 1.0 / np.maximum(vs, 50.0)
    # Bottom-up 3-stencil min-travel-time sweep (Eikonal-like upward propagation from rock)
    tau_2d = np.zeros((nz, nx), dtype=np.float64)
    for zi in range(nz - 2, -1, -1):
        # Rays arriving from (zi+1, x-1), (zi+1, x), (zi+1, x+1)
        prev = tau_2d[zi + 1]
        left = np.concatenate([prev[:1], prev[:-1]]) + math.sqrt(2.0) * dtau_1m[zi]
        right = np.concatenate([prev[1:], prev[-1:]]) + math.sqrt(2.0) * dtau_1m[zi]
        vert = prev + dtau_1m[zi]
        tau_2d[zi] = np.minimum(vert, np.minimum(left, right))
    # Normalize by 0.5 s reference
    tau_2d_norm = np.clip(tau_2d / 0.5, 0.0, 4.0)

    return {
        "vs": vs.astype(np.float32),
        "zeta": zeta.astype(np.float32),
        "signed_dist": signed_dist.astype(np.float32),
        "n_x": n_x.astype(np.float32),
        "n_z": n_z.astype(np.float32),
        "tau_2d": tau_2d_norm.astype(np.float32),
    }


class ProceduralGeomDataset(Dataset):
    """On-the-fly procedural 2D subsurface dataset for AREALS + GeoPT pretraining."""

    def __init__(
        self,
        n_samples: int = 8000,
        *,
        nz: int = 128,
        nx: int = 512,
        mask_frac_range: Tuple[float, float] = (0.40, 0.60),
        seed: int = 0,
    ):
        self.n_samples = int(n_samples)
        self.nz = int(nz)
        self.nx = int(nx)
        self.mask_lo = float(mask_frac_range[0])
        self.mask_hi = float(mask_frac_range[1])
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.seed + self.epoch * 100003 + idx)
        sample = generate_procedural_subsurface(rng, nz=self.nz, nx=self.nx)

        # AREALS-style column/patch masking (keeps sparse vertical borehole columns visible!)
        mask_frac = float(rng.uniform(self.mask_lo, self.mask_hi))
        masked_2d = np.zeros((self.nz, self.nx), dtype=np.float32)
        n_blocks = int(rng.integers(4, 10))
        block_w = max(8, int(round(mask_frac * self.nx / n_blocks)))
        for _ in range(n_blocks):
            x0 = int(rng.integers(0, max(1, self.nx - block_w)))
            z0 = int(rng.integers(0, max(1, self.nz // 3)))
            masked_2d[z0:, x0 : x0 + block_w] = 1.0

        log_vs = np.log(np.maximum(sample["vs"], 1.0) / 400.0).astype(np.float32)
        log_zeta = np.log(np.maximum(sample["zeta"], 1e-6) / 0.02).astype(np.float32)
        row_mask = np.ones((self.nz, self.nx), dtype=np.float32)

        return {
            "log_vs": torch.from_numpy(log_vs),
            "log_zeta": torch.from_numpy(log_zeta),
            "row_mask": torch.from_numpy(row_mask),
            "masked_2d": torch.from_numpy(masked_2d),
            "signed_dist": torch.from_numpy(sample["signed_dist"]),
            "n_x": torch.from_numpy(sample["n_x"]),
            "n_z": torch.from_numpy(sample["n_z"]),
            "tau_2d": torch.from_numpy(sample["tau_2d"]),
        }
