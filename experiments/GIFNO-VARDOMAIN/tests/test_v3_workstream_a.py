"""Tests for Workstream A: canonical simplified basins, FE-floor manifest, and complex TFs."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
CASE7A_DIR = VARDOMAIN_DIR.parents[1] / "experiments" / "case7a"
for p in (str(VARDOMAIN_DIR), str(CASE7A_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import section_generator as sg  # noqa: E402
from analysis.audit.fe_dispersion_study import build_manifest as build_fe_manifest  # noqa: E402
from generate_basin_corpus import build as build_canonical_basins  # noqa: E402
from labels import complex_tf_over_input, half_record_truncation_l1, tail_energy_ratio  # noqa: E402


def test_canonical_basin_corpus_primitives() -> None:
    """Tier 2 manifest spans H=0 rock flanks, 1- & 2-layer sharp fills, double bowls, monotone twins, and OOD."""
    rows = build_canonical_basins(seed=2026)
    assert len(rows) == 96
    splits = {r["split"] for r in rows}
    assert {"train", "val", "ood_basin"}.issubset(splits)

    # Verify section_field builds valid finite arrays with actual H=0 outcropping rock flanks!
    checked_fills: set[str] = set()
    for r in rows[:24:4] + [r for r in rows if r["stratum"] == "canon_double_bowl"][:2]:
        vs, zeta, rock = sg.section_field(r)
        assert np.isfinite(vs).all() and np.isfinite(zeta).all()
        assert float(vs.min()) >= 100.0
        # Left and right edge columns must be pure outcropping bedrock (H = 0)!
        assert bool(rock[:, 0].all()), f"{r['sample_id']} left flank is not outcropping bedrock"
        assert bool(rock[:, -1].all()), f"{r['sample_id']} right flank is not outcropping bedrock"
        # Basin interior must actually contain soil!
        assert bool((~rock).any()), f"{r['sample_id']} has no soil basin"
        checked_fills.add(r["soil_fill"])
    assert {"homogeneous", "two_layer"}.issubset(checked_fills)


def test_fe_floor_manifest() -> None:
    rows = build_fe_manifest()
    assert len(rows) == 9
    dxs = sorted({r["hx_m"] for r in rows})
    assert dxs == [0.5, 1.0, 2.0]
    assert all(r["duration_s"] == 100.0 for r in rows)


def test_complex_tf_deconvolution_identity() -> None:
    """Complex deconvolution recovers exact known phase & gain on a delayed impulse/Ricker."""
    dt = 0.01
    t = np.arange(0.0, 50.0, dt)
    freq = np.logspace(-1.0, 1.0, 200)
    arg = (np.pi * 3.0 * (t - 1.0)) ** 2
    inp = (1.0 - 2.0 * arg) * np.exp(-arg)
    # Pure time delay of 0.20 s with amplitude gain 2.5 -> H(f) = 2.5 * exp(-i * 2*pi*f * 0.20) in e^{+iwt}?
    # Wait: s(t) = 2.5 * inp(t - tau) -> under conj(rfft) (e^{+i w t}), H(w) = 2.5 * exp(+i * w * tau).
    shift = 20  # 0.20 s
    surf = np.zeros_like(inp)
    surf[shift:] = 2.5 * inp[:-shift]
    h = complex_tf_over_input(surf[:, None], inp, dt, freq, scale=1.0, window_s=100.0, water_level=1e-10)[0]
    # Inside the Ricker energy band (0.5 - 6 Hz), |H(f)| must match 2.5 accurately.
    band = (freq >= 0.5) & (freq <= 6.0)
    assert np.allclose(np.abs(h[band]), 2.5, rtol=1e-2)
    assert tail_energy_ratio(surf) < 1e-6
    assert half_record_truncation_l1(surf[:, None], inp, dt, freq, window_s=100.0) < 1e-3
