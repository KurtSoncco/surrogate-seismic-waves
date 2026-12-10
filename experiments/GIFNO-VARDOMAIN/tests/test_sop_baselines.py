"""Unit tests for multi-layer Toro, Passeri, and Pretell SoP baselines."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
VARDOMAIN_DIR = REPO / "experiments" / "GIFNO-VARDOMAIN"
SEISKIT_ROOT = Path(os.environ.get("SEISKIT_ROOT", str(Path.home() / "seiskit")))
for _p in (str(VARDOMAIN_DIR), str(SEISKIT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from seiskit.profile_randomization import (  # noqa: E402
    ProfileRandomizationConfig,
    generate_tts_randomized_profile_full,
    generate_vs_randomized_profile_full,
)
from v3.sop_baselines import _eval_column_outcrop_tf, run_dmult_station, run_pretell_window_station  # noqa: E402


def test_multilayer_toro_preserves_stratigraphy_and_varies_depth():
    # 3-layer soil: 150 m/s (0-10m), 300 m/s (10-25m), 500 m/s (25-40m)
    vs_soil = np.concatenate([np.full(10, 150.0), np.full(15, 300.0), np.full(15, 500.0)])
    cfg = ProfileRandomizationConfig(
        vs_mean=260.0,
        thickness=40.0,
        dz=1.0,
        vs_bedrock=1500.0,
        bedrock_thickness=10.0,
        use_full_model=True,
        randomize_layer_thickness=True,
        randomize_bedrock_depth=True,
        vary_bedrock_vs=False,
    )
    profs = [generate_vs_randomized_profile_full(cfg, np.random.default_rng(s), vs_base=vs_soil) for s in range(1, 101)]
    depths = np.array([p.interface_depth for p in profs])
    assert np.std(np.log(depths)) > 0.02, "Bedrock depth must vary across realizations"

    # Median Vs at shallow (3m), mid (18m), and deep (32m) must remain clearly stratified (not collapsed to 260 m/s)
    shallow = np.median([p.vs_depth[3] for p in profs])
    mid = np.median([p.vs_depth[18] for p in profs])
    deep = np.median([p.vs_depth[32] for p in profs])
    assert shallow < 210.0 and 240.0 < mid < 370.0 and deep > 400.0, (shallow, mid, deep)


def test_multilayer_passeri_joint_bedrock_correlation():
    vs_soil = np.concatenate([np.full(10, 160.0), np.full(20, 350.0)])
    cfg = ProfileRandomizationConfig(
        vs_mean=250.0,
        thickness=30.0,
        dz=1.0,
        vs_bedrock=1200.0,
        bedrock_thickness=10.0,
        use_full_model=True,
        randomize_layer_thickness=True,
        randomize_bedrock_depth=True,
        vary_bedrock_vs=True,
    )
    profs = [generate_tts_randomized_profile_full(cfg, np.random.default_rng(s), vs_base=vs_soil) for s in range(1, 101)]
    depths = np.array([p.interface_depth for p in profs])
    bed_vs = np.array([p.vs_depth[-1] for p in profs])
    corr = float(np.corrcoef(np.log(depths), np.log(bed_vs))[0, 1])
    assert corr > 0.25, f"Expected positive Passeri depth-Vs correlation, got {corr:.3f}"


def test_pretell_zero_window_matches_single_column():
    freq = np.geomspace(0.2, 8.0, 40)
    vs_2d = np.full((35, 100), 1000.0)
    vs_2d[:20, :] = 220.0
    tf_single = _eval_column_outcrop_tf(freq, vs_2d[:, 50], rock_vs_cut=760.0, f1=0.5, f2=5.0, dz=1.0)
    tf_pretell0 = run_pretell_window_station(
        freq=freq, vs_2d=vs_2d, x_m=50.0, window_m=0.0, rock_vs_cut=760.0, f1=0.5, f2=5.0, n_samples=200, dz=1.0
    )
    assert np.allclose(tf_single, tf_pretell0, rtol=1e-6, atol=1e-6)


def test_dmult_reduces_peak_and_matches_unity():
    freq = np.geomspace(0.2, 8.0, 40)
    rock_col = np.full(35, 1000.0)
    tf_rock = run_dmult_station(freq=freq, vs_col=rock_col, rock_vs_cut=760.0, f1=0.5, f2=5.0, dz=1.0)
    assert np.allclose(tf_rock, 1.0, rtol=1e-6, atol=1e-6)

    soil_col = np.full(35, 1000.0)
    soil_col[:20] = 220.0
    tf_1x = _eval_column_outcrop_tf(freq, soil_col, rock_vs_cut=760.0, f1=0.5, f2=5.0, dz=1.0)
    tf_dmult_1x = run_dmult_station(
        freq=freq, vs_col=soil_col, rock_vs_cut=760.0, f1=0.5, f2=5.0, dz=1.0, multiplier=1.0
    )
    assert np.allclose(tf_1x, tf_dmult_1x, rtol=1e-6, atol=1e-6)

    tf_dmult = run_dmult_station(freq=freq, vs_col=soil_col, rock_vs_cut=760.0, f1=0.5, f2=5.0, dz=1.0, multiplier=3.0)
    assert np.max(tf_dmult) < np.max(tf_1x), "D_mult (3x damping) must attenuate resonance peak"
