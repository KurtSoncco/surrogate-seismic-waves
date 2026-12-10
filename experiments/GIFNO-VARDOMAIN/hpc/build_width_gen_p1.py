#!/usr/bin/env python3
"""Build Part 1 clean unconfounded width-generalization (50–1500 m) 2-layer horizontal IID manifest.

Generates 31 OpenSees tasks strictly focused on 2-layer horizontal variable-soil domains:
  * 6 IID-parameterized 2-layer horizontal masters (Vs1 over H, uniform bedrock Vs2 over 10 m,
    Q(Vs) Rayleigh damping with f1 = min(f0, 3.0) and f2 = 10.0 Hz, lognormal random field with
    CoV in [0.14, 0.28]) x 5 paired centered crops W in {50, 100, 250, 1000, 1500} m from
    master_lx_m = 1500 m -> 30 paired tasks.
  * 1 stratified 1D control (W = 100 m, CoV = 0.0) to verify zero-error outcrop calibration
    across both Mid and High bands -> 31 tasks total.

Uses dt_s = 0.01 s with f2 = 10.0 Hz to eliminate the dt = 0.02 s trapezoidal acceleration-
integration roll-off in run_sections.py while preserving the exact Part 1 IID Rayleigh curve.
Each run adds 500 m free-field absorbing pads per side during the OpenSees solve, which are
strictly stripped before packing/scoring so zero buffer columns ever enter geometry evaluation.
"""

from __future__ import annotations

import sys
from pathlib import Path

CASE7A_DIR = Path(__file__).resolve().parents[2] / "case7a"
if str(CASE7A_DIR) not in sys.path:
    sys.path.insert(0, str(CASE7A_DIR))

from section_generator import section_field, write_rows  # noqa: E402

MASTERS = [
    # (master_id, H_m, Vs1_mps, Vs2_mps, CoV, rH_m, aHV, seed)
    ("wg_m0", 40.0, 200.0, 1100.0, 0.20, 35.0, 18.0, 7101),
    ("wg_m1", 30.0, 150.0, 950.0, 0.25, 25.0, 15.0, 7102),
    ("wg_m2", 60.0, 240.0, 1250.0, 0.18, 50.0, 22.0, 7103),
    ("wg_m3", 22.0, 175.0, 1050.0, 0.28, 20.0, 12.0, 7104),
    ("wg_m4", 45.0, 290.0, 1350.0, 0.14, 60.0, 25.0, 7105),
    ("wg_m5", 35.0, 185.0, 1150.0, 0.26, 15.0, 15.0, 7106),
]
WIDTHS_M = (50.0, 100.0, 250.0, 1000.0, 1500.0)


def make_row(
    sample_id: str,
    master_id: str,
    w_m: float,
    h_m: float,
    vs1: float,
    vs2: float,
    cov: float,
    rh_m: float,
    ahv: float,
    seed: int,
    *,
    master_lx_m: float = 1500.0,
) -> dict:
    f0 = vs1 / (4.0 * h_m)
    # Exact Part 1 IID Rayleigh curve (f1 = min(f0, 3.0), f2 = 10.0 Hz)
    # with dt_s = 0.01 s to eliminate the dt = 0.02 s trapezoidal integration roll-off.
    f1 = min(f0, 3.0)
    f2 = 10.0
    duration_s = 50.0 if f0 < 1.0 else 30.0
    depth_m = h_m + 10.0
    return {
        "sample_id": sample_id,
        "split": "test",
        "stratum": f"width_gen_{int(w_m)}m",
        "group_id": master_id,
        "master_id": master_id,
        "master_lx_m": float(master_lx_m),
        "lx_m": float(w_m),
        "depth_m": float(depth_m),
        "min_soil_m": float(h_m),
        "soil_thickness_m": float(h_m),
        "vs_surface_mps": float(vs1),
        "vs_contact_mps": float(vs1),
        "gradient_power": 1.0,
        "layer_split_frac": 0.5,
        "rock_vs_min_mps": float(vs2),
        "rock_vs_max_mps": float(vs2),
        "n_rock_bands": 1,
        "rock_top_m": float(h_m),
        "zeta_soil": 0.025,
        "zeta_rock_frac": 0.20,
        "zeta_rock": 0.005,
        "feature": 0,
        "feature_name": "flat",
        "feature_x_frac": 0.5,
        "feature_width_m": 100.0,
        "feature_dh_m": 0.0,
        "trough_depth_m": 0.0,
        "left_slope_deg": 0.0,
        "right_slope_deg": 0.0,
        "extra_features": "[]",
        "soil_fill": "homogeneous",
        "damping_family": "qvs",
        "f0_flat_hz": float(f0),
        "rayleigh_f1_hz": float(f1),
        "rayleigh_f2_hz": float(f2),
        "motion_freq_hz": 3.0,
        "duration_s": float(duration_s),
        "dt_s": 0.01,
        "hx_m": 1.0,
        "vs_cov": float(cov),
        "field_seed": int(seed),
        "vs_corr_h_m": float(rh_m),
        "vs_corr_aniso": float(ahv),
    }


def main() -> None:
    out_csv = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parent / "width_gen_p1.csv"
    )
    rows: list[dict] = []
    for mid, h_m, vs1, vs2, cov, rh_m, ahv, seed in MASTERS:
        for w_m in WIDTHS_M:
            sid = f"{mid}_w{int(w_m):04d}m"
            rows.append(make_row(sid, mid, w_m, h_m, vs1, vs2, cov, rh_m, ahv, seed))

    # Add 1D stratified calibration control at W = 100 m (CoV = 0.0)
    rows.append(
        make_row(
            "wg_ctrl_cov0_w0100m",
            "wg_ctrl",
            100.0,
            35.0,
            200.0,
            1100.0,
            0.0,
            35.0,
            18.0,
            7199,
            master_lx_m=500.0,
        )
    )
    write_rows(rows, out_csv)

    # Sanity-check every generated interior field before OpenSees submission
    for r in rows:
        vs, _ze, rock = section_field(r)
        assert vs.shape == (int(r["depth_m"]), int(r["lx_m"])), f"Bad shape {vs.shape} for {r['sample_id']}"
        soil_rows = int(r["soil_thickness_m"])
        assert not rock[:soil_rows].any() and rock[soil_rows:].all(), f"Bad 2-layer contact for {r['sample_id']}"
    print(f"Verified and wrote {len(rows)} clean dt=0.01s, f2=10Hz 2-layer horizontal rows -> {out_csv}")


if __name__ == "__main__":
    main()
