#!/usr/bin/env python3
"""Generate Part 2 Steep-Dipping & Pinch-Out Wedge benchmark manifest (f2 = 10.0 Hz, dt = 0.01 s).

Supplements (does NOT modify or replace) existing `ood_dipping` (`|theta| < 3 deg`, 21-33 m bedrock).
Generates two complementary suites compatible with `section_generator.py`, `run_sections.py`, and
`data.py`:
  1. Controlled Steep-Dipping Sweep (`ramp` contact):
     theta in {3, 6, 10, 15, 25} deg x {left_to_right, right_to_left} x CoV in {0.0, 0.20} (20 rows),
     H_min = 20 m, H_max = 60 m, fixed 10 m bedrock (depth_m = 70 m).
  2. Pinch-Out Sedimentary Wedges:
     H_max in {40, 60, 80} m -> H_min in {0, 5, 10} m across theta in {6, 10, 15, 25} deg
     for both asymmetric single-wedge (`ramp`) and symmetric double-wedge/valley (`trapezoid`)
     geometries (72 rows), fixed 10 m bedrock (depth_m = H_max + 10 m).

All rows enforce:
  - Fixed 10 m bedrock beneath the deepest soil column (`depth_m = H_max + 10.0`)
  - Explicit `min_soil_m = float(H_min)` (including 0.0 for outcropping wedges)
  - `f0_flat_hz = vs_eff / (4.0 * H_max)` and `rayleigh_f1_hz = min(max(f0_flat_hz, 0.2), 3.0)`
  - `rayleigh_f2_hz = 10.0`, `dt_s = 0.01`, `hx_m = 1.0`, `damping_family = "qvs"`
  - Anti-clamping `lx_m` and `feature_width_m` sizing verified against `contact_depth(row, x)`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = VARDOMAIN_DIR.parents[1]
CASE7A_DIR = REPO_ROOT / "experiments" / "case7a"
for _p in (str(VARDOMAIN_DIR), str(CASE7A_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(CASE7A_DIR))

from section_generator import DZ_M, FEATURES, contact_depth, read_rows, section_field, write_rows  # noqa: E402

DEFAULT_OUT = VARDOMAIN_DIR / "sections" / "part2_f2_10hz" / "steep_dipping_wedge_p2.csv"

BEDROCK_THICKNESS_M = 10.0
VS_SOIL_DEFAULT = 200.0
VS_ROCK_DEFAULT = 1100.0
RH_DEFAULT = 40.0
AHV_DEFAULT = 18.0

STEEP_ANGLES_DEG = (3.0, 6.0, 10.0, 15.0, 25.0)
WEDGE_ANGLES_DEG = (6.0, 10.0, 15.0, 25.0)
WEDGE_H_MAX_M = (40.0, 60.0, 80.0)
WEDGE_H_MIN_M = (0.0, 5.0, 10.0)


def _choose_lx_for_span(required_span_m: float, min_margin_each_side_m: float = 100.0) -> float:
    """Pick a clean domain width in [500, 2000] m so the feature fits with flank margins."""
    needed = required_span_m + 2.0 * min_margin_each_side_m
    for candidate in (500.0, 750.0, 1000.0, 1250.0, 1500.0, 2000.0):
        if candidate >= needed:
            return candidate
    raise ValueError(f"Feature span {required_span_m:.1f} m exceeds 2000 m domain budget")


def _base_row(
    *,
    sample_id: str,
    split: str,
    stratum: str,
    group_id: str,
    lx_m: float,
    h_min_m: float,
    h_max_m: float,
    soil_thickness_m: float,
    feature_name: str,
    feature_width_m: float,
    feature_dh_m: float,
    trough_depth_m: float,
    left_slope_deg: float,
    right_slope_deg: float,
    vs_soil: float = VS_SOIL_DEFAULT,
    vs_rock: float = VS_ROCK_DEFAULT,
    cov: float = 0.0,
    field_seed: int = 0,
    dip_deg: float = 0.0,
    dip_direction: str = "symmetric",
    geometry_type: str = "",
) -> dict:
    depth_m = float(h_max_m) + BEDROCK_THICKNESS_M
    f0 = float(vs_soil) / (4.0 * float(h_max_m))
    f1 = min(max(f0, 0.2), 3.0)
    duration_s = 50.0 if f0 < 1.0 else 30.0
    return {
        "sample_id": sample_id,
        "split": split,
        "stratum": stratum,
        "group_id": group_id,
        "lx_m": float(lx_m),
        "depth_m": depth_m,
        "min_soil_m": float(h_min_m),
        "soil_thickness_m": float(soil_thickness_m),
        "vs_surface_mps": float(vs_soil),
        "vs_contact_mps": float(vs_soil),
        "gradient_power": 1.0,
        "layer_split_frac": 0.5,
        "rock_vs_min_mps": float(vs_rock),
        "rock_vs_max_mps": float(vs_rock),
        "n_rock_bands": 1,
        "rock_top_m": float(h_max_m),
        "zeta_soil": 0.025,
        "zeta_rock_frac": 0.20,
        "zeta_rock": 0.005,
        "feature": FEATURES.index(feature_name),
        "feature_name": feature_name,
        "feature_x_frac": 0.5,
        "feature_width_m": float(feature_width_m),
        "feature_dh_m": float(feature_dh_m),
        "trough_depth_m": float(trough_depth_m),
        "left_slope_deg": float(left_slope_deg),
        "right_slope_deg": float(right_slope_deg),
        "extra_features": "[]",
        "soil_fill": "homogeneous",
        "damping_family": "qvs",
        "f0_flat_hz": f0,
        "rayleigh_f1_hz": f1,
        "rayleigh_f2_hz": 10.0,
        "motion_freq_hz": 3.0,
        "duration_s": float(duration_s),
        "dt_s": 0.01,
        "hx_m": 1.0,
        "vs_cov": float(cov),
        "field_seed": int(field_seed),
        "vs_corr_h_m": RH_DEFAULT,
        "vs_corr_aniso": AHV_DEFAULT,
        "h_min_m": float(h_min_m),
        "h_max_m": float(h_max_m),
        "dip_deg": float(dip_deg),
        "dip_direction": dip_direction,
        "geometry_type": geometry_type,
    }


def verify_row_geometry(row: dict) -> float:
    """Assert fixed 10 m bedrock, zero clamping, finite Vs, and exact target dip angle."""
    lx = float(row["lx_m"])
    depth = float(row["depth_m"])
    h_min = float(row["h_min_m"])
    h_max = float(row["h_max_m"])
    target_deg = float(row["dip_deg"])
    target_tan = float(np.tan(np.deg2rad(target_deg)))

    assert abs((depth - h_max) - BEDROCK_THICKNESS_M) < 1e-9, (
        f"{row['sample_id']}: expected 10 m bedrock, got {depth - h_max}"
    )
    assert float(row["min_soil_m"]) == h_min
    assert float(row["rayleigh_f2_hz"]) == 10.0
    assert float(row["dt_s"]) == 0.01
    assert float(row["hx_m"]) == 1.0
    assert str(row["damping_family"]) == "qvs"
    assert float(row["rayleigh_f1_hz"]) <= 3.0

    nx = int(round(lx / DZ_M))
    x = (np.arange(nx) + 0.5) * DZ_M
    h = contact_depth(row, x)
    assert np.isfinite(h).all()
    assert abs(float(h.min()) - h_min) <= 0.5, f"{row['sample_id']}: h.min={h.min()} vs {h_min}"
    assert abs(float(h.max()) - h_max) <= 0.5, f"{row['sample_id']}: h.max={h.max()} vs {h_max}"

    # Verify realized wall slope inside the sloping segment without silent clamping
    dh_dx = np.abs(np.diff(h) / DZ_M)
    tol = max(0.015 * target_tan, 0.005)
    # Check cells that are strictly in the sloping wall (above min and below max)
    sloping = (h[:-1] > h_min + 0.5) & (h[:-1] < h_max - 0.5) & (h[1:] > h_min + 0.5) & (h[1:] < h_max - 0.5)
    assert np.any(sloping), f"{row['sample_id']}: no interior sloping cells found"
    realized_tan = float(np.median(dh_dx[sloping]))
    assert abs(realized_tan - target_tan) <= tol, (
        f"{row['sample_id']}: realized tan={realized_tan:.5f} != target tan={target_tan:.5f} "
        f"(theta={np.rad2deg(np.arctan(realized_tan)):.2f} deg vs {target_deg:.2f} deg)"
    )

    if row["feature_name"] == "trapezoid":
        half_w = 0.5 * float(row["feature_width_m"])
        req_run = abs(float(row["trough_depth_m"])) / target_tan
        assert half_w * 0.9 >= req_run - 1e-6, (
            f"{row['sample_id']}: trapezoid clamping risk 0.5*W*0.9={half_w*0.9:.2f} < run={req_run:.2f}"
        )

    vs, zeta, rock = section_field(row)
    assert vs.shape == (int(round(depth)), nx)
    assert np.isfinite(vs).all() and np.isfinite(zeta).all()
    assert float(vs.min()) >= 50.0
    # Bottom 10 rows beneath deepest soil must be pure bedrock
    assert rock[-int(BEDROCK_THICKNESS_M) :, :].all(), f"{row['sample_id']}: bottom 10 m is not pure bedrock"
    return float(np.rad2deg(np.arctan(realized_tan)))


def build_rows(seed: int = 8100) -> list[dict]:
    """Build the Steep-Dipping & Wedge Part 2 benchmark rows."""
    rows: list[dict] = []

    # 1. Controlled Steep-Dipping Sweep: theta in {3, 6, 10, 15, 25} deg x {left_to_right, right_to_left} x CoV in {0.0, 0.20}
    h_min_dip = 20.0
    h_max_dip = 60.0
    dh_dip = h_max_dip - h_min_dip
    for i_t, theta in enumerate(STEEP_ANGLES_DEG):
        w_ramp = dh_dip / float(np.tan(np.deg2rad(theta)))
        lx_m = _choose_lx_for_span(w_ramp, min_margin_each_side_m=150.0)
        for direction in ("left_to_right", "right_to_left"):
            if direction == "left_to_right":
                soil_0 = h_min_dip
                feat_dh = +dh_dip
                dtag = "ltr"
            else:
                soil_0 = h_max_dip
                feat_dh = -dh_dip
                dtag = "rtl"
            for cov in (0.0, 0.20):
                ctag = "cov00" if cov == 0.0 else "cov20"
                fseed = (seed + i_t * 10 + (0 if dtag == "ltr" else 1)) if cov > 0.0 else 0
                sid = f"sdw_dip_t{int(theta):02d}_{dtag}_{ctag}"
                rows.append(
                    _base_row(
                        sample_id=sid,
                        split="ood_steep_dip",
                        stratum="steep_dip_sweep",
                        group_id=f"dip_t{int(theta):02d}_{dtag}",
                        lx_m=lx_m,
                        h_min_m=h_min_dip,
                        h_max_m=h_max_dip,
                        soil_thickness_m=soil_0,
                        feature_name="ramp",
                        feature_width_m=w_ramp,
                        feature_dh_m=feat_dh,
                        trough_depth_m=0.0,
                        left_slope_deg=0.0,
                        right_slope_deg=0.0,
                        cov=cov,
                        field_seed=fseed,
                        dip_deg=theta,
                        dip_direction=direction,
                        geometry_type="steep_dip_ramp",
                    )
                )

    # 2. Pinch-Out Sedimentary Wedges: H_max in {40, 60, 80} -> H_min in {0, 5, 10} across theta in {6, 10, 15, 25}
    for h_max in WEDGE_H_MAX_M:
        for h_min in WEDGE_H_MIN_M:
            dh = h_max - h_min
            for theta in WEDGE_ANGLES_DEG:
                run = dh / float(np.tan(np.deg2rad(theta)))

                # 2a. Asymmetric single-wedge pinching out from H_max (left) to H_min (right)
                lx_single = _choose_lx_for_span(run, min_margin_each_side_m=150.0)
                sid_s = f"sdw_wedge1_h{int(h_max):02d}_e{int(h_min):02d}_t{int(theta):02d}"
                rows.append(
                    _base_row(
                        sample_id=sid_s,
                        split="ood_wedge",
                        stratum="pinch_out_single_wedge",
                        group_id=f"wedge_h{int(h_max):02d}_e{int(h_min):02d}_t{int(theta):02d}",
                        lx_m=lx_single,
                        h_min_m=h_min,
                        h_max_m=h_max,
                        soil_thickness_m=h_max,
                        feature_name="ramp",
                        feature_width_m=run,
                        feature_dh_m=-dh,
                        trough_depth_m=0.0,
                        left_slope_deg=0.0,
                        right_slope_deg=0.0,
                        cov=0.0,
                        field_seed=0,
                        dip_deg=theta,
                        dip_direction="right_to_left",
                        geometry_type="single_wedge",
                    )
                )

                # 2b. Symmetric double-wedge / trapezoidal valley: H_min flanks -> H_max floor -> H_min flanks
                # Ensure 0.5 * feature_width * 0.9 >= run => flat_bottom >= 0.30 * run (>= 80 m)
                flat_bottom = max(80.0, 0.30 * run)
                feat_w = 2.0 * run + flat_bottom
                lx_double = _choose_lx_for_span(feat_w, min_margin_each_side_m=120.0)
                sid_d = f"sdw_wedge2_h{int(h_max):02d}_e{int(h_min):02d}_t{int(theta):02d}"
                rows.append(
                    _base_row(
                        sample_id=sid_d,
                        split="ood_wedge",
                        stratum="pinch_out_double_wedge",
                        group_id=f"wedge_h{int(h_max):02d}_e{int(h_min):02d}_t{int(theta):02d}",
                        lx_m=lx_double,
                        h_min_m=h_min,
                        h_max_m=h_max,
                        soil_thickness_m=h_min,
                        feature_name="trapezoid",
                        feature_width_m=feat_w,
                        feature_dh_m=0.0,
                        trough_depth_m=dh,
                        left_slope_deg=theta,
                        right_slope_deg=theta,
                        cov=0.0,
                        field_seed=0,
                        dip_deg=theta,
                        dip_direction="symmetric",
                        geometry_type="double_wedge",
                    )
                )

    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=8100)
    args = ap.parse_args()

    rows = build_rows(seed=args.seed)
    write_rows(rows, args.out)
    parsed = read_rows(args.out)
    max_ang_err = 0.0
    for r in parsed:
        realized_deg = verify_row_geometry(r)
        max_ang_err = max(max_ang_err, abs(realized_deg - float(r["dip_deg"])))
    print(
        f"Verified and wrote {len(parsed)} Steep-Dipping & Wedge rows -> {args.out} "
        f"(max realized dip error = {max_ang_err:.3f} deg)",
        flush=True,
    )


if __name__ == "__main__":
    main()
