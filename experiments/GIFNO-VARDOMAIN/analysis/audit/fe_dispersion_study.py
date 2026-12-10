#!/usr/bin/env python3
"""Finite-element numerical dispersion floor study (Workstream A.1).

Generates and evaluates 9 mesh-refinement solves: 3 canonical 2D basins
(soft Vs=100 m/s, medium Vs=200 m/s, stiff Vs=330 m/s over Vs_rock=1000 m/s)
at three uniform cell sizes dx in {0.5, 1.0, 2.0} m (T = 100 s, MUMPS, 500 m pads).

Computes empirical FE dispersion error ``|log|TF_dx| - log|TF_0.5m||`` per
frequency band and vs points-per-wavelength ``PPW(f) = Vs_min / (f * dx)``,
then writes ``analysis/audit/fe_floor.json`` (consumed automatically by
``analysis/gates.py:noise_floor_log_l1()``).

Usage:
    # Step 1: Write the 9-row Savio manifest
    python fe_dispersion_study.py --write-manifest ../../sections/fe_floor_manifest.csv

    # Step 2 (after Savio MUMPS finishes): Compute fe_floor.json
    python fe_dispersion_study.py --analyze-dir "$SCRATCH/vardomain/fe_floor/h5"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

AUDIT_DIR = Path(__file__).resolve().parent
VARDOMAIN_DIR = AUDIT_DIR.parents[1]
CASE7A_DIR = VARDOMAIN_DIR.parents[1] / "experiments" / "case7a"
for p in (str(VARDOMAIN_DIR), str(CASE7A_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import section_generator as sg  # noqa: E402

BANDS = {"low": (0.1, 0.4), "mid": (0.4, 2.5), "high": (2.5, 10.0), "overall": (0.1, 10.0)}
CASES = (
    ("soft100", 100.0, 1000.0, 40.0),
    ("med200", 200.0, 1000.0, 50.0),
    ("stiff330", 330.0, 1000.0, 60.0),
)
DX_GRID = (0.5, 1.0, 2.0)


def build_manifest() -> list[dict]:
    """9-row mesh-refinement manifest (3 stiffnesses x 3 cell sizes, T=100 s)."""
    rows: list[dict] = []
    for name, vs_s, vs_r, depth_b in CASES:
        for dx in DX_GRID:
            f0 = vs_s / (4.0 * depth_b)
            f1 = max(0.2, f0)
            rows.append(
                {
                    "sample_id": f"fefloor_{name}_dx{str(dx).replace('.', 'p')}",
                    "case_name": name,
                    "group_id": f"fefloor_{name}",
                    "split": "audit",
                    "stratum": "fe_floor",
                    "lx_m": 1000.0,
                    "depth_m": 120.0,
                    "hx_m": float(dx),
                    "min_soil_m": 0.0,
                    "soil_thickness_m": 0.0,
                    "vs_surface_mps": float(vs_s),
                    "vs_contact_mps": float(vs_s),
                    "gradient_power": 1.0,
                    "rock_vs_min_mps": float(vs_r),
                    "rock_vs_max_mps": float(vs_r),
                    "n_rock_bands": 1,
                    "rock_top_m": 0.0,
                    "zeta_soil": 0.02,
                    "zeta_rock_frac": 0.25,
                    "zeta_rock": 0.005,
                    "feature": sg.FEATURES.index("trapezoid"),
                    "feature_name": "trapezoid",
                    "feature_x_frac": 0.5,
                    "feature_width_m": 500.0,
                    "feature_dh_m": 0.0,
                    "trough_depth_m": float(depth_b),
                    "left_slope_deg": 25.0,
                    "right_slope_deg": 25.0,
                    "extra_features": "[]",
                    "soil_fill": "homogeneous",
                    "damping_family": "explicit",
                    "f0_flat_hz": f0,
                    "rayleigh_f1_hz": f1,
                    "rayleigh_f2_hz": 3.0 * f1,
                    "motion_freq_hz": 3.0,
                    "duration_s": 100.0,
                    "vs_cov": 0.0,
                    "field_seed": 0,
                }
            )
    return rows


def analyze(h5_dir: Path, out_json: Path, *, ppw_threshold: float = 10.0) -> dict:
    """Measure empirical FE dispersion gap |log|TF_1.0m| - log|TF_0.5m|| per band."""
    from v3.extract_complex_tfs import extract_complex_from_h5

    freq = np.logspace(-1.0, 1.0, 1000)
    x_eval = np.arange(100.0, 901.0, 20.0)
    per_case: dict[str, dict] = {}
    band_diffs: dict[str, list[float]] = {b: [] for b in BANDS}
    ppw_curve: list[dict] = []

    for name, vs_s, _, _ in CASES:
        p_ref = h5_dir / f"fefloor_{name}_dx0p5.h5"
        p_1m = h5_dir / f"fefloor_{name}_dx1p0.h5"
        if not p_ref.is_file() or not p_1m.is_file():
            raise FileNotFoundError(f"Missing FE-floor H5 pair for {name}: {p_ref}, {p_1m}")
        ref = extract_complex_from_h5(p_ref, freq, x_query_m=x_eval, pad_m=500.0)
        cur = extract_complex_from_h5(p_1m, freq, x_query_m=x_eval, pad_m=500.0)
        log_ref = np.log(np.maximum(np.hypot(ref["tf_complex"][..., 0], ref["tf_complex"][..., 1]), 1e-6))
        log_cur = np.log(np.maximum(np.hypot(cur["tf_complex"][..., 0], cur["tf_complex"][..., 1]), 1e-6))
        diff = np.abs(log_cur - log_ref)

        f_res = min(10.0, vs_s / (ppw_threshold * 1.0))
        resolved = freq <= f_res
        case_bands: dict[str, float] = {}
        for bname, (lo, hi) in BANDS.items():
            m = (freq >= lo) & (freq <= hi) & resolved
            val = float(np.median(diff[:, m])) if np.any(m) else 0.0
            case_bands[bname] = val
            if np.any(m):
                band_diffs[bname].append(val)
        per_case[name] = {
            "vs_min_mps": vs_s,
            "f_res_hz_at_1m": f_res,
            "resolved_median_log_l1": case_bands,
            "unmasked_high_median_log_l1": float(np.median(diff[:, (freq >= 2.5) & (freq <= 10.0)])),
        }
        for ppw_lo, ppw_hi in ((4, 6), (6, 8), (8, 10), (10, 15), (15, 30)):
            ppw = vs_s / (freq * 1.0)
            m = (ppw >= ppw_lo) & (ppw < ppw_hi)
            if np.any(m):
                ppw_curve.append({
                    "case": name, "ppw_range": f"{ppw_lo}-{ppw_hi}",
                    "median_log_l1": float(np.median(diff[:, m])),
                })

    summary = {
        "status": "measured",
        "ppw_threshold": ppw_threshold,
        "bands": {b: float(np.median(vals)) if vals else 0.0 for b, vals in band_diffs.items()},
        "overall": float(np.median(band_diffs["overall"])) if band_diffs["overall"] else 0.0,
        "cases": per_case,
        "ppw_curve": ppw_curve,
    }
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote measured FE floor -> {out_json}: bands={summary['bands']}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-manifest", type=Path, default=None)
    ap.add_argument("--analyze-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=AUDIT_DIR / "fe_floor.json")
    ap.add_argument("--ppw-threshold", type=float, default=10.0)
    args = ap.parse_args()

    if args.write_manifest is not None:
        rows = build_manifest()
        sg.write_rows(rows, args.write_manifest)
        print(f"wrote {len(rows)} FE-floor refinement rows -> {args.write_manifest}")
    if args.analyze_dir is not None:
        analyze(args.analyze_dir, args.out_json, ppw_threshold=args.ppw_threshold)


if __name__ == "__main__":
    main()
