#!/usr/bin/env python3
"""Tier 2 Canonical Simplified Basin Primitives manifest (96 analytic 100 s sections).

Tests the core Nature AI4Science hypothesis: *can training on simplified
analytic geometries generalize zero-shot to real alluvial basins when the
simplified shapes span the governing 2D wave-scattering primitives?*

Zero real-site geometries are copied. Every row is a simple analytic primitive:
- 48 single canonical basins with outcropping bedrock flanks (H_flank = 0):
  24 1-layer homogeneous soil + 24 2-layer sharp-contact soil (incl. velocity
  inversions), spanning H/W in [0.03, 0.35], wall slopes 5-60 deg, Z2/Z1 in [2, 8],
  and widths 500-2000 m (trapezoid & cosine bowls).
- 16 canonical double-bowl / saddle valleys (H_flank = 0) teaching two-cavity
  lateral coupling.
- 16 paired monotone consistency twins (8 CoV pairs + 8 wall-slope pairs) to
  enable the ``monotone_pairs`` gate in G2.md.
- 16 strictly held-out ``ood_basin`` sharp-layered basins (replacing the
  near-zero-signal three-layer OOD benchmark).

    python generate_basin_corpus.py --out sections/canonical_basins_t2.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

CASE7A_DIR = Path(__file__).resolve().parents[1] / "case7a"
if str(CASE7A_DIR) not in sys.path:
    sys.path.insert(0, str(CASE7A_DIR))

import section_generator as sg  # noqa: E402

DURATION_S = 100.0
DEPTH_M = 160.0
WIDTHS_M = (500.0, 1000.0, 1500.0, 2000.0)


def _make_basin_row(
    rng: np.random.Generator,
    sample_id: str,
    *,
    lx_m: float,
    stratum: str,
    group_id: str,
    split: str,
    soil_fill: str,
    kind: str,
    double_bowl: bool = False,
    cov: float = 0.0,
    field_seed: int = 0,
    slope_override: tuple[float, float] | None = None,
) -> dict:
    # Outcropping bedrock flanks: baseline soil_thickness_m = 0, min_soil_m = 0!
    vs_soil = float(rng.uniform(140.0, 340.0))
    # Impedance contrast Vs_rock / Vs_soil in [2.5, 7.5], capped inside [800, 2400] m/s.
    ratio = float(rng.uniform(2.5, 7.5))
    vs_rock = float(np.clip(vs_soil * ratio, 800.0, 2400.0))

    if soil_fill == "two_layer":
        # 25% of two-layer cases include a realistic velocity inversion (stiff crust over soft clay).
        if rng.random() < 0.25:
            vs_lower = float(np.clip(vs_soil * rng.uniform(0.60, 0.85), 110.0, 320.0))
        else:
            vs_lower = float(np.clip(vs_soil * rng.uniform(1.30, 2.20), vs_soil + 40.0, 0.70 * vs_rock))
        layer_split = float(rng.uniform(0.30, 0.65))
    else:
        vs_lower = vs_soil
        layer_split = 0.50

    # Basin width occupies 35% to 70% of interior so rock flanks appear on both sides.
    if double_bowl:
        w1 = float(rng.uniform(0.22 * lx_m, 0.34 * lx_m))
        w2 = float(rng.uniform(0.20 * lx_m, 0.32 * lx_m))
        x1 = float(rng.uniform(0.25, 0.35))
        x2 = float(rng.uniform(0.65, 0.75))
        h1 = float(np.clip(w1 * rng.uniform(0.05, 0.28), 20.0, 110.0))
        h2 = float(np.clip(w2 * rng.uniform(0.05, 0.28), 15.0, 95.0))
        sl1, sr1 = float(rng.uniform(8.0, 55.0)), float(rng.uniform(8.0, 55.0))
        sl2, sr2 = float(rng.uniform(8.0, 55.0)), float(rng.uniform(8.0, 55.0))
        extra = [
            {
                "feature": sg.FEATURES.index(kind),
                "feature_x_frac": x2,
                "feature_width_m": w2,
                "feature_dh_m": 0.0,
                "trough_depth_m": h2,
                "left_slope_deg": sl2,
                "right_slope_deg": sr2,
            }
        ]
        basin_w, basin_h, x_frac, sl, sr = w1, h1, x1, sl1, sr1
        max_h = max(h1, h2)
    else:
        basin_w = float(rng.uniform(0.35 * lx_m, 0.70 * lx_m))
        # Aspect ratio H / W_basin in [0.04, 0.32] (Bard & Bouchon 2D resonance regime).
        basin_h = float(np.clip(basin_w * rng.uniform(0.04, 0.32), 20.0, 115.0))
        x_frac = float(rng.uniform(0.42, 0.58))
        if slope_override is not None:
            sl, sr = float(slope_override[0]), float(slope_override[1])
        else:
            sl = float(rng.uniform(6.0, 58.0))
            sr = sl if rng.random() < 0.4 else float(rng.uniform(6.0, 58.0))
        extra = []
        max_h = basin_h

    zeta_soil = float(np.exp(rng.uniform(np.log(0.008), np.log(0.045))))
    zeta_rock = float(max(0.0025, zeta_soil * rng.uniform(0.10, 0.40)))
    vs_eff = 0.5 * (vs_soil + vs_lower)
    f0 = float(np.clip(vs_eff / (4.0 * max(max_h, 1.0)), 0.25, 4.0))
    f1 = max(0.2, f0)
    family = "explicit" if rng.random() < 0.35 else "qvs"

    return {
        "sample_id": sample_id,
        "split": split,
        "stratum": stratum,
        "group_id": group_id,
        "lx_m": float(lx_m),
        "depth_m": DEPTH_M,
        "min_soil_m": 0.0,
        "soil_thickness_m": 0.0,  # H = 0 outcropping rock flanks!
        "vs_surface_mps": vs_soil,
        "vs_contact_mps": vs_lower,
        "gradient_power": 1.0,
        "layer_split_frac": layer_split,
        "rock_vs_min_mps": vs_rock,
        "rock_vs_max_mps": vs_rock,
        "n_rock_bands": 1,
        "rock_top_m": 0.0,
        "zeta_soil": zeta_soil,
        "zeta_rock_frac": zeta_rock / zeta_soil,
        "zeta_rock": zeta_rock,
        "feature": sg.FEATURES.index(kind),
        "feature_name": kind,
        "feature_x_frac": x_frac,
        "feature_width_m": basin_w,
        "feature_dh_m": 0.0,
        "trough_depth_m": basin_h,
        "left_slope_deg": sl,
        "right_slope_deg": sr,
        "extra_features": json.dumps(extra),
        "soil_fill": soil_fill,
        "damping_family": family,
        "f0_flat_hz": f0,
        "rayleigh_f1_hz": f1,
        "rayleigh_f2_hz": 3.0 * f1,
        "motion_freq_hz": sg.MOTION_FREQ_HZ,
        "duration_s": DURATION_S,
        "vs_cov": float(cov),
        "field_seed": int(field_seed),
        "vs_corr_h_m": 50.0,
        "vs_corr_aniso": 10.0,
    }


def build(seed: int = 2026) -> list[dict]:
    """Generate the 96-section Tier 2 canonical simplified basin corpus."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    idx = 0

    def next_id(prefix: str = "cb2") -> str:
        nonlocal idx
        sid = f"{prefix}_{idx:04d}"
        idx += 1
        return sid

    # 1. 48 single canonical basins with H=0 rock flanks (24 1-layer + 24 2-layer).
    for fill in ("homogeneous", "two_layer"):
        for w in WIDTHS_M:
            for k in range(6):
                kind = "trapezoid" if (k % 2 == 0) else "trough"
                sid = next_id()
                split = "val" if k == 5 else "train"
                cov = 0.0 if k < 4 else float(rng.uniform(0.08, 0.20))
                rows.append(
                    _make_basin_row(
                        rng, sid, lx_m=w, stratum=f"canon_{fill}", group_id=sid,
                        split=split, soil_fill=fill, kind=kind, cov=cov,
                        field_seed=int(rng.integers(1, 2**31)) if cov > 0 else 0,
                    )
                )

    # 2. 16 canonical double-bowl / saddle valleys (H=0 rock flanks).
    for w in (1000.0, 1500.0, 2000.0, 2000.0):
        for k in range(4):
            fill = "homogeneous" if (k % 2 == 0) else "two_layer"
            kind = "trapezoid" if (k < 2) else "trough"
            sid = next_id()
            split = "val" if k == 3 else "train"
            rows.append(
                _make_basin_row(
                    rng, sid, lx_m=w, stratum="canon_double_bowl", group_id=sid,
                    split=split, soil_fill=fill, kind=kind, double_bowl=True,
                )
            )

    # 3. 16 paired monotone consistency twins (4 CoV pairs + 4 wall-slope pairs = 16 rows).
    for k in range(4):
        w = WIDTHS_M[k % len(WIDTHS_M)]
        gid = f"mono_cov_{k:02d}"
        base = _make_basin_row(
            rng, next_id("mono"), lx_m=w, stratum="monotone_cov", group_id=gid,
            split="val", soil_fill="homogeneous", kind="trapezoid", cov=0.0, field_seed=0,
        )
        twin = dict(base, sample_id=next_id("mono"), vs_cov=0.18, field_seed=int(rng.integers(1, 2**31)))
        rows.extend((base, twin))

    for k in range(4):
        w = WIDTHS_M[k % len(WIDTHS_M)]
        gid = f"mono_slope_{k:02d}"
        shallow = _make_basin_row(
            rng, next_id("mono"), lx_m=w, stratum="monotone_slope", group_id=gid,
            split="val", soil_fill="homogeneous", kind="trapezoid", slope_override=(10.0, 10.0),
        )
        steep = dict(shallow, sample_id=next_id("mono"), left_slope_deg=42.0, right_slope_deg=42.0)
        rows.extend((shallow, steep))

    # 4. 16 strictly held-out high-signal sharp-layered OOD basins (replaces zero-signal 3-layer test).
    for w in WIDTHS_M:
        for k in range(4):
            fill = "two_layer" if (k % 2 == 0) else "homogeneous"
            kind = "trapezoid" if (k < 2) else "trough"
            sid = next_id("oodb")
            rows.append(
                _make_basin_row(
                    rng, sid, lx_m=w, stratum="ood_sharp_basin", group_id=sid,
                    split="ood_basin", soil_fill=fill, kind=kind, double_bowl=(k == 3),
                )
            )

    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = build(args.seed)
    sg.write_rows(rows, args.out)
    by_split: dict[str, int] = {}
    for r in rows:
        by_split[r["split"]] = by_split.get(r["split"], 0) + 1
    print(f"wrote {len(rows)} canonical simplified basin rows (T={DURATION_S:g}s) -> {args.out} | splits={by_split}")


if __name__ == "__main__":
    main()
