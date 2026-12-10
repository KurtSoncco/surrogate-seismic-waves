#!/usr/bin/env python3
"""Build clean Part 2 Rayleigh f2 = 10.0 Hz, dt = 0.01 s manifests for all ~410+ non-horizontal sections.

Transforms existing f2 = 3 * f1 manifests without mutating the source CSVs:
  1. manifold150.csv (312 rows) -> manifold150_f2_10hz.csv (flags 301 solved man_* IDs via was_solved_301)
  2. manifold150_wide.csv (34 rows) -> manifold150_wide_f2_10hz.csv (flags was_solved_301)
  3. canonical_basins_t2.csv (96 rows) -> canonical_basins_t2_f2_10hz.csv (flags 43 locally cached via is_cached_local_43)
  4. experiments/case7a/sections/round0.csv (64 rows) -> case7_round0_f2_10hz.csv
  5. External real cross-sections (ti, nice, nice_pey) -> external_sections_f2_10hz.csv

Every transformed section manifest preserves all section_generator.read_rows required columns and
each row's original damping_family ('qvs' or 'explicit'), while enforcing:
  - rayleigh_f2_hz = 10.0
  - dt_s = 0.01
  - rayleigh_f1_hz = min(float(rayleigh_f1_hz), 3.0)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = VARDOMAIN_DIR.parents[1]
CASE7A_DIR = REPO_ROOT / "experiments" / "case7a"
for _p in (str(VARDOMAIN_DIR), str(CASE7A_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from case7_crops import qvs_xi, soil_quarter_wave_hz  # noqa: E402
from section_generator import read_rows, write_rows  # noqa: E402

F2_HZ = 10.0
F1_CAP_HZ = 3.0
DT_S = 0.01

DEFAULT_SECTIONS_DIR = VARDOMAIN_DIR / "sections" / "part2_f2_10hz"
DEFAULT_CACHE_SECTIONS = REPO_ROOT / "data" / "vardomain" / "cache_t2" / "sections"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _solved_ids(cache_sections_dir: Path, prefix: str) -> set[str]:
    if not cache_sections_dir.is_dir():
        return set()
    return {p.stem[len(prefix) :] for p in cache_sections_dir.glob(f"{prefix}*.npz")}


def _transform_section_rows(
    src_csv: Path,
    *,
    duration_s: float | None = None,
    flag_col: str | None = None,
    flagged_ids: set[str] | None = None,
    default_damping_family: str = "explicit",
) -> list[dict]:
    """Read raw CSV rows and transform Rayleigh f2=10 Hz, dt=0.01 s while preserving all columns."""
    with src_csv.open("r", newline="") as fh:
        raw_rows = list(csv.DictReader(fh))

    out: list[dict] = []
    for raw in raw_rows:
        row = dict(raw)
        f1_orig = float(row["rayleigh_f1_hz"])
        row["rayleigh_f1_hz"] = min(f1_orig, F1_CAP_HZ)
        row["rayleigh_f2_hz"] = F2_HZ
        row["dt_s"] = DT_S
        if duration_s is not None:
            row["duration_s"] = float(duration_s)
        elif not row.get("duration_s"):
            row["duration_s"] = 50.0
        if not row.get("damping_family"):
            row["damping_family"] = default_damping_family
        if flag_col is not None:
            sid = str(row["sample_id"])
            row[flag_col] = 1 if (flagged_ids is not None and sid in flagged_ids) else 0
        out.append(row)
    return out


def build_external_manifest() -> list[dict]:
    """Build registry manifest for the 3 external real cross-sections at f2=10.0 Hz, dt=0.01 s."""
    grids_dir = VARDOMAIN_DIR / "external" / "grids"
    specs = [
        {
            "site": "ti",
            "sample_id": "ti_center",
            "grid_path": grids_dir / "ti_center_vs.npz",
            "rock_op": ">",
            "rock_threshold_mps": 760.0,
            "soil_vs_max_mps": 760.0,
        },
        {
            "site": "nice",
            "sample_id": "nice",
            "grid_path": grids_dir / "nice_vs.npz",
            "rock_op": ">=",
            "rock_threshold_mps": 1399.0,
            "soil_vs_max_mps": 300.0,
        },
        {
            "site": "nice_pey",
            "sample_id": "nice_pey",
            "grid_path": grids_dir / "nice_pey" / "section_1500.npz",
            "rock_op": ">=",
            "rock_threshold_mps": 999.0,
            "soil_vs_max_mps": 999.0,
        },
    ]

    rows: list[dict] = []
    for spec in specs:
        gp: Path = spec["grid_path"]
        blob = np.load(gp)
        vs = np.asarray(blob["vs"], dtype=np.float64)
        thr = float(spec["rock_threshold_mps"])
        rock = (vs > thr) if spec["rock_op"] == ">" else (vs >= thr)
        soil_mask = vs <= float(spec["soil_vs_max_mps"])
        deepest = int(np.argmax(soil_mask.sum(axis=0)))
        f0 = float(soil_quarter_wave_hz(vs[:, deepest], float(spec["soil_vs_max_mps"])))
        f1 = min(max(0.2, f0), F1_CAP_HZ)
        xi_soil, xi_rock = qvs_xi(vs, rock)
        rows.append(
            {
                "site": spec["site"],
                "sample_id": spec["sample_id"],
                "grid_relpath": str(gp.relative_to(REPO_ROOT)),
                "source_sha256": _sha256(gp),
                "depth_m": float(vs.shape[0]),
                "lx_m": float(vs.shape[1]),
                "pad_m": 500.0,
                "soil_thickness_m": float(soil_mask[:, deepest].sum()),
                "rock_op": spec["rock_op"],
                "rock_threshold_mps": thr,
                "damping_family": "qvs",
                "zeta_soil": float(xi_soil),
                "zeta_rock": float(xi_rock),
                "f0_hz": f0,
                "rayleigh_f1_hz": f1,
                "rayleigh_f2_hz": F2_HZ,
                "motion_freq_hz": 3.0,
                "dt_s": DT_S,
                "duration_s": 100.0,
                "hx_m": 1.0,
            }
        )
    return rows


def build_all(out_dir: Path = DEFAULT_SECTIONS_DIR, cache_sections_dir: Path = DEFAULT_CACHE_SECTIONS) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    man_solved = _solved_ids(cache_sections_dir, "manifold__")
    canon_cached = _solved_ids(cache_sections_dir, "canon__")

    outputs: dict[str, Path] = {}

    # 1. manifold150 (312 rows, 301 solved flagged)
    man_rows = _transform_section_rows(
        VARDOMAIN_DIR / "sections" / "manifold150.csv",
        duration_s=50.0,
        flag_col="was_solved_301",
        flagged_ids=man_solved,
    )
    p_man = write_rows(man_rows, out_dir / "manifold150_f2_10hz.csv")
    outputs["manifold150"] = p_man

    # 2. manifold150_wide (34 rows)
    wide_rows = _transform_section_rows(
        VARDOMAIN_DIR / "sections" / "manifold150_wide.csv",
        duration_s=50.0,
        flag_col="was_solved_301",
        flagged_ids=man_solved,
    )
    p_wide = write_rows(wide_rows, out_dir / "manifold150_wide_f2_10hz.csv")
    outputs["manifold150_wide"] = p_wide

    # 3. canonical_basins_t2 (96 rows, 43 locally cached flagged)
    canon_rows = _transform_section_rows(
        VARDOMAIN_DIR / "sections" / "canonical_basins_t2.csv",
        duration_s=100.0,
        flag_col="is_cached_local_43",
        flagged_ids=canon_cached,
    )
    p_canon = write_rows(canon_rows, out_dir / "canonical_basins_t2_f2_10hz.csv")
    outputs["canonical_basins_t2"] = p_canon

    # 4. case7a/sections/round0 (64 rows, explicit damping_family preserved)
    r0_rows = _transform_section_rows(
        CASE7A_DIR / "sections" / "round0.csv",
        duration_s=50.0,
        default_damping_family="explicit",
    )
    p_r0 = write_rows(r0_rows, out_dir / "case7_round0_f2_10hz.csv")
    outputs["case7_round0"] = p_r0

    # 5. external real cross-sections (3 rows)
    ext_rows = build_external_manifest()
    p_ext = write_rows(ext_rows, out_dir / "external_sections_f2_10hz.csv")
    outputs["external"] = p_ext

    # Validate section manifests via section_generator.read_rows
    for key in ("manifold150", "manifold150_wide", "canonical_basins_t2", "case7_round0"):
        parsed = read_rows(outputs[key])
        assert len(parsed) > 0, f"Empty parsed rows for {key}"
        for r in parsed:
            assert float(r["rayleigh_f2_hz"]) == F2_HZ
            assert float(r["dt_s"]) == DT_S
            assert float(r["rayleigh_f1_hz"]) <= F1_CAP_HZ + 1e-12
            assert str(r["damping_family"]) in ("qvs", "explicit")

    n_man_solved = sum(int(r["was_solved_301"]) for r in man_rows)
    n_can_cached = sum(int(r["is_cached_local_43"]) for r in canon_rows)
    print(
        f"Part 2 f2=10.0 Hz manifests -> {out_dir}\n"
        f"  manifold150_f2_10hz.csv: {len(man_rows)} rows (was_solved_301={n_man_solved})\n"
        f"  manifold150_wide_f2_10hz.csv: {len(wide_rows)} rows (was_solved_301={sum(int(r['was_solved_301']) for r in wide_rows)})\n"
        f"  canonical_basins_t2_f2_10hz.csv: {len(canon_rows)} rows (is_cached_local_43={n_can_cached})\n"
        f"  case7_round0_f2_10hz.csv: {len(r0_rows)} rows\n"
        f"  external_sections_f2_10hz.csv: {len(ext_rows)} rows",
        flush=True,
    )
    return outputs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_SECTIONS_DIR)
    ap.add_argument("--cache-sections", type=Path, default=DEFAULT_CACHE_SECTIONS)
    args = ap.parse_args()
    build_all(args.out_dir, args.cache_sections)


if __name__ == "__main__":
    main()
