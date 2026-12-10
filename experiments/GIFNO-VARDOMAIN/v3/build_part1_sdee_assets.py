#!/usr/bin/env python3
"""Canonical orchestrator and exporter for SDEE Part 1 tables and figures.

Consumes M1's paired 95% bootstrap CIs and dt-offset verification outputs under
``experiments/GIFNO-VARDOMAIN/analysis/part1_ci/``, executes the four pure
f2 = 10.0 Hz horizontal Part 1 evaluation/plotting pipelines into a local staging
directory, augments Part 1 tables with 95% bootstrap CIs, validates strict
Rayleigh/corpus hygiene (zero ``manifold``, ``ood_dipping``, ``ood_three_layer``,
``S2``, or ``S0+S2`` rows), archives stale legacy figures, and atomically exports
all verified tables and figures to ``sdee_paper/part_1/{tables,figures}``.
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
REPO = VARDOMAIN_DIR.parents[1]
CASE7A_DIR = REPO / "experiments" / "case7a"
for _p in (str(VARDOMAIN_DIR), str(CASE7A_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data import Cache  # noqa: E402
from v3.eval_narrow_horiz_p1 import evaluate_narrow_suite, plot_dt_offset_comparison  # noqa: E402
from v3.eval_v3 import load_v3_checkpoint  # noqa: E402
from v3.test_operator_properties import (  # noqa: E402
    run_higher_modes_head_to_head,
    run_meshfree_superres_and_cert,
)

BOX_SDEE_ROOT = Path("/mnt/box/GIG Lab - UC Berkeley/Projects/Neural Operator/sdee_paper")
BOX_PART1_ROOT = BOX_SDEE_ROOT / "part_1"
CI_DIR = VARDOMAIN_DIR / "analysis" / "part1_ci"
STAGING_DIR = VARDOMAIN_DIR / "analysis" / "part1_staging"

PART1_MODELS: tuple[tuple[str, str], ...] = (
    ("GSR-ResNO (IID-500m)", "checkpoints/vardomain/v3_operator/h1_iid_500m/best_model.pt"),
    ("GSR-ResNO (IID-LocalScale)", "checkpoints/vardomain/v3_operator/h4_iid_local_scale_r6k/best_model.pt"),
)

INTERNAL_ONLY_NEURAL_MODELS: frozenset[str] = frozenset({
    "GSR-ResNO (IID-500+pads)",
    "GSR-ResNO (S0+IID-500m)",
    "GSR-ResNO (S0+IID-500m lowLR)",
})

FORBIDDEN_TOKENS = (
    "manifold",
    "ood_dipping",
    "ood_three_layer",
    "S0+S2",
    "IID-500+pads",
    "S0+IID",
)


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def _fmt_ci(lo: float | str, hi: float | str, digits: int = 4, signed: bool = False) -> str:
    lo_f, hi_f = float(lo), float(hi)
    if signed:
        return f"[{lo_f:+.{digits}f}, {hi_f:+.{digits}f}]"
    return f"[{lo_f:.{digits}f}, {hi_f:.{digits}f}]"


def _tex_escape(val: object) -> str:
    s = str(val).replace("\\_", "_").replace("\\%", "%")
    return s.replace("_", "\\_").replace("%", "\\%")


def _write_csv_and_tex(rows: list[dict], stem: Path, *, left_cols: int = 2) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty table {stem}")
    stem.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with stem.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    n_left = min(left_cols, len(cols))
    col_spec = "l" * n_left + "r" * max(0, len(cols) - n_left)
    lines = [f"\\begin{{tabular}}{{{col_spec}}}", "\\hline"]
    lines.append(" & ".join(_tex_escape(c) for c in cols) + " \\\\")
    lines.append("\\hline")
    for r in rows:
        lines.append(" & ".join(_tex_escape(r[c]) for c in cols) + " \\\\")
    lines.extend(["\\hline", "\\end{tabular}"])
    stem.with_suffix(".tex").write_text("\n".join(lines) + "\n")


def _augment_track1_center(
    staged_tables: Path,
    ci_center_rows: list[dict],
) -> None:
    src = staged_tables / "track1_center_sop_metrics.csv"
    rows = _read_csv(src)

    rec_idx: dict[tuple[str, str, str], dict] = {}
    clu_idx: dict[tuple[str, str, str], dict] = {}
    for cr in ci_center_rows:
        if cr["stratum"] != "all":
            continue
        key = (cr["method"], cr["band"], cr["metric"])
        if cr["unit"] == "record":
            rec_idx[key] = cr
        elif cr["unit"] == "site_cluster":
            clu_idx[key] = cr

    out_rows: list[dict] = []
    for r in rows:
        m, b = r["method"], r["band"]
        r_new = dict(r)
        for metric, col_name in (("e_l1", "e_l1"), ("skill", "skill"), ("ko20_skill", "ko20_skill"), ("harm_rate", "harm_rate")):
            cr = rec_idx.get((m, b, metric))
            if cr is not None:
                r_new[col_name] = round(float(cr["point"]), 4)
                r_new[f"{col_name}_ci_95"] = _fmt_ci(cr["ci_low"], cr["ci_high"])
            else:
                r_new[f"{col_name}_ci_95"] = "--"
        cr_clu = clu_idx.get((m, b, "skill"))
        r_new["skill_cluster_ci_95"] = _fmt_ci(cr_clu["ci_low"], cr_clu["ci_high"]) if cr_clu else "--"
        out_rows.append(r_new)

    _write_csv_and_tex(out_rows, staged_tables / "track1_center_sop_metrics", left_cols=3)


def _augment_track1_cov(
    staged_tables: Path,
    ci_center_rows: list[dict],
) -> None:
    src = staged_tables / "track1_cov_stratified.csv"
    rows = _read_csv(src)

    rec_idx: dict[tuple[str, str, str, str], dict] = {}
    clu_idx: dict[tuple[str, str, str, str], dict] = {}
    for cr in ci_center_rows:
        if cr["stratum"] not in ("low_cov", "mid_cov", "high_cov"):
            continue
        key = (cr["stratum"], cr["method"], cr["band"], cr["metric"])
        if cr["unit"] == "record":
            rec_idx[key] = cr
        elif cr["unit"] == "site_cluster":
            clu_idx[key] = cr

    out_rows: list[dict] = []
    for r in rows:
        t, m, b = r["cov_tertile"], r["method"], r["band"]
        r_new = dict(r)
        for metric, col_name in (("skill", "skill"), ("harm_rate", "harm_rate"), ("e_l1", "e_l1")):
            cr = rec_idx.get((t, m, b, metric))
            if cr is not None:
                r_new[col_name] = round(float(cr["point"]), 4)
                r_new[f"{col_name}_ci_95"] = _fmt_ci(cr["ci_low"], cr["ci_high"])
            else:
                r_new[f"{col_name}_ci_95"] = "--"
        cr_clu = clu_idx.get((t, m, b, "skill"))
        r_new["skill_cluster_ci_95"] = _fmt_ci(cr_clu["ci_low"], cr_clu["ci_high"]) if cr_clu else "--"
        out_rows.append(r_new)

    _write_csv_and_tex(out_rows, staged_tables / "track1_cov_stratified", left_cols=3)


def _augment_higher_modes(
    staged_tables: Path,
    ci_hm_rows: list[dict],
) -> None:
    src = staged_tables / "higher_modes_metrics.csv"
    rows = _read_csv(src)

    rec_idx: dict[tuple[str, str, str], dict] = {}
    clu_idx: dict[tuple[str, str, str], dict] = {}
    for cr in ci_hm_rows:
        if cr["comparison_baseline"] != "LOGLO-POD (P128n128)":
            continue
        key = (cr["method"], cr["mode"], cr["metric"])
        if cr["unit"] == "record":
            rec_idx[key] = cr
        elif cr["unit"] == "site_cluster":
            clu_idx[key] = cr

    out_rows: list[dict] = []
    for r in rows:
        m = r["method"]
        r_new = dict(r)
        for mode_key, el1_col, sk_col in (
            ("mode_0_f0", "mode_0_el1", "mode_0_skill"),
            ("mode_1_3f0", "mode_1_el1", "mode_1_skill"),
            ("mode_2p_5f0p", "mode_2p_el1", "mode_2p_skill"),
            ("h1f_high", "h1f_high_err", "h1f_high_skill"),
        ):
            cr_e = rec_idx.get((m, mode_key, "e_l1"))
            cr_s = rec_idx.get((m, mode_key, "skill"))
            if cr_e is not None:
                r_new[el1_col] = round(float(cr_e["point"]), 4)
            if cr_s is not None:
                r_new[sk_col] = round(float(cr_s["point"]), 4)
                r_new[f"{sk_col}_ci_95"] = _fmt_ci(cr_s["ci_low"], cr_s["ci_high"])
            else:
                r_new[f"{sk_col}_ci_95"] = "--"
        for mode_key, diff_col in (
            ("mode_0_f0", "diff_vs_loglo_mode_0_ci_95"),
            ("mode_1_3f0", "diff_vs_loglo_mode_1_ci_95"),
            ("mode_2p_5f0p", "diff_vs_loglo_mode_2p_ci_95"),
            ("h1f_high", "diff_vs_loglo_h1f_ci_95"),
        ):
            cr_d = rec_idx.get((m, mode_key, "skill"))
            r_new[diff_col] = (
                f"{float(cr_d['diff_vs_baseline_point']):+.4f} {_fmt_ci(cr_d['diff_ci_low'], cr_d['diff_ci_high'], signed=True)}"
                if cr_d is not None
                else "--"
            )
        cr_c = clu_idx.get((m, "mode_2p_5f0p", "skill"))
        r_new["mode_2p_cluster_ci_95"] = _fmt_ci(cr_c["ci_low"], cr_c["ci_high"]) if cr_c else "--"
        out_rows.append(r_new)

    _write_csv_and_tex(out_rows, staged_tables / "higher_modes_metrics", left_cols=1)


def _augment_narrow_widths(
    staged_tables: Path,
    ci_wg_rows: list[dict],
) -> None:
    src = staged_tables / "narrow_widths_fe_metrics.csv"
    rows = _read_csv(src)

    wg_idx: dict[tuple[str, str, str, str], dict] = {}
    for cr in ci_wg_rows:
        if cr["dataset"] == "width_gen_p1" and cr["unit"] == "domain_record":
            wg_idx[(str(cr["width_m"]), cr["method"], cr["band"], cr["metric"])] = cr

    out_rows: list[dict] = []
    for r in rows:
        w, m, b = str(r["width_m"]), r["method"], r["band"]
        r_new = dict(r)
        cr_e = wg_idx.get((w, m, b, "e_l1"))
        cr_s = wg_idx.get((w, m, b, "skill"))
        if cr_e is not None:
            r_new["e_l1"] = round(float(cr_e["point"]), 4)
            r_new["e_l1_ci_95"] = _fmt_ci(cr_e["ci_low"], cr_e["ci_high"])
        else:
            r_new["e_l1_ci_95"] = "--"
        if cr_s is not None:
            r_new["skill"] = round(float(cr_s["point"]), 4)
            r_new["skill_ci_95"] = _fmt_ci(cr_s["ci_low"], cr_s["ci_high"])
            r_new["diff_vs_localscale_skill_ci_95"] = (
                "0.0000 [ref]"
                if m == "GSR-ResNO (IID-LocalScale)"
                else f"{float(cr_s['diff_vs_localscale_point']):+.4f} {_fmt_ci(cr_s['diff_ci_low'], cr_s['diff_ci_high'], signed=True)}"
            )
        else:
            r_new["skill_ci_95"] = "--"
            r_new["diff_vs_localscale_skill_ci_95"] = "--"
        out_rows.append(r_new)

    _write_csv_and_tex(out_rows, staged_tables / "narrow_widths_fe_metrics", left_cols=5)


def _augment_track2_width_ablation(
    staged_tables: Path,
    ci_wg_rows: list[dict],
    ci_center_rows: list[dict],
) -> None:
    src = staged_tables / "track2_2d_heatmap_width_ablation.csv"
    rows = _read_csv(src)

    wg_idx: dict[tuple[str, str, str, str], dict] = {}
    for cr in ci_wg_rows:
        if cr["dataset"] == "width_gen_p1" and cr["unit"] == "domain_record" and cr["width_m"] in ("W<500m", "W>500m"):
            wg_idx[(cr["width_m"], cr["method"], cr["band"], cr["metric"])] = cr

    c500_idx: dict[tuple[str, str, str], dict] = {}
    for cr in ci_center_rows:
        if cr["unit"] == "record" and cr["stratum"] == "all":
            c500_idx[(cr["method"], cr["band"], cr["metric"])] = cr

    out_rows: list[dict] = []
    for r in rows:
        wb, m, b = r["width_bucket"], r["method"], r["band"]
        r_new = dict(r)
        if wb in ("W<500m", "W>500m"):
            cr_s = wg_idx.get((wb, m, b, "skill"))
            cr_e = wg_idx.get((wb, m, b, "e_l1"))
            if cr_s is not None:
                r_new["skill_2d"] = round(float(cr_s["point"]), 4)
                r_new["skill_ci_95"] = _fmt_ci(cr_s["ci_low"], cr_s["ci_high"])
                r_new["diff_vs_localscale_ci_95"] = (
                    "0.0000 [ref]"
                    if m == "GSR-ResNO (IID-LocalScale)"
                    else f"{float(cr_s['diff_vs_localscale_point']):+.4f} {_fmt_ci(cr_s['diff_ci_low'], cr_s['diff_ci_high'], signed=True)}"
                )
                r_new["ci_unit"] = f"domain_record (n={cr_s['n_units']})"
            else:
                r_new["skill_ci_95"] = "--"
                r_new["diff_vs_localscale_ci_95"] = "--"
                r_new["ci_unit"] = "--"
            if cr_e is not None:
                r_new["e_l1_2d"] = round(float(cr_e["point"]), 4)
                r_new["e_l1_ci_95"] = _fmt_ci(cr_e["ci_low"], cr_e["ci_high"])
            else:
                r_new["e_l1_ci_95"] = "--"
        else:
            cr_c = c500_idx.get((m, b, "skill"))
            r_new["skill_ci_95"] = f"{_fmt_ci(cr_c['ci_low'], cr_c['ci_high'])} (center)" if cr_c else "--"
            r_new["e_l1_ci_95"] = "--"
            r_new["diff_vs_localscale_ci_95"] = "--"
            r_new["ci_unit"] = "center_record (n=720)"
        out_rows.append(r_new)

    _write_csv_and_tex(out_rows, staged_tables / "track2_2d_heatmap_width_ablation", left_cols=4)


def _write_new_ci_tables(
    staged_tables: Path,
    dt_rows: list[dict],
    pairwise_rows: list[dict],
) -> None:
    dt_out: list[dict] = []
    for r in dt_rows:
        r_clean = dict(r)
        val_d = r_clean.get("dt_offset_delta_skill", "")
        if val_d in ("", "NaN", "nan", None) or (isinstance(val_d, float) and math.isnan(val_d)):
            r_clean["dt_offset_delta_skill"] = "NaN"
        dt_out.append(r_clean)
    _write_csv_and_tex(dt_out, staged_tables / "dt_offset_comparison", left_cols=7)

    pw_out: list[dict] = []
    for r in pairwise_rows:
        pw_out.append({
            "split": r["split"],
            "unit": r["unit"],
            "n_units": r["n_units"],
            "model_a": r["model_a"],
            "model_b": r["model_b"],
            "band": r["band"],
            "metric": r["metric"],
            "diff_point": f"{float(r['diff_point']):+.4f}",
            "diff_ci_95": _fmt_ci(r["ci_low"], r["ci_high"], signed=True),
            "win_rate": f"{float(r['win_rate_point']):.3f}",
            "win_rate_ci_95": _fmt_ci(r["win_rate_ci_low"], r["win_rate_ci_high"], digits=3),
        })
    _write_csv_and_tex(pw_out, staged_tables / "pairwise_bootstrap_ci", left_cols=7)


def _validate_part1_hygiene(tables_dir: Path) -> None:
    for p in sorted(list(tables_dir.glob("*.csv")) + list(tables_dir.glob("*.tex"))):
        text = p.read_text()
        for tok in FORBIDDEN_TOKENS:
            if tok in text:
                raise AssertionError(f"Hygiene violation: forbidden token {tok!r} found in {p}")
        # Also verify standalone 'S2' (method tag) never appears outside legitimate 'Vs2'
        import re
        if re.search(r"(?<![A-Za-z0-9_])S2(?![A-Za-z0-9_])", text):
            raise AssertionError(f"Hygiene violation: forbidden standalone token 'S2' found in {p}")


def _sync_dir_to_box(src_dir: Path, dst_dir: Path, exts: tuple[str, ...]) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for ext in exts:
        for src in sorted(src_dir.glob(f"*{ext}")):
            if src.stat().st_size == 0:
                raise RuntimeError(f"Refusing to copy empty file {src}")
            with tempfile.NamedTemporaryFile(dir="/tmp", delete=False) as tf:
                tmp_p = Path(tf.name)
            try:
                shutil.copyfile(src, tmp_p)
                shutil.copyfile(tmp_p, dst_dir / src.name)
            finally:
                tmp_p.unlink(missing_ok=True)
            count += 1
    return count


def _archive_legacy_figures(fig_dir: Path, archive_dir: Path) -> None:
    archive_dir.mkdir(parents=True, exist_ok=True)
    for stem in ("fig_p1_02_center_station_sop_dmult",):
        for ext in (".png", ".pdf"):
            src = fig_dir / f"{stem}{ext}"
            if src.is_file():
                shutil.copyfile(src, archive_dir / src.name)
                src.unlink()
                print(f"Archived stale legacy figure {src.name} -> {archive_dir}", flush=True)


def _sync_manuscript_and_outline(staging_dir: Path, out_dir: Path) -> tuple[int, int]:
    n_ms = 0
    staged_ms = staging_dir / "manuscript"
    if staged_ms.is_dir():
        n_ms = _sync_dir_to_box(staged_ms, out_dir / "manuscript", (".md",))
    n_outline = 0
    staged_outline = staging_dir / "JOURNAL_OUTLINE.md"
    if staged_outline.is_file():
        dst_outline = out_dir.parent / "JOURNAL_OUTLINE.md"
        dst_outline.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir="/tmp", delete=False) as tf:
            tmp_p = Path(tf.name)
        try:
            shutil.copyfile(staged_outline, tmp_p)
            shutil.copyfile(tmp_p, dst_outline)
        finally:
            tmp_p.unlink(missing_ok=True)
        n_outline = 1
    return n_ms, n_outline


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=REPO / "data" / "vardomain" / "cache_t2")
    ap.add_argument("--h5-dir", type=Path, default=REPO / "data" / "gifno_h5")
    ap.add_argument("--sop-dir", type=Path, default=REPO / "checkpoints" / "vardomain" / "v3_operator" / "sop_sdee_n100_dmult_v2")
    ap.add_argument("--frozen-p128", type=Path, default=VARDOMAIN_DIR / "analysis" / "frozen" / "center_iid.npz")
    ap.add_argument("--nh-dir", type=Path, default=REPO / "data" / "vardomain" / "narrow_horiz_p1")
    ap.add_argument("--wg-dir", type=Path, default=REPO / "data" / "vardomain" / "width_gen_p1")
    ap.add_argument("--ci-dir", type=Path, default=CI_DIR)
    ap.add_argument("--staging-dir", type=Path, default=STAGING_DIR)
    ap.add_argument("--out-dir", type=Path, default=BOX_PART1_ROOT)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--skip-sub1m", action="store_true", help="Reuse staged/box sub1m_rv_backus_metrics.csv if already computed")
    ap.add_argument("--stage-only", action="store_true", help="Build and verify all tables/figures in staging-dir without writing to /mnt/box")
    ap.add_argument("--sync-only", action="store_true", help="Sync already-built staging-dir tables/figures to out-dir")
    args = ap.parse_args()

    if args.sync_only:
        staged_tables = args.staging_dir / "tables"
        _validate_part1_hygiene(staged_tables)
        _archive_legacy_figures(args.out_dir / "figures", BOX_SDEE_ROOT / "appendix" / "legacy")
        n_tbl = _sync_dir_to_box(staged_tables, args.out_dir / "tables", (".csv", ".tex"))
        n_fig = _sync_dir_to_box(args.staging_dir / "figures", args.out_dir / "figures", (".png", ".pdf"))
        n_ms, n_outline = _sync_manuscript_and_outline(args.staging_dir, args.out_dir)
        print(
            f"[M2] Sync complete: {n_tbl} table files, {n_fig} figure files, "
            f"{n_ms} manuscript files, {n_outline} JOURNAL_OUTLINE.md -> {args.out_dir}",
            flush=True,
        )
        return

    # Verify M1 CI inputs exist
    required_ci = (
        "dt_offset_summary.csv",
        "bootstrap_ci_track1_center.csv",
        "bootstrap_ci_track1_pairwise.csv",
        "bootstrap_ci_higher_modes.csv",
        "bootstrap_ci_width_gen.csv",
    )
    for fname in required_ci:
        if not (args.ci_dir / fname).is_file():
            raise FileNotFoundError(f"Missing M1 artifact: {args.ci_dir / fname}")

    dt_rows = [
        r for r in _read_csv(args.ci_dir / "dt_offset_summary.csv")
        if r.get("method") not in INTERNAL_ONLY_NEURAL_MODELS
    ]
    ci_center_rows = _read_csv(args.ci_dir / "bootstrap_ci_track1_center.csv")
    ci_pairwise_rows = [
        r for r in _read_csv(args.ci_dir / "bootstrap_ci_track1_pairwise.csv")
        if r.get("model_b") not in INTERNAL_ONLY_NEURAL_MODELS
    ]
    ci_hm_rows = _read_csv(args.ci_dir / "bootstrap_ci_higher_modes.csv")
    ci_wg_rows = _read_csv(args.ci_dir / "bootstrap_ci_width_gen.csv")

    staged_tables_dir = args.staging_dir / "tables"
    staged_figs_dir = args.staging_dir / "figures"
    preserved_sub1m_csv: Path | None = None
    if args.skip_sub1m:
        cand_staged = staged_tables_dir / "sub1m_rv_backus_metrics.csv"
        cand_box = args.out_dir / "tables" / "sub1m_rv_backus_metrics.csv"
        src_sub1m = cand_staged if cand_staged.is_file() else (cand_box if cand_box.is_file() else None)
        if src_sub1m is not None:
            with tempfile.NamedTemporaryFile(dir="/tmp", suffix=".csv", delete=False) as tf:
                preserved_sub1m_csv = Path(tf.name)
            shutil.copyfile(src_sub1m, preserved_sub1m_csv)

    if staged_tables_dir.exists():
        shutil.rmtree(staged_tables_dir)
    if staged_figs_dir.exists():
        shutil.rmtree(staged_figs_dir)
    staged_tables_dir.mkdir(parents=True, exist_ok=True)
    staged_figs_dir.mkdir(parents=True, exist_ok=True)

    model_args = [f"{lbl}={REPO / rel}" for lbl, rel in PART1_MODELS]
    py = sys.executable

    # 1. Run Track 1, Track 2, CoV/rH/aHV, spatial coherence, latent t-SNE + fig_p1_04 spectra
    print("[M2] Running analyze_iid_skills_harms.py -> staging...", flush=True)
    subprocess.run(
        [
            py,
            str(VARDOMAIN_DIR / "v3" / "analyze_iid_skills_harms.py"),
            "--models",
            *model_args,
            "--cache",
            str(args.cache),
            "--h5-dir",
            str(args.h5_dir),
            "--sop-dir",
            str(args.sop_dir),
            "--width-gen-dir",
            str(args.wg_dir),
            "--ci-center-csv",
            str(args.ci_dir / "bootstrap_ci_track1_center.csv"),
            "--out-dir",
            str(args.staging_dir),
            "--batch",
            str(args.batch),
        ],
        check=True,
    )
    print("[M2] Running analyze_iid_skills_harms.py --only-tf-freq -> staging...", flush=True)
    subprocess.run(
        [
            py,
            str(VARDOMAIN_DIR / "v3" / "analyze_iid_skills_harms.py"),
            "--models",
            *model_args,
            "--cache",
            str(args.cache),
            "--h5-dir",
            str(args.h5_dir),
            "--sop-dir",
            str(args.sop_dir),
            "--width-gen-dir",
            str(args.wg_dir),
            "--out-dir",
            str(args.staging_dir),
            "--only-tf-freq",
        ],
        check=True,
    )

    # 2. Run sub-1m r_V Backus homogenization check
    print("[M2] Running eval_sub1m_rv_vs_1m.py -> staging...", flush=True)
    sub1m_cmd = [
        py,
        str(VARDOMAIN_DIR / "v3" / "eval_sub1m_rv_vs_1m.py"),
        "--out-dir",
        str(args.staging_dir),
    ]
    if preserved_sub1m_csv is not None and preserved_sub1m_csv.is_file():
        sub1m_cmd.extend(["--from-csv", str(preserved_sub1m_csv)])
    try:
        subprocess.run(sub1m_cmd, check=True)
    finally:
        if preserved_sub1m_csv is not None:
            preserved_sub1m_csv.unlink(missing_ok=True)

    # 3. Run in-process GPU evaluations for operator certification (pooled width skill + CI) & narrow/wide width FE + dt offset
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = Cache(args.cache, include_troughs=True)
    loaded = [(lbl, load_v3_checkpoint(REPO / rel, device)[0]) for lbl, rel in PART1_MODELS]

    print("[M2] Running operator properties (pooled width skill) & higher modes (with 95% CIs)...", flush=True)
    run_meshfree_superres_and_cert(
        loaded, cache, device, args.staging_dir, ci_width_rows=ci_wg_rows,
    )
    run_higher_modes_head_to_head(
        loaded, cache, args.h5_dir, args.sop_dir, args.frozen_p128, device, args.staging_dir,
        batch_size=args.batch, ci_hm_rows=ci_hm_rows,
    )

    print("[M2] Running narrow/wide FE skill (with 95% CIs) & dt offset comparison figure...", flush=True)
    evaluate_narrow_suite(
        args.wg_dir, args.cache / "freq.npy", loaded, device, args.staging_dir, ci_width_rows=ci_wg_rows,
    )
    plot_dt_offset_comparison(dt_rows, args.staging_dir / "figures")

    # 4. Augment staged tables with M1 paired 95% bootstrap CIs + add new dt & pairwise tables
    print("[M2] Augmenting Part 1 tables with paired 95% bootstrap CIs...", flush=True)
    staged_tables = args.staging_dir / "tables"
    _augment_track1_center(staged_tables, ci_center_rows)
    _augment_track1_cov(staged_tables, ci_center_rows)
    _augment_higher_modes(staged_tables, ci_hm_rows)
    _augment_narrow_widths(staged_tables, ci_wg_rows)
    _augment_track2_width_ablation(staged_tables, ci_wg_rows, ci_center_rows)
    _write_new_ci_tables(staged_tables, dt_rows, ci_pairwise_rows)
    for aux_stem in (
        "failure_mode_correlations",
        "latent_coverage_metrics",
        "operator_certification_metrics",
        "sub1m_rv_backus_metrics",
        "track1_tf_diff_diagnostics",
    ):
        aux_csv = staged_tables / f"{aux_stem}.csv"
        if aux_csv.is_file():
            _write_csv_and_tex(_read_csv(aux_csv), staged_tables / aux_stem)

    # 5. Enforce strict Part 1 hygiene on all CSV/TeX tables
    _validate_part1_hygiene(staged_tables)

    if args.stage_only:
        print(f"[M2] Staging build complete (stage-only) -> {args.staging_dir}", flush=True)
        return

    # 6. Export atomically to canonical out_dir and archive legacy stale figure
    _archive_legacy_figures(args.out_dir / "figures", BOX_SDEE_ROOT / "appendix" / "legacy")
    n_tbl = _sync_dir_to_box(staged_tables, args.out_dir / "tables", (".csv", ".tex"))
    n_fig = _sync_dir_to_box(args.staging_dir / "figures", args.out_dir / "figures", (".png", ".pdf"))
    n_ms, n_outline = _sync_manuscript_and_outline(args.staging_dir, args.out_dir)
    print(
        f"[M2] Canonical Part 1 export complete: {n_tbl} table files, {n_fig} figure files, "
        f"{n_ms} manuscript files, {n_outline} JOURNAL_OUTLINE.md -> {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
