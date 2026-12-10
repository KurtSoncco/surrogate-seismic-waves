r"""Black-box acceptance tests for SDEE Part 1 & Part 2 deliverables (M1, M2, M3).

Covers every Acceptance Criterion in ORIGINAL_REQUEST.md and SPEC.md §4.2:
- M1 (`test_m1_*`): h4 eval_v3.json consistency probes & iid:test metrics,
  dt=0.02 vs dt=0.01 high-band roll-off & dt_offset_summary.{csv,json},
  and all 4 bootstrap_ci_*.csv schemas, exact pooled ratio-of-means skill,
  and paired 95% CIs.
- M2 (`test_m2_*`): JOURNAL_OUTLINE.md, Part 1 manuscript sections & NOMENCLATURE.md
  (\Delta_{\mathrm{TF}}, zero standalone g(x, f)), Part 1 tables (hygiene + CI match
  against analysis/part1_ci), and Part 1 figures (.pdf/.png non-empty, stale
  fig_p1_02_center_station_sop_dmult removed).
- M3 (`test_m3_*`): Part 2 f2=10.0 Hz & dt=0.01 manifests, ready-to-run Savio scripts
  with array-bounds guard & Mumps & per-site rock thresholds & zero ssh/sbatch,
  steep_dipping_wedge_p2.csv (10 m bedrock, dip sweep, wedges, untouched ood_dipping),
  and sdee_paper/part_2/PART2_SPEC.md.

Sandbox note: /mnt/box is a FUSE mount that may not be mounted inside sandboxed runs.
Set GATE_CHECK=1 (or run with BypassSandbox) on Gate 1 so missing /mnt/box fails loudly
instead of skipping.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = VARDOMAIN_DIR.parents[1]
CI_DIR = VARDOMAIN_DIR / "analysis" / "part1_ci"
PART1_STAGING_DIR = VARDOMAIN_DIR / "analysis" / "part1_staging"
HPC_DIR = VARDOMAIN_DIR / "hpc"
PART2_MANIFEST_DIR = VARDOMAIN_DIR / "sections" / "part2_f2_10hz"
H4_EVAL_V3_JSON = (
    REPO_ROOT / "checkpoints" / "vardomain" / "v3_operator" / "h4_iid_local_scale_r6k" / "eval_v3.json"
)
BOX_SDEE_DIR = Path("/mnt/box/GIG Lab - UC Berkeley/Projects/Neural Operator/sdee_paper")


def _require_box_sdee_dir() -> Path:
    if not BOX_SDEE_DIR.is_dir():
        if os.environ.get("GATE_CHECK") == "1":
            pytest.fail(f"GATE_CHECK=1 requires mounted /mnt/box directory: {BOX_SDEE_DIR}")
        pytest.skip(f"/mnt/box FUSE mount not visible in sandboxed environment: {BOX_SDEE_DIR}")
    return BOX_SDEE_DIR


def _resolve_m2_outline_and_part1() -> tuple[Path, Path]:
    """Under GATE_CHECK=1, strictly require canonical /mnt/box files (never fall back to staging).

    In sandboxed non-gate runs where /mnt/box is unmounted, fall back to analysis/part1_staging/.
    """
    if os.environ.get("GATE_CHECK") == "1":
        sdee = _require_box_sdee_dir()
        return sdee / "JOURNAL_OUTLINE.md", sdee / "part_1"
    box_part1 = BOX_SDEE_DIR / "part_1"
    if BOX_SDEE_DIR.is_dir() and (box_part1 / "manuscript").is_dir():
        return BOX_SDEE_DIR / "JOURNAL_OUTLINE.md", box_part1
    assert PART1_STAGING_DIR.is_dir(), f"Missing M2 staging directory: {PART1_STAGING_DIR}"
    return PART1_STAGING_DIR / "JOURNAL_OUTLINE.md", PART1_STAGING_DIR


# ---------------------------------------------------------------------------
# M1 Acceptance Tests: High-Band dt Offset & Paired 95% Bootstrap CIs
# ---------------------------------------------------------------------------


def test_m1_h4_eval_v3_and_consistency_probes() -> None:
    assert H4_EVAL_V3_JSON.is_file(), f"Missing {H4_EVAL_V3_JSON}"
    ev = json.loads(H4_EVAL_V3_JSON.read_text())

    probes = ev["consistency_probes"]
    assert probes["probe_homogeneous_max"] == 0.0
    assert probes["probe_cov0_max"] == 0.0
    assert probes["probe_mirror_max"] <= 2e-4

    iid_test = ev["splits_masked_fres"]["iid:test"]
    assert iid_test["n_records"] == 720
    assert iid_test["harm_rate_overall"] == 0.0

    for band in ("low", "mid", "high", "overall"):
        b = iid_test["bands"][band]
        v3_err = float(b["v3_log_l1"])
        col_err = float(b["col_log_l1"])
        skill = float(b["skill"])
        assert math.isfinite(v3_err) and math.isfinite(col_err) and col_err > 0.0
        # Exact pooled ratio-of-means skill identity
        assert math.isclose(skill, 1.0 - v3_err / col_err, rel_tol=1e-9, abs_tol=1e-9)

    assert iid_test["bands"]["mid"]["skill"] > 0.78
    assert iid_test["bands"]["overall"]["skill"] > 0.65


def test_m1_dt_offset_summary_and_rolloff() -> None:
    csv_path = CI_DIR / "dt_offset_summary.csv"
    json_path = CI_DIR / "dt_offset_summary.json"
    assert csv_path.is_file(), f"Missing {csv_path}"
    assert json_path.is_file(), f"Missing {json_path}"

    # Validate JSON parses cleanly and is non-empty
    payload = json.loads(json_path.read_text())
    assert payload

    df = pd.read_csv(csv_path, keep_default_na=True)
    expected_cols = [
        "suite",
        "dt_s",
        "width_m",
        "n_domains",
        "n_stations",
        "method",
        "band",
        "e_l1",
        "e_l1_1d",
        "skill",
        "harm_rate",
        "ctrl_cov0_e_l1_mid",
        "ctrl_cov0_e_l1_high",
        "dt_offset_delta_skill",
    ]
    assert list(df.columns) == expected_cols

    assert set(df["suite"].unique()) == {"narrow_horiz_p1", "width_gen_p1"}
    nh = df[df["suite"] == "narrow_horiz_p1"]
    wg = df[df["suite"] == "width_gen_p1"]

    assert set(nh["dt_s"].unique()) == {0.02}
    assert set(wg["dt_s"].unique()) == {0.01}
    assert set(nh["width_m"].unique()) == {50, 100, 250}
    assert set(wg["width_m"].unique()) == {50, 100, 250, 1000, 1500}
    assert set(df["band"].unique()) == {"low", "mid", "high", "overall"}
    assert "GSR-ResNO (IID-LocalScale)" in set(df["method"].unique())
    assert "Pretell (active W)" in set(df["method"].unique())

    # Exact pooled ratio-of-means skill across every row (accounting for 4-decimal CSV rounding)
    expected_skill = 1.0 - df["e_l1"] / df["e_l1_1d"]
    rounding_bound = 0.5e-4 + 0.5e-4 * (1.0 + df["e_l1"] / df["e_l1_1d"]) / df["e_l1_1d"] + 1e-6
    assert (np.abs(df["skill"] - expected_skill) <= rounding_bound).all()

    # Bit-identical ctrl_cov0_w100m dt=0.02 vs dt=0.01 2.5-10 Hz Newmark roll-off
    assert np.allclose(nh["ctrl_cov0_e_l1_mid"], 0.0062, atol=5e-4)
    assert np.allclose(nh["ctrl_cov0_e_l1_high"], 0.3182, atol=5e-4)
    assert np.allclose(wg["ctrl_cov0_e_l1_mid"], 0.0076, atol=5e-4)
    assert np.allclose(wg["ctrl_cov0_e_l1_high"], 0.0940, atol=5e-4)

    # High-band roll-off jump on dt=0.02 vs dt=0.01 across matching 50-250 m suites
    for w in (50, 100, 250):
        ls_nh = nh[(nh["method"] == "GSR-ResNO (IID-LocalScale)") & (nh["width_m"] == w) & (nh["band"] == "high")]
        ls_wg = wg[(wg["method"] == "GSR-ResNO (IID-LocalScale)") & (wg["width_m"] == w) & (wg["band"] == "high")]
        assert len(ls_nh) == 1 and len(ls_wg) == 1
        assert float(ls_nh["e_l1"].iloc[0]) > 0.30
        assert float(ls_wg["e_l1"].iloc[0]) < 0.15
        assert float(ls_nh["dt_offset_delta_skill"].iloc[0]) < -0.20

    # NaN at {1000, 1500} m and exact S(0.02) - S(0.01) at {50, 100, 250} m
    assert wg[wg["width_m"].isin([1000, 1500])]["dt_offset_delta_skill"].isna().all()
    nh_idx = nh.set_index(["width_m", "method", "band"])
    wg_idx = wg[wg["width_m"].isin([50, 100, 250])].set_index(["width_m", "method", "band"])
    delta = nh_idx["skill"] - wg_idx["skill"]
    assert np.allclose(nh_idx["dt_offset_delta_skill"], delta, atol=2e-4)
    assert np.allclose(wg_idx["dt_offset_delta_skill"], delta, atol=2e-4)


def test_m1_bootstrap_ci_schemas_pooled_skill_and_paired_comparisons() -> None:
    required_files = [
        "bootstrap_ci_track1_center.csv",
        "bootstrap_ci_track1_center.json",
        "bootstrap_ci_track1_pairwise.csv",
        "bootstrap_ci_track1_pairwise.json",
        "bootstrap_ci_higher_modes.csv",
        "bootstrap_ci_higher_modes.json",
        "bootstrap_ci_width_gen.csv",
        "bootstrap_ci_width_gen.json",
        "part1_ci_report.md",
    ]
    for fname in required_files:
        p = CI_DIR / fname
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty M1 artifact: {p}"

    # 1. Track 1 center
    df_c = pd.read_csv(CI_DIR / "bootstrap_ci_track1_center.csv")
    assert list(df_c.columns) == [
        "split",
        "unit",
        "n_units",
        "method",
        "stratum",
        "band",
        "metric",
        "point",
        "ci_low",
        "ci_high",
        "n_draw",
        "seed",
    ]
    assert set(df_c["unit"].unique()) == {"record", "site_cluster"}
    assert set(df_c["stratum"].unique()) == {"all", "low_cov", "mid_cov", "high_cov"}
    assert set(df_c["band"].unique()) == {"low", "mid", "high", "overall"}
    assert set(df_c["metric"].unique()) == {"e_l1", "skill", "ko20_skill", "harm_rate"}
    assert (df_c["n_draw"] == 2000).all()
    assert (df_c["seed"] == 42).all()
    assert (df_c["ci_low"] <= df_c["point"] + 1e-9).all()
    assert (df_c["point"] <= df_c["ci_high"] + 1e-9).all()

    expected_methods = {
        "GSR-ResNO (IID-LocalScale)",
        "GSR-ResNO (IID-500+pads)",
        "GSR-ResNO (IID-500m)",
        "GSR-ResNO (S0+IID-500m)",
        "GSR-ResNO (S0+IID-500m lowLR)",
        "toro",
        "passeri",
        "pretell_500m",
        "dmult_3x",
        "dmult_6x",
    }
    assert expected_methods.issubset(set(df_c["method"].unique()))

    # Verify exact pooled ratio-of-means skill on center station using eval_v3's 1D prior or consistent 1D denominator
    rec_all = df_c[(df_c["unit"] == "record") & (df_c["stratum"] == "all")].set_index(
        ["method", "band", "metric"]
    )
    for band in ("low", "mid", "high", "overall"):
        # Infer exact 1D denominator from GSR-ResNO (IID-LocalScale) e_l1 / (1 - skill)
        e_ls = float(rec_all.loc[("GSR-ResNO (IID-LocalScale)", band, "e_l1"), "point"])
        s_ls = float(rec_all.loc[("GSR-ResNO (IID-LocalScale)", band, "skill"), "point"])
        e_1d = e_ls / (1.0 - s_ls)
        for m in expected_methods:
            e_m = float(rec_all.loc[(m, band, "e_l1"), "point"])
            s_m = float(rec_all.loc[(m, band, "skill"), "point"])
            assert math.isclose(s_m, 1.0 - e_m / e_1d, rel_tol=2e-4, abs_tol=2e-4)

    # 2. Track 1 pairwise
    df_p = pd.read_csv(CI_DIR / "bootstrap_ci_track1_pairwise.csv")
    assert list(df_p.columns) == [
        "split",
        "unit",
        "n_units",
        "model_a",
        "model_b",
        "band",
        "metric",
        "diff_point",
        "ci_low",
        "ci_high",
        "win_rate_point",
        "win_rate_ci_low",
        "win_rate_ci_high",
        "n_draw",
        "seed",
    ]
    assert set(df_p["model_a"].unique()) == {"GSR-ResNO (IID-LocalScale)"}
    required_comparators = {
        "GSR-ResNO (IID-500+pads)",
        "GSR-ResNO (S0+IID-500m)",
        "pretell_500m",
        "toro",
        "passeri",
        "dmult_3x",
    }
    assert required_comparators.issubset(set(df_p["model_b"].unique()))
    assert (df_p["ci_low"] <= df_p["diff_point"] + 1e-9).all()
    assert (df_p["diff_point"] <= df_p["ci_high"] + 1e-9).all()
    assert (df_p["win_rate_ci_low"] <= df_p["win_rate_point"] + 1e-9).all()
    assert (df_p["win_rate_point"] <= df_p["win_rate_ci_high"] + 1e-9).all()

    # Paired 95% CIs for IID-LocalScale vs IID-500+pads, S0+IID-500m, Pretell on overall skill
    for comp in ("GSR-ResNO (IID-500+pads)", "GSR-ResNO (S0+IID-500m)", "pretell_500m"):
        row = df_p[
            (df_p["unit"] == "record")
            & (df_p["model_b"] == comp)
            & (df_p["band"] == "overall")
            & (df_p["metric"] == "skill")
        ]
        assert len(row) == 1
        assert float(row["diff_point"].iloc[0]) > 0.0
        assert float(row["ci_low"].iloc[0]) > 0.0

    # 3. Higher modes
    df_hm = pd.read_csv(CI_DIR / "bootstrap_ci_higher_modes.csv")
    assert list(df_hm.columns) == [
        "split",
        "unit",
        "n_units",
        "method",
        "comparison_baseline",
        "mode",
        "metric",
        "point",
        "ci_low",
        "ci_high",
        "diff_vs_baseline_point",
        "diff_ci_low",
        "diff_ci_high",
        "n_draw",
        "seed",
    ]
    assert set(df_hm["mode"].unique()) == {"mode_0_f0", "mode_1_3f0", "mode_2p_5f0p", "h1f_high"}
    assert set(df_hm["metric"].unique()) == {"e_l1", "skill"}
    assert (df_hm["ci_low"] <= df_hm["point"] + 1e-9).all()
    assert (df_hm["point"] <= df_hm["ci_high"] + 1e-9).all()

    # 4. Width generalization
    df_wg = pd.read_csv(CI_DIR / "bootstrap_ci_width_gen.csv")
    assert list(df_wg.columns) == [
        "dataset",
        "dt_s",
        "unit",
        "n_units",
        "width_m",
        "method",
        "band",
        "metric",
        "point",
        "ci_low",
        "ci_high",
        "diff_vs_localscale_point",
        "diff_ci_low",
        "diff_ci_high",
        "n_draw",
        "seed",
    ]
    assert set(df_wg["dataset"].unique()) == {"narrow_horiz_p1", "width_gen_p1"}
    assert set(df_wg["unit"].unique()) == {"master_cluster", "domain_record"}
    assert {"50", "100", "250", "1000", "1500"}.issubset(set(df_wg["width_m"].astype(str).unique()))
    assert (df_wg["ci_low"] <= df_wg["point"] + 1e-9).all()
    assert (df_wg["point"] <= df_wg["ci_high"] + 1e-9).all()


# ---------------------------------------------------------------------------
# M2 Acceptance Tests: Part 1 Manuscript, Outline, Tables & Figures
# ---------------------------------------------------------------------------


def test_m2_journal_outline_updated_for_part1_and_part2() -> None:
    outline_p, _ = _resolve_m2_outline_and_part1()
    assert outline_p.is_file(), f"Missing {outline_p}"
    text = outline_p.read_text(encoding="utf-8")
    assert len(text) > 500
    assert "Part 1" in text and "Part 2" in text
    assert "NOMENCLATURE.md" in text or r"\Delta_{\mathrm{TF}}" in text or "Delta" in text
    # Must explicitly scope Part 1 vs Part 2 cleanly
    assert "IID-LocalScale" in text and "IID-500m" in text
    assert "IID-500+pads" not in text and "S0+IID" not in text


def test_m2_part1_manuscript_sections_nomenclature_and_takeaways() -> None:
    _, part1_root = _resolve_m2_outline_and_part1()
    ms_dir = part1_root / "manuscript"
    assert ms_dir.is_dir(), f"Missing Part 1 manuscript directory: {ms_dir}"

    expected_files = [
        "00_front_matter_and_abstract.md",
        "01_introduction.md",
        "02_problem_formulation_and_physics.md",
        "03_methodology_ressiteno.md",
        "04_experimental_setup_and_baselines.md",
        "05_results_and_takeaways.md",
        "06_conclusions.md",
        "README.md",
    ]
    combined = []
    for fname in expected_files:
        p = ms_dir / fname
        assert p.is_file(), f"Missing manuscript file: {p}"
        content = p.read_text(encoding="utf-8")
        assert len(content.strip()) > 100, f"Manuscript file too short/empty: {p}"
        if fname != "README.md":
            combined.append(content)

            # Enforce NOMENCLATURE.md: zero standalone g(x, f) or g = \ln(...)
            assert not re.search(r"(?<!\\)\bg\s*\(\s*x\s*,\s*f", content), (
                f"Legacy g(x, f) notation found in {fname}"
            )
            assert not re.search(r"\\widehat\{?g\}?", content), (
                f"Legacy \\widehat{{g}} notation found in {fname}"
            )
            assert not re.search(r"\$g\s*=\s*\\ln|\bg\s*=\s*\\ln", content), (
                f"Legacy g = \\ln notation found in {fname}"
            )

    full_text = "\n".join(combined)
    assert r"\Delta_{\mathrm{TF}}" in full_text

    # Core takeaway 1: 1D SoP failure vs GSR-ResNO (IID-LocalScale) generalizing across 50-1500 m
    for kw in ("Toro", "Passeri", "Pretell", "IID-LocalScale"):
        assert kw in full_text, f"Missing core takeaway 1 keyword {kw!r}"
    assert any(tok in full_text for tok in ("Dmult", "dmult", r"D_{\min}")), "Missing D_min-multiplier baseline"
    assert "50" in full_text and "1500" in full_text

    # Core takeaway 2: fixed-width IID-500m vs scale-calibrated IID-LocalScale (zero internal S0/pads leakage)
    assert "IID-500m" in full_text and "IID-LocalScale" in full_text
    assert "IID-500+pads" not in full_text and "S0+IID" not in full_text

    # Core takeaway 3: local scattering-horizon calibration
    assert "250" in full_text and ("15, 50, 125, 250" in full_text or "gate_radii" in full_text or "125" in full_text)
    assert "AxialDistanceAttentionX" in full_text or "axial" in full_text.lower()
    assert "96" in full_text and "640" in full_text

    # dt offset + paired 95% bootstrap CIs
    assert "0.02" in full_text and "0.01" in full_text
    assert "bootstrap" in full_text.lower() and "95%" in full_text


def _extract_floats(cell: str) -> list[float]:
    return [float(x) for x in re.findall(r"[-+]?\d+\.\d+", str(cell))]


def test_m2_part1_tables_hygiene_and_ci_consistency() -> None:
    _, part1_root = _resolve_m2_outline_and_part1()
    tdir = part1_root / "tables"
    assert tdir.is_dir(), f"Missing Part 1 tables directory: {tdir}"

    expected_stems = [
        "track1_center_sop_metrics",
        "track1_tf_diff_diagnostics",
        "track1_cov_stratified",
        "failure_mode_correlations",
        "track2_2d_heatmap_width_ablation",
        "latent_coverage_metrics",
        "higher_modes_metrics",
        "operator_certification_metrics",
        "narrow_widths_fe_metrics",
        "sub1m_rv_backus_metrics",
        "dt_offset_comparison",
        "pairwise_bootstrap_ci",
    ]
    for stem in expected_stems:
        csv_p = tdir / f"{stem}.csv"
        tex_p = tdir / f"{stem}.tex"
        assert csv_p.is_file() and csv_p.stat().st_size > 0, f"Missing or empty table CSV: {csv_p}"
        assert tex_p.is_file() and tex_p.stat().st_size > 0, f"Missing or empty table TeX: {tex_p}"

    # Strict Part 1 table hygiene: zero rows referencing Part 2 / legacy scopes or internal-only ablations
    forbidden_ci = re.compile(r"\b(?:manifold|ood_dipping|ood_three_layer)\b", re.IGNORECASE)
    forbidden_s2 = re.compile(r"\b(?:S2|S0\+S2)\b")
    forbidden_internal = re.compile(r"(?:IID-500\+pads|S0\+IID)")
    for p in sorted(list(tdir.glob("*.csv")) + list(tdir.glob("*.tex"))):
        for line_no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            assert not forbidden_ci.search(line), f"Forbidden Part 2/OOD token in {p.name}:{line_no}: {line}"
            assert not forbidden_s2.search(line), f"Forbidden S2/S0+S2 token in {p.name}:{line_no}: {line}"
            assert not forbidden_internal.search(line), f"Internal-only model leaked into {p.name}:{line_no}: {line}"

    # Verify CI-augmented tables match analysis/part1_ci/*.csv
    ci_center = pd.read_csv(CI_DIR / "bootstrap_ci_track1_center.csv")
    ci_hm = pd.read_csv(CI_DIR / "bootstrap_ci_higher_modes.csv")
    ci_wg = pd.read_csv(CI_DIR / "bootstrap_ci_width_gen.csv")
    ci_pair = pd.read_csv(CI_DIR / "bootstrap_ci_track1_pairwise.csv")
    dt_sum = pd.read_csv(CI_DIR / "dt_offset_summary.csv")

    # (a) track1_center_sop_metrics.csv contains CIs and matches IID-LocalScale overall skill
    t_center = pd.read_csv(tdir / "track1_center_sop_metrics.csv")
    center_str = t_center.to_string()
    assert "[" in center_str or any("ci" in c.lower() for c in t_center.columns), (
        "track1_center_sop_metrics.csv lacks 95% CI columns/annotations"
    )
    ls_ci_overall = ci_center[
        (ci_center["unit"] == "record")
        & (ci_center["stratum"] == "all")
        & (ci_center["method"] == "GSR-ResNO (IID-LocalScale)")
        & (ci_center["band"] == "overall")
        & (ci_center["metric"] == "skill")
    ].iloc[0]
    ls_row = t_center[
        t_center.apply(
            lambda r: "IID-LocalScale" in str(r.to_dict()) and "overall" in str(r.get("band", "")),
            axis=1,
        )
    ]
    assert len(ls_row) >= 1, "IID-LocalScale overall row missing from track1_center_sop_metrics.csv"
    row_nums = _extract_floats(" ".join(map(str, ls_row.iloc[0].values)))
    assert any(math.isclose(x, float(ls_ci_overall["point"]), abs_tol=1e-3) for x in row_nums)
    assert any(math.isclose(x, float(ls_ci_overall["ci_low"]), abs_tol=1e-3) for x in row_nums)
    assert any(math.isclose(x, float(ls_ci_overall["ci_high"]), abs_tol=1e-3) for x in row_nums)

    # (b) higher_modes_metrics.csv contains CIs and matches bootstrap_ci_higher_modes.csv
    t_hm = pd.read_csv(tdir / "higher_modes_metrics.csv")
    assert "[" in t_hm.to_string() or any("ci" in c.lower() for c in t_hm.columns), (
        "higher_modes_metrics.csv lacks 95% CI columns/annotations"
    )
    hm_ls_m0 = ci_hm[
        (ci_hm["unit"] == "record")
        & (ci_hm["method"] == "GSR-ResNO (IID-LocalScale)")
        & (ci_hm["mode"] == "mode_0_f0")
        & (ci_hm["metric"] == "skill")
    ].iloc[0]
    hm_ls_rows = t_hm[t_hm.apply(lambda r: "IID-LocalScale" in str(r.to_dict()), axis=1)]
    assert len(hm_ls_rows) >= 1
    hm_nums = _extract_floats(" ".join(map(str, hm_ls_rows.iloc[0].values)))
    assert any(math.isclose(x, float(hm_ls_m0["point"]), abs_tol=1e-3) for x in hm_nums)

    # (c) dt_offset_comparison.csv matches dt_offset_summary.csv
    t_dt = pd.read_csv(tdir / "dt_offset_comparison.csv")
    assert len(t_dt) > 0
    dt_nums = _extract_floats(t_dt.to_string())
    # Check dt=0.02 vs dt=0.01 ctrl_cov0 high-band errors (0.3182 and 0.0940) or skill values appear
    assert any(math.isclose(x, 0.3182, abs_tol=1e-3) for x in dt_nums) or any(
        math.isclose(x, float(dt_sum[dt_sum["suite"] == "narrow_horiz_p1"]["skill"].iloc[0]), abs_tol=1e-3)
        for x in dt_nums
    )

    # (d) pairwise_bootstrap_ci.csv matches bootstrap_ci_track1_pairwise.csv for IID-500m & Pretell
    t_pair = pd.read_csv(tdir / "pairwise_bootstrap_ci.csv")
    assert len(t_pair) > 0
    assert set(t_pair["model_b"].unique()) == {"GSR-ResNO (IID-500m)", "pretell_500m", "toro", "passeri", "dmult_3x"}
    pair_nums = _extract_floats(t_pair.to_string())
    pair_500 = ci_pair[
        (ci_pair["unit"] == "record")
        & (ci_pair["model_b"] == "GSR-ResNO (IID-500m)")
        & (ci_pair["band"] == "overall")
        & (ci_pair["metric"] == "skill")
    ].iloc[0]
    assert any(math.isclose(x, float(pair_500["diff_point"]), abs_tol=1e-3) for x in pair_nums)

    # (e) narrow_widths_fe_metrics.csv matches bootstrap_ci_width_gen.csv for 1000 m / 1500 m
    t_nw = pd.read_csv(tdir / "narrow_widths_fe_metrics.csv")
    assert "[" in t_nw.to_string() or any("ci" in c.lower() for c in t_nw.columns), (
        "narrow_widths_fe_metrics.csv lacks 95% CI columns/annotations"
    )
    wg_ls_1500 = ci_wg[
        (ci_wg["dataset"] == "width_gen_p1")
        & (ci_wg["unit"] == "master_cluster")
        & (ci_wg["width_m"].astype(str) == "1500")
        & (ci_wg["method"] == "GSR-ResNO (IID-LocalScale)")
        & (ci_wg["band"] == "overall")
        & (ci_wg["metric"] == "skill")
    ].iloc[0]
    nw_nums = _extract_floats(t_nw.to_string())
    assert any(math.isclose(x, float(wg_ls_1500["point"]), abs_tol=1e-3) for x in nw_nums)

    # (f) operator_certification_metrics.csv width_varsoil skills match pooled ratio-of-means skill in bootstrap_ci_width_gen.csv
    t_op = pd.read_csv(tdir / "operator_certification_metrics.csv")
    op_1500 = t_op[
        (t_op["model"] == "GSR-ResNO (IID-LocalScale)")
        & (t_op["check"] == "width_varsoil_1500m_absdelta_and_skill")
    ]
    assert len(op_1500) == 1
    assert math.isclose(float(op_1500["max_linf"].iloc[0]), float(wg_ls_1500["point"]), abs_tol=1e-3)


def test_m2_part1_figures_exist_nonempty_and_clean() -> None:
    _, part1_root = _resolve_m2_outline_and_part1()
    fdir = part1_root / "figures"
    assert fdir.is_dir(), f"Missing Part 1 figures directory: {fdir}"

    # Stale legacy figure must be removed/archived out of part_1/figures/
    for ext in ("png", "pdf"):
        stale = fdir / f"fig_p1_02_center_station_sop_dmult.{ext}"
        assert not stale.exists(), f"Stale legacy figure still present in {fdir}: {stale}"

    expected_stems = [
        "fig_p1_01_iid_vs_multidomain_tf2d",
        "fig_p1_02a_skill_comparison",
        "fig_p1_02b_harm_rate_and_severity",
        "fig_p1_02c_spectral_bias_vs_freq",
        "fig_p1_03_latent_coverage",
        "fig_p1_04_tf_vs_freq_sop_models",
        "fig_p1_05_cov_sensitivity",
        "fig_p1_05b_rh_ahv_sensitivity",
        "fig_p1_06_f0_and_peak_amp",
        "fig_p1_07_spatial_coherence",
        "fig_p1_08_corr_vs_l1_misfit",
        "fig_p1_09_higher_modes_analysis",
        "fig_p1_10_operator_meshfree_superres_cert",
        "fig_p1_11_narrow_widths_fe_skill",
        "fig_p1_11b_dt_offset_comparison",
        "fig_p1_12_sub1m_rv_backus",
    ]
    for stem in expected_stems:
        pdf_p = fdir / f"{stem}.pdf"
        png_p = fdir / f"{stem}.png"
        assert pdf_p.is_file() and pdf_p.stat().st_size > 1000, f"Missing or too small PDF: {pdf_p}"
        assert png_p.is_file() and png_p.stat().st_size > 1000, f"Missing or too small PNG: {png_p}"
        with pdf_p.open("rb") as fh:
            assert fh.read(5) == b"%PDF-", f"Invalid PDF header: {pdf_p}"
        with png_p.open("rb") as fh:
            assert fh.read(8) == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {png_p}"

    # Verify canonical exporter supports --sync-only and legacy archival
    exporter = VARDOMAIN_DIR / "v3" / "build_part1_sdee_assets.py"
    assert exporter.is_file(), f"Missing canonical exporter: {exporter}"
    exp_text = exporter.read_text(encoding="utf-8")
    assert "--sync-only" in exp_text
    assert "_archive_legacy_figures" in exp_text
    assert "fig_p1_02_center_station_sop_dmult" in exp_text


# ---------------------------------------------------------------------------
# M3 Acceptance Tests: Part 2 Corpus Cleanup, Savio Scripts, Steep-Dipping/Wedge
# ---------------------------------------------------------------------------


def test_m3_part2_manifests_f2_10hz_and_dt_001() -> None:
    expected_counts = {
        "manifold150_f2_10hz.csv": 312,
        "manifold150_wide_f2_10hz.csv": 34,
        "canonical_basins_t2_f2_10hz.csv": 96,
        "case7_round0_f2_10hz.csv": 64,
        "external_sections_f2_10hz.csv": 3,
        "steep_dipping_wedge_p2.csv": 92,
    }
    for fname, n_rows in expected_counts.items():
        p = PART2_MANIFEST_DIR / fname
        assert p.is_file(), f"Missing Part 2 manifest: {p}"
        with p.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == n_rows, f"{fname}: expected {n_rows} rows, got {len(rows)}"
        for i, row in enumerate(rows):
            assert float(row["rayleigh_f2_hz"]) == 10.0, f"{fname} row {i}: f2 != 10.0"
            assert float(row["dt_s"]) == 0.01, f"{fname} row {i}: dt_s != 0.01"
            assert 0.2 <= float(row["rayleigh_f1_hz"]) <= 3.0, f"{fname} row {i}: f1 out of [0.2, 3.0]"

    ext_rows = list(csv.DictReader((PART2_MANIFEST_DIR / "external_sections_f2_10hz.csv").open()))
    assert {r["site"] for r in ext_rows} == {"ti", "nice", "nice_pey"}


def test_m3_savio_scripts_guards_and_no_submission() -> None:
    slurm_scripts = [
        "savio_part2_f2_10hz_sections.slurm",
        "savio_part2_f2_10hz_external.slurm",
        "savio_steep_wedge_p2.slurm",
    ]
    for name in slurm_scripts:
        p = HPC_DIR / name
        assert p.is_file(), f"Missing Savio Slurm script: {p}"
        text = p.read_text(encoding="utf-8")
        assert "BASIN_SOLVER=Mumps" in text
        assert "SLURM_ARRAY_TASK_ID" in text
        assert "UmfPack" in text
        # Verify bounds-exit guard exists
        assert re.search(r"if\s+\[.*SLURM_ARRAY_TASK_ID|TASK_ID.*-ge", text)

        # Ensure zero actual ssh/scp/sbatch command invocations in executable lines
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            assert not re.search(r"(?:^|[;&|]\s*)(?:ssh|scp|sbatch)\b", stripped), (
                f"Unexpected remote/submission command in {name}: {stripped}"
            )

    ext_py = HPC_DIR / "savio_external_f2_10hz.py"
    assert ext_py.is_file(), f"Missing {ext_py}"
    ext_text = ext_py.read_text(encoding="utf-8")
    assert "BASIN_SOLVER" in ext_text and "Mumps" in ext_text
    # Per-site thresholds
    assert "760.0" in ext_text
    assert "1399.0" in ext_text
    assert "999.0" in ext_text
    assert not re.search(r"\b(?:sbatch|ssh)\b", ext_text)


def test_m3_steep_dipping_wedge_bedrock_angles_and_ood_untouched() -> None:
    p = PART2_MANIFEST_DIR / "steep_dipping_wedge_p2.csv"
    assert p.is_file(), f"Missing {p}"
    with p.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 92

    dip_angles_seen = set()
    wedge_hmin_seen = set()
    wedge_geom_types = set()
    for row in rows:
        h_max = float(row["h_max_m"])
        depth = float(row["depth_m"])
        assert math.isclose(depth, h_max + 10.0, abs_tol=1e-6), "Must have exact 10 m bedrock"
        assert row["min_soil_m"] != ""
        assert float(row["rayleigh_f2_hz"]) == 10.0
        assert float(row["dt_s"]) == 0.01
        if row["stratum"] == "steep_dip_sweep":
            dip_angles_seen.add(float(row["dip_deg"]))
        else:
            wedge_hmin_seen.add(float(row["min_soil_m"]))
            wedge_geom_types.add(row["geometry_type"])

    assert dip_angles_seen == {3.0, 6.0, 10.0, 15.0, 25.0}
    assert wedge_hmin_seen == {0.0, 5.0, 10.0}
    assert wedge_geom_types == {"single_wedge", "double_wedge"}

    # Untouched ood_dipping verification
    ood_dipping_dir = REPO_ROOT / "data" / "vardomain" / "cache_t2" / "ood_dipping"
    assert ood_dipping_dir.is_dir()
    ood_f1 = np.load(ood_dipping_dir / "rayleigh_f1.npy")
    assert len(ood_f1) == 960


def test_m3_part2_spec_exists_and_complete() -> None:
    sdee = _require_box_sdee_dir()
    spec_p = sdee / "part_2" / "PART2_SPEC.md"
    assert spec_p.is_file(), f"Missing {spec_p}"
    text = spec_p.read_text(encoding="utf-8")
    assert len(text) > 1500
    for kw in (
        "10.0",
        "0.01",
        "manifold150",
        "canonical_basins",
        "Treasure Island",
        "Nice",
        "Peyrusse",
        "steep_dipping_wedge_p2",
        "10 m",
        "ood_dipping",
        "savio_part2_f2_10hz_sections.slurm",
        "savio_part2_f2_10hz_external.slurm",
        "savio_steep_wedge_p2.slurm",
        "GSR-ResNO-FM",
    ):
        assert kw in text, f"Missing expected section/keyword {kw!r} in PART2_SPEC.md"
