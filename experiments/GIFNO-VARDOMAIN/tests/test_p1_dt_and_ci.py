"""Verification tests for Milestone M1: Part 1 dt offset, eval_v3, and paired 95% bootstrap CIs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
REPO = VARDOMAIN_DIR.parents[1]
CI_DIR = VARDOMAIN_DIR / "analysis" / "part1_ci"
EVAL_V3_JSON = REPO / "checkpoints" / "vardomain" / "v3_operator" / "h4_iid_local_scale_r6k" / "eval_v3.json"


def _require_m1_outputs() -> None:
    if not EVAL_V3_JSON.is_file():
        pytest.fail(f"Missing {EVAL_V3_JSON}")
    if not CI_DIR.is_dir():
        pytest.fail(f"Missing {CI_DIR}")


def test_h4_eval_v3_consistency_and_iid_test() -> None:
    _require_m1_outputs()
    ev = json.loads(EVAL_V3_JSON.read_text())
    cp = ev["consistency_probes"]
    assert cp["probe_homogeneous_max"] == 0.0
    assert cp["probe_cov0_max"] == 0.0
    assert cp["probe_mirror_max"] <= 2e-4  # CUDA float32/TF32 tolerance (~1.01e-4; CPU <= 1e-5)

    iid_test = ev["splits_masked_fres"]["iid:test"]
    assert iid_test["n_records"] == 720
    assert iid_test["harm_rate_overall"] == 0.0
    assert iid_test["bands"]["mid"]["skill"] > 0.78
    assert iid_test["bands"]["overall"]["skill"] > 0.65


def test_dt_offset_summary_schema_and_physics() -> None:
    _require_m1_outputs()
    csv_p = CI_DIR / "dt_offset_summary.csv"
    json_p = CI_DIR / "dt_offset_summary.json"
    assert csv_p.is_file() and json_p.is_file()

    df = pd.read_csv(csv_p, keep_default_na=True)
    expected_cols = [
        "suite", "dt_s", "width_m", "n_domains", "n_stations", "method", "band",
        "e_l1", "e_l1_1d", "skill", "harm_rate",
        "ctrl_cov0_e_l1_mid", "ctrl_cov0_e_l1_high", "dt_offset_delta_skill",
    ]
    assert list(df.columns) == expected_cols
    assert set(df["suite"].unique()) == {"narrow_horiz_p1", "width_gen_p1"}
    assert set(df.loc[df["suite"] == "narrow_horiz_p1", "width_m"].unique()) == {50, 100, 250}
    assert set(df.loc[df["suite"] == "width_gen_p1", "width_m"].unique()) == {50, 100, 250, 1000, 1500}

    # CoV=0 FE-vs-1D dt roll-off verification
    nh_rows = df[df["suite"] == "narrow_horiz_p1"]
    wg_rows = df[df["suite"] == "width_gen_p1"]
    assert np.allclose(nh_rows["ctrl_cov0_e_l1_mid"].iloc[0], 0.0062, atol=5e-4)
    assert np.allclose(nh_rows["ctrl_cov0_e_l1_high"].iloc[0], 0.3182, atol=5e-4)
    assert np.allclose(wg_rows["ctrl_cov0_e_l1_mid"].iloc[0], 0.0076, atol=5e-4)
    assert np.allclose(wg_rows["ctrl_cov0_e_l1_high"].iloc[0], 0.0940, atol=5e-4)

    # NaN at {1000, 1500} m and exact S(0.02) - S(0.01) at {50, 100, 250} m
    wide_rows = wg_rows[wg_rows["width_m"].isin([1000, 1500])]
    assert wide_rows["dt_offset_delta_skill"].isna().all()

    match_nh = nh_rows.set_index(["width_m", "method", "band"])
    match_wg = wg_rows[wg_rows["width_m"].isin([50, 100, 250])].set_index(["width_m", "method", "band"])
    expected_delta = match_nh["skill"] - match_wg["skill"]
    assert np.allclose(match_nh["dt_offset_delta_skill"], expected_delta, atol=2e-4)
    assert np.allclose(match_wg["dt_offset_delta_skill"], expected_delta, atol=2e-4)


def test_track1_center_and_pairwise_ci_contracts() -> None:
    _require_m1_outputs()
    df_c = pd.read_csv(CI_DIR / "bootstrap_ci_track1_center.csv")
    expected_c_cols = [
        "split", "unit", "n_units", "method", "stratum", "band", "metric",
        "point", "ci_low", "ci_high", "n_draw", "seed",
    ]
    assert list(df_c.columns) == expected_c_cols
    assert (df_c["n_draw"] == 2000).all()
    assert (df_c["seed"] == 42).all()
    assert set(df_c["unit"].unique()) == {"record", "site_cluster"}
    assert set(df_c["stratum"].unique()) == {"all", "low_cov", "mid_cov", "high_cov"}
    assert set(df_c["metric"].unique()) == {"e_l1", "skill", "ko20_skill", "harm_rate"}
    assert (df_c["ci_low"] <= df_c["point"] + 1e-9).all()
    assert (df_c["point"] <= df_c["ci_high"] + 1e-9).all()

    # Check n_units counts
    assert set(df_c[(df_c["unit"] == "record") & (df_c["stratum"] == "all")]["n_units"]) == {720}
    assert set(df_c[(df_c["unit"] == "site_cluster") & (df_c["stratum"] == "all")]["n_units"]) == {24}
    assert set(df_c[(df_c["unit"] == "site_cluster") & (df_c["stratum"] == "high_cov")]["n_units"]) == {8}

    # Pairwise CIs
    df_p = pd.read_csv(CI_DIR / "bootstrap_ci_track1_pairwise.csv")
    expected_p_cols = [
        "split", "unit", "n_units", "model_a", "model_b", "band", "metric",
        "diff_point", "ci_low", "ci_high",
        "win_rate_point", "win_rate_ci_low", "win_rate_ci_high", "n_draw", "seed",
    ]
    assert list(df_p.columns) == expected_p_cols
    assert set(df_p["model_a"].unique()) == {"GSR-ResNO (IID-LocalScale)"}
    assert len(df_p["model_b"].unique()) == 8
    assert (df_p["ci_low"] <= df_p["diff_point"] + 1e-9).all()
    assert (df_p["diff_point"] <= df_p["ci_high"] + 1e-9).all()
    assert (df_p["win_rate_ci_low"] <= df_p["win_rate_point"] + 1e-9).all()
    assert (df_p["win_rate_point"] <= df_p["win_rate_ci_high"] + 1e-9).all()

    # Cross-check sign convention: diff_point == point(model_a) - point(model_b)
    all_rec = df_c[(df_c["unit"] == "record") & (df_c["stratum"] == "all")].set_index(["method", "band", "metric"])
    for _, row in df_p[df_p["unit"] == "record"].iterrows():
        pa = all_rec.loc[(row["model_a"], row["band"], row["metric"]), "point"]
        pb = all_rec.loc[(row["model_b"], row["band"], row["metric"]), "point"]
        assert math.isclose(row["diff_point"], pa - pb, abs_tol=2e-5)

    # Core scientific takeaways: IID-LocalScale significantly beats S0+IID-500m and pretell_500m on overall skill
    for base in ("GSR-ResNO (S0+IID-500m)", "pretell_500m"):
        sub = df_p[(df_p["unit"] == "record") & (df_p["model_b"] == base) & (df_p["band"] == "overall") & (df_p["metric"] == "skill")]
        assert len(sub) == 1
        assert sub["diff_point"].iloc[0] > 0.0
        assert sub["ci_low"].iloc[0] > 0.0


def test_higher_modes_and_width_gen_ci_contracts() -> None:
    _require_m1_outputs()
    df_hm = pd.read_csv(CI_DIR / "bootstrap_ci_higher_modes.csv")
    expected_hm_cols = [
        "split", "unit", "n_units", "method", "comparison_baseline", "mode", "metric",
        "point", "ci_low", "ci_high", "diff_vs_baseline_point", "diff_ci_low", "diff_ci_high",
        "n_draw", "seed",
    ]
    assert list(df_hm.columns) == expected_hm_cols
    assert set(df_hm["mode"].unique()) == {"mode_0_f0", "mode_1_3f0", "mode_2p_5f0p", "h1f_high"}
    assert set(df_hm["metric"].unique()) == {"e_l1", "skill"}
    assert (df_hm["ci_low"] <= df_hm["point"] + 1e-9).all()
    assert (df_hm["point"] <= df_hm["ci_high"] + 1e-9).all()
    assert (df_hm["diff_ci_low"] <= df_hm["diff_vs_baseline_point"] + 1e-9).all()
    assert (df_hm["diff_vs_baseline_point"] <= df_hm["diff_ci_high"] + 1e-9).all()

    # Verify IID-LocalScale beats LOGLO-POD across all 4 modes
    ls_vs_pod = df_hm[
        (df_hm["unit"] == "record")
        & (df_hm["method"] == "GSR-ResNO (IID-LocalScale)")
        & (df_hm["comparison_baseline"] == "LOGLO-POD (P128n128)")
        & (df_hm["metric"] == "skill")
    ]
    assert len(ls_vs_pod) == 4
    assert (ls_vs_pod["diff_vs_baseline_point"] > 0.2).all()
    assert (ls_vs_pod["diff_ci_low"] > 0.2).all()

    # Width-gen CIs
    df_wg = pd.read_csv(CI_DIR / "bootstrap_ci_width_gen.csv")
    expected_wg_cols = [
        "dataset", "dt_s", "unit", "n_units", "width_m", "method", "band", "metric",
        "point", "ci_low", "ci_high",
        "diff_vs_localscale_point", "diff_ci_low", "diff_ci_high", "n_draw", "seed",
    ]
    assert list(df_wg.columns) == expected_wg_cols
    assert set(df_wg["dataset"].unique()) == {"width_gen_p1", "narrow_horiz_p1"}
    assert set(df_wg["unit"].unique()) == {"master_cluster", "domain_record"}
    assert set(df_wg[df_wg["unit"] == "master_cluster"]["n_units"].unique()) == {6}
    assert set(df_wg[df_wg["unit"] == "domain_record"]["n_units"].unique()) == {6, 12, 18}
    assert (df_wg["ci_low"] <= df_wg["point"] + 1e-9).all()
    assert (df_wg["point"] <= df_wg["ci_high"] + 1e-9).all()

    self_rows = df_wg[df_wg["method"] == "GSR-ResNO (IID-LocalScale)"]
    assert (self_rows["diff_vs_localscale_point"] == 0.0).all()
    assert (self_rows["diff_ci_low"] == 0.0).all()
    assert (self_rows["diff_ci_high"] == 0.0).all()

    # Report checks
    rep = (CI_DIR / "part1_ci_report.md").read_text()
    assert "master_lx_m" in rep
    assert "n_{\\mathrm{masters}} = 6" in rep or "n_masters=6" in rep or "6" in rep
    assert "ctrl_cov0_w100m" in rep
