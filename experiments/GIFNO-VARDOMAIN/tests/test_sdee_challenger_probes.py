"""Deterministic Gate 2 challenger boundary, differential, LaTeX, AST, and Slurm probes."""

from __future__ import annotations

import ast
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = VARDOMAIN_DIR.parents[1]
CASE7A_DIR = REPO_ROOT / "experiments" / "case7a"
HPC_DIR = VARDOMAIN_DIR / "hpc"
CI_DIR = VARDOMAIN_DIR / "analysis" / "part1_ci"
STAGING_DIR = VARDOMAIN_DIR / "analysis" / "part1_staging"
PART2_DIR = VARDOMAIN_DIR / "sections" / "part2_f2_10hz"
BOX_SDEE_DIR = Path("/mnt/box/GIG Lab - UC Berkeley/Projects/Neural Operator/sdee_paper")

for _p in (str(VARDOMAIN_DIR), str(CASE7A_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import section_generator as sg  # noqa: E402
from section_1d import rayleigh_coefficients, rayleigh_xi  # noqa: E402
from v3.eval_v3 import BANDS, load_v3_checkpoint  # noqa: E402
from v3.generate_steep_dipping_wedge import verify_row_geometry  # noqa: E402


def test_challenger_sop_differential_and_no_nan_leaks() -> None:
    """Independently recompute pooled ratio-of-means SoP skills from sop_synthetic_iid.npz and verify zero NaN/inf leaks."""
    sop_p = REPO_ROOT / "checkpoints/vardomain/v3_operator/sop_sdee_n100_dmult_v2/sop_synthetic_iid.npz"
    freq_p = REPO_ROOT / "data/vardomain/cache_t2/freq.npy"
    sop = np.load(sop_p)
    freq = np.asarray(np.load(freq_p), dtype=np.float64)

    lt = np.log(np.clip(np.asarray(sop["tf_true"], dtype=np.float64), 1e-6, None))
    lc = np.log(np.clip(np.asarray(sop["tf_col"], dtype=np.float64), 1e-6, None))
    fm = np.asarray(sop["f_mask"], dtype=bool)
    err_c = np.abs(lc - lt)

    ci_c = pd.read_csv(CI_DIR / "bootstrap_ci_track1_center.csv")
    ci_rec = ci_c[(ci_c["unit"] == "record") & (ci_c["stratum"] == "all")].set_index(["method", "band", "metric"])

    for mname in ("toro", "passeri", "pretell_500m", "dmult_3x", "dmult_6x"):
        lp = np.log(np.clip(np.asarray(sop[mname], dtype=np.float64), 1e-6, None))
        assert np.isfinite(lp).all()
        err_p = np.abs(lp - lt)
        for bname, lo, hi in BANDS:
            bm = ((freq >= lo) & (freq <= hi))[None, :] & fm
            w = bm.astype(np.float64)
            den = np.maximum(w.sum(axis=1), 1.0)
            rec_p = (err_p * w).sum(axis=1) / den
            rec_c = (err_c * w).sum(axis=1) / den
            pooled_skill = 1.0 - float(np.sum(rec_p)) / float(np.sum(rec_c))
            csv_skill = float(ci_rec.loc[(mname, bname, "skill"), "point"])
            assert math.isclose(pooled_skill, csv_skill, abs_tol=1e-5)

    # Zero unexpected NaN/inf across all part1_ci CSVs
    for csv_p in sorted(CI_DIR.glob("*.csv")):
        df = pd.read_csv(csv_p, keep_default_na=True)
        for col in df.select_dtypes(include=[np.number]).columns:
            vals = df[col].to_numpy()
            assert not np.isinf(vals).any(), f"Inf in {csv_p.name}:{col}"
            if csv_p.name == "dt_offset_summary.csv" and col == "dt_offset_delta_skill":
                assert set(df.loc[df[col].isna(), "width_m"].unique()) == {1000, 1500}
            else:
                assert not np.isnan(vals).any(), f"Unexpected NaN in {csv_p.name}:{col}"


def test_challenger_dt_ctrl_bit_identity_vs_m0_m5_realizations() -> None:
    """Verify ctrl_cov0_w100m is bit-identical in Vs/zeta across dt=0.02 vs 0.01 while m0..m5 differ in Vs."""
    nh_ctrl = np.load(REPO_ROOT / "data/vardomain/narrow_horiz_p1/canon__nh_ctrl_cov0_w100m.npz")
    wg_ctrl = np.load(REPO_ROOT / "data/vardomain/width_gen_p1/canon__wg_ctrl_cov0_w0100m.npz")
    assert np.array_equal(nh_ctrl["vs"], wg_ctrl["vs"])
    assert np.array_equal(nh_ctrl["zeta"], wg_ctrl["zeta"])

    for mi in range(6):
        for w in (50, 100, 250):
            nh_m = np.load(REPO_ROOT / f"data/vardomain/narrow_horiz_p1/canon__nh_m{mi}_w{w:03d}m.npz")
            wg_m = np.load(REPO_ROOT / f"data/vardomain/width_gen_p1/canon__wg_m{mi}_w{w:04d}m.npz")
            assert nh_m["vs"].shape == wg_m["vs"].shape
            assert not np.allclose(nh_m["vs"], wg_m["vs"])
            assert math.isclose(float(nh_m["f1_hz"]), float(wg_m["f1_hz"]), abs_tol=1e-6)
            assert math.isclose(float(nh_m["f2_hz"]), 10.0, abs_tol=1e-6)
            assert math.isclose(float(wg_m["f2_hz"]), 10.0, abs_tol=1e-6)


def test_challenger_staged_tables_latex_hygiene_and_ci_match() -> None:
    """Verify staged Part 1 tables match part1_ci CSVs, contain zero forbidden tokens, and have valid LaTeX."""
    staged_t = STAGING_DIR / "tables"
    assert staged_t.is_dir()

    forbidden_ci = re.compile(r"\b(?:manifold|ood_dipping|ood_three_layer)\b", re.IGNORECASE)
    forbidden_s2 = re.compile(r"(?<![A-Za-z0-9_])(?:S2|S0\+S2)(?![A-Za-z0-9_])")
    forbidden_internal = re.compile(r"(?:IID-500\+pads|S0\+IID)")

    for p in sorted(list(staged_t.glob("*.csv")) + list(staged_t.glob("*.tex"))):
        txt = p.read_text(encoding="utf-8")
        assert not forbidden_ci.search(txt), f"Forbidden token in {p.name}"
        assert not forbidden_s2.search(txt), f"Forbidden S2 token in {p.name}"
        assert not forbidden_internal.search(txt), f"Internal-only model leaked into {p.name}"

    for tex_p in sorted(staged_t.glob("*.tex")):
        lines = [ln.strip() for ln in tex_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert lines[0].startswith(r"\begin{tabular}{") and lines[-1] == r"\end{tabular}"
        m = re.match(r"\\begin\{tabular\}\{([lrc]+)\}", lines[0])
        assert m, f"Invalid col_spec in {tex_p.name}"
        ncols = len(m.group(1))
        data_lines = [ln for ln in lines[1:-1] if ln != r"\hline"]
        assert len(data_lines) >= 2
        for dl in data_lines:
            assert dl.endswith(r"\\")
            cells = re.split(r"(?<!\\)&", dl[:-2])
            assert len(cells) == ncols, f"{tex_p.name} column count mismatch: {len(cells)} != {ncols}"
            for cell in cells:
                assert not re.search(r"(?<!\\)_", cell), f"Unescaped _ in {tex_p.name}: {cell!r}"
                assert not re.search(r"(?<!\\)%", cell), f"Unescaped % in {tex_p.name}: {cell!r}"

    # Verify exact match between staged tables and part1_ci CSVs
    c1 = pd.read_csv(CI_DIR / "bootstrap_ci_track1_center.csv")
    c1_rec = c1[(c1["unit"] == "record") & (c1["stratum"] == "all")].set_index(["method", "band", "metric"])
    t1 = pd.read_csv(staged_t / "track1_center_sop_metrics.csv")
    for _, r in t1.iterrows():
        pt = float(c1_rec.loc[(r["method"], r["band"], "skill"), "point"])
        assert math.isclose(float(r["skill"]), pt, abs_tol=1e-4)


def test_challenger_plotting_scripts_ast_font_and_palette_audit() -> None:
    """AST-audit all Part 1 plotting scripts for font sizes >= 6.5 pt, pdf.fonttype=42, Okabe-Ito, and no suptitles."""
    scripts = [
        VARDOMAIN_DIR / "v3" / "analyze_iid_skills_harms.py",
        VARDOMAIN_DIR / "v3" / "test_operator_properties.py",
        VARDOMAIN_DIR / "v3" / "eval_narrow_horiz_p1.py",
        VARDOMAIN_DIR / "v3" / "eval_sub1m_rv_vs_1m.py",
    ]
    font_keys = {
        "fontsize", "labelsize", "titlesize", "font.size", "axes.titlesize",
        "axes.labelsize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize", "size",
    }
    for sp in scripts:
        src = sp.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(sp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                assert not (isinstance(node.func, ast.Attribute) and node.func.attr == "suptitle"), (
                    f"{sp.name} uses forbidden suptitle"
                )
                for kw in node.keywords:
                    if kw.arg in ("fontsize", "size") and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, (int, float)):
                        assert float(kw.value.value) >= 6.5, f"{sp.name}:{node.lineno} font {kw.value.value} < 6.5"
                    if kw.arg == "prop" and isinstance(kw.value, ast.Dict):
                        for kn, vn in zip(kw.value.keys, kw.value.values):
                            if isinstance(kn, ast.Constant) and kn.value == "size" and isinstance(vn, ast.Constant) and isinstance(vn.value, (int, float)):
                                assert float(vn.value) >= 6.5, f"{sp.name}:{node.lineno} prop font {vn.value} < 6.5"
                if isinstance(node.func, ast.Attribute) and node.func.attr == "set_fontsize":
                    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, (int, float)):
                        assert float(node.args[0].value) >= 6.5, f"{sp.name}:{node.lineno} set_fontsize < 6.5"
            elif isinstance(node, ast.Dict):
                for kn, vn in zip(node.keys, node.values):
                    if isinstance(kn, ast.Constant) and kn.value in font_keys and isinstance(vn, ast.Constant) and isinstance(vn.value, (int, float)):
                        assert float(vn.value) >= 6.5, f"{sp.name}:{node.lineno} rcParam {kn.value}={vn.value} < 6.5"
        assert ('"pdf.fonttype": 42' in src or "'pdf.fonttype': 42" in src), f"{sp.name} missing pdf.fonttype=42"
        assert ("#0072B2" in src or "#D55E00" in src or "#009E73" in src), f"{sp.name} missing Okabe-Ito palette"


def test_challenger_part2_geometry_rayleigh_and_slurm_bounds() -> None:
    """Verify Part 2 edge rows, all 92 steep_dipping_wedge_p2 rows, Rayleigh xi(10Hz)==zeta, and Slurm bounds exit 0."""
    for fname in ("manifold150_f2_10hz.csv", "canonical_basins_t2_f2_10hz.csv", "case7_round0_f2_10hz.csv"):
        rows = sg.read_rows(PART2_DIR / fname)
        idxs = {
            0, len(rows) - 1,
            min(range(len(rows)), key=lambda i: float(rows[i]["rayleigh_f1_hz"])),
            max(range(len(rows)), key=lambda i: float(rows[i]["rayleigh_f1_hz"])),
            min(range(len(rows)), key=lambda i: float(rows[i]["lx_m"])),
            max(range(len(rows)), key=lambda i: float(rows[i]["lx_m"])),
        }
        for i in idxs:
            r = rows[i]
            f1 = float(r["rayleigh_f1_hz"])
            assert float(r["rayleigh_f2_hz"]) == 10.0 and float(r["dt_s"]) == 0.01
            assert 0.2 <= f1 <= 3.0
            vs, zeta, rock = sg.section_field(r)
            assert np.isfinite(vs).all() and np.isfinite(zeta).all()
            z_med = float(np.median(zeta[~rock]))
            a0, a1 = rayleigh_coefficients(z_med, f1, 10.0)
            assert math.isclose(rayleigh_xi(10.0, a0, a1), z_med, abs_tol=1e-12)
            assert math.isclose(rayleigh_xi(f1, a0, a1), z_med, abs_tol=1e-12)

    sdw_rows = sg.read_rows(PART2_DIR / "steep_dipping_wedge_p2.csv")
    assert len(sdw_rows) == 92
    for r in sdw_rows:
        ang = verify_row_geometry(r)
        assert abs(ang - float(r["dip_deg"])) <= 0.35
        f1 = float(r["rayleigh_f1_hz"])
        vs, zeta, rock = sg.section_field(r)
        z_soil = float(np.median(zeta[~rock]))
        a0, a1 = rayleigh_coefficients(z_soil, f1, 10.0)
        assert math.isclose(rayleigh_xi(10.0, a0, a1), z_soil, abs_tol=1e-12)

    # Dry-run bash -n and SLURM_ARRAY_TASK_ID=999 bounds check
    for sname, manifest in (
        ("savio_part2_f2_10hz_sections.slurm", PART2_DIR / "manifold150_f2_10hz.csv"),
        ("savio_part2_f2_10hz_sections.slurm", PART2_DIR / "canonical_basins_t2_f2_10hz.csv"),
        ("savio_part2_f2_10hz_sections.slurm", PART2_DIR / "case7_round0_f2_10hz.csv"),
        ("savio_steep_wedge_p2.slurm", PART2_DIR / "steep_dipping_wedge_p2.csv"),
        ("savio_part2_f2_10hz_external.slurm", None),
    ):
        sp = HPC_DIR / sname
        assert subprocess.run(["bash", "-n", str(sp)], capture_output=True, text=True).returncode == 0
        with tempfile.TemporaryDirectory() as td:
            env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "ROOT": td, "OUT_DIR": td, "SLURM_ARRAY_TASK_ID": "999"}
            if manifest is not None:
                env["MANIFEST"] = str(manifest)
            res = subprocess.run(["bash", str(sp)], env=env, capture_output=True, text=True)
            assert res.returncode == 0, res.stderr
            assert "exiting cleanly" in res.stdout


def test_challenger_checkpoint_backward_compat_and_ood_dipping_frozen() -> None:
    """Verify load_v3_checkpoint loads h1/h2/h3/h3_lowlr/h4 cleanly and ood_dipping is untouched."""
    device = torch.device("cpu")
    lv = torch.zeros(1, 64, 512)
    lz = torch.zeros(1, 64, 512)
    rm = torch.ones(1, 64, 512)
    lf1 = torch.tensor([0.0])
    lf2 = torch.tensor([math.log(10.0)])
    q = torch.linspace(100.0, 400.0, 21).unsqueeze(0)
    f = torch.from_numpy(np.geomspace(0.1, 10.0, 64)).float()
    pr = torch.zeros(1, 21, 64)

    for rel in (
        "checkpoints/vardomain/v3_operator/h1_iid_500m/best_model.pt",
        "checkpoints/vardomain/v3_operator/h2_iid_500_1000_1500m/best_model.pt",
        "checkpoints/vardomain/v3_operator/h3_s0_iid_500m/best_model.pt",
        "checkpoints/vardomain/v3_operator/h3_s0_iid_500m_lowlr/best_model.pt",
        "checkpoints/vardomain/v3_operator/h4_iid_local_scale_r6k/best_model.pt",
    ):
        model, _ = load_v3_checkpoint(REPO_ROOT / rel, device)
        with torch.no_grad():
            out = model.forward_fields(lv, lz, rm, lf1, lf2, q, pr, f)
        assert out["log_tf_pred"].shape == (1, 21, 64)
        assert torch.isfinite(out["log_tf_pred"]).all()

    ood = REPO_ROOT / "data/vardomain/cache_t2/ood_dipping"
    assert len(np.load(ood / "rayleigh_f1.npy")) == 960
    assert np.allclose(np.load(ood / "rayleigh_f2.npy"), 10.0)


def test_challenger_box_sdee_sync_parity() -> None:
    """Gate check: verify /mnt/box sdee_paper/part_1 and JOURNAL_OUTLINE.md are synced with part1_staging."""
    if not BOX_SDEE_DIR.is_dir():
        if os.environ.get("GATE_CHECK") == "1":
            pytest.fail(f"GATE_CHECK=1 requires mounted {BOX_SDEE_DIR}")
        pytest.skip("/mnt/box not mounted in sandbox")

    box_p1 = BOX_SDEE_DIR / "part_1"
    assert (BOX_SDEE_DIR / "JOURNAL_OUTLINE.md").read_bytes() == (STAGING_DIR / "JOURNAL_OUTLINE.md").read_bytes(), (
        "/mnt/box JOURNAL_OUTLINE.md is stale vs part1_staging/JOURNAL_OUTLINE.md"
    )
    assert (box_p1 / "manuscript").is_dir(), "/mnt/box sdee_paper/part_1/manuscript/ is missing (not synced)"
    for csv_p in sorted((STAGING_DIR / "tables").glob("*.csv")):
        bp = box_p1 / "tables" / csv_p.name
        assert bp.is_file(), f"Missing on /mnt/box: {bp}"
        assert bp.read_bytes() == csv_p.read_bytes(), f"Stale table on /mnt/box: {bp}"
    assert not (box_p1 / "figures" / "fig_p1_02_center_station_sop_dmult.png").exists(), (
        "Legacy fig_p1_02_center_station_sop_dmult.png still in /mnt/box/part_1/figures/"
    )
    assert (box_p1 / "figures" / "fig_p1_11b_dt_offset_comparison.png").is_file(), (
        "Missing fig_p1_11b_dt_offset_comparison.png in /mnt/box/part_1/figures/"
    )
