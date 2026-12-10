"""Part 2 Physics Cleanup, Steep-Dipping/Wedge Geometry, and Local OpenSees Pilot Tests.

Runs strictly locally using `.venv/bin/python`, `openseespy`, and repo modules
(`section_generator.py`, `section_1d.py`, `labels.py`, `case7_crops.py`) without `seiskit`
or any remote SSH / Slurm submissions.
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

VARDOMAIN_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = VARDOMAIN_DIR.parents[1]
CASE7A_DIR = REPO_ROOT / "experiments" / "case7a"
HPC_DIR = VARDOMAIN_DIR / "hpc"
PART2_DIR = VARDOMAIN_DIR / "sections" / "part2_f2_10hz"

for _p in (str(VARDOMAIN_DIR), str(CASE7A_DIR), str(HPC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import section_generator as sg  # noqa: E402
from labels import complex_tf_over_input, seiskit_input_acceleration  # noqa: E402
from run_basin_ensemble import _preload_opensees_libs  # noqa: E402
from savio_external_f2_10hz import prepare_external_row_and_fields  # noqa: E402
from section_1d import rayleigh_coefficients, rayleigh_xi, surface_over_within  # noqa: E402
from v3.generate_steep_dipping_wedge import (  # noqa: E402
    STEEP_ANGLES_DEG,
    WEDGE_ANGLES_DEG,
    WEDGE_H_MAX_M,
    WEDGE_H_MIN_M,
    verify_row_geometry,
)


def test_part2_cleanup_manifests() -> None:
    """Verify all Part 2 f2=10.0 Hz manifests preserve columns/damping_family and pass read_rows."""
    expected = {
        "manifold150_f2_10hz.csv": 312,
        "manifold150_wide_f2_10hz.csv": 34,
        "canonical_basins_t2_f2_10hz.csv": 96,
        "case7_round0_f2_10hz.csv": 64,
    }
    for fname, n_expected in expected.items():
        path = PART2_DIR / fname
        assert path.is_file(), f"Missing manifest: {path}"
        rows = sg.read_rows(path)
        assert len(rows) == n_expected, f"{fname}: expected {n_expected} rows, got {len(rows)}"
        for r in rows:
            assert float(r["rayleigh_f2_hz"]) == 10.0
            assert float(r["dt_s"]) == 0.01
            assert 0.2 <= float(r["rayleigh_f1_hz"]) <= 3.0
            assert str(r["damping_family"]) in ("qvs", "explicit")

    # Verify original damping_family preservation against source CSVs
    src_man = list(csv.DictReader((VARDOMAIN_DIR / "sections" / "manifold150.csv").open()))
    dst_man = sg.read_rows(PART2_DIR / "manifold150_f2_10hz.csv")
    assert [r["damping_family"] for r in src_man] == [r["damping_family"] for r in dst_man]
    assert sum(int(r["was_solved_301"]) for r in dst_man) == 301

    src_can = list(csv.DictReader((VARDOMAIN_DIR / "sections" / "canonical_basins_t2.csv").open()))
    dst_can = sg.read_rows(PART2_DIR / "canonical_basins_t2_f2_10hz.csv")
    assert [r["damping_family"] for r in src_can] == [r["damping_family"] for r in dst_can]
    assert all(float(r["duration_s"]) == 100.0 for r in dst_can)
    assert sum(int(r["is_cached_local_43"]) for r in dst_can) == 43

    dst_r0 = sg.read_rows(PART2_DIR / "case7_round0_f2_10hz.csv")
    assert all(r["damping_family"] == "explicit" for r in dst_r0)

    # External sections registry
    ext_rows = list(csv.DictReader((PART2_DIR / "external_sections_f2_10hz.csv").open()))
    assert [r["site"] for r in ext_rows] == ["ti", "nice", "nice_pey"]
    for r in ext_rows:
        assert float(r["rayleigh_f2_hz"]) == 10.0
        assert float(r["dt_s"]) == 0.01
        assert float(r["duration_s"]) == 100.0
        assert 0.2 <= float(r["rayleigh_f1_hz"]) <= 3.0
        assert r["damping_family"] == "qvs"


def test_savio_external_f2_10hz_prepare() -> None:
    """Verify savio_external_f2_10hz preserves site rock thresholds, shapes, dt_s, and f2=10 Hz."""
    grids_dir = VARDOMAIN_DIR / "external" / "grids"
    cases = [
        ("ti", grids_dir / "ti_center_vs.npz", "ti_center", (150, 2000), 760.0, ">"),
        ("nice", grids_dir / "nice_vs.npz", "nice", (75, 2000), 1399.0, ">="),
        ("nice_pey", grids_dir / "nice_pey" / "section_1500.npz", "nice_pey", (79, 1500), 999.0, ">="),
    ]
    for site, grid_path, expected_id, expected_shape, thr, op in cases:
        row, vs, zeta, rock = prepare_external_row_and_fields(
            site, grid_path, f2_hz=10.0, dt_s=0.01, duration_s=100.0
        )
        assert row["sample_id"] == expected_id
        assert vs.shape == expected_shape
        assert zeta.shape == expected_shape
        assert rock.shape == expected_shape
        assert np.isfinite(vs).all() and np.isfinite(zeta).all()
        assert row["rayleigh_f2_hz"] == 10.0
        assert row["dt_s"] == 0.01
        assert row["duration_s"] == 100.0
        assert 0.2 <= row["rayleigh_f1_hz"] <= 3.0
        expected_rock = (vs > thr) if op == ">" else (vs >= thr)
        np.testing.assert_array_equal(rock, expected_rock)


def test_savio_slurm_scripts_and_bounds_guard() -> None:
    """Verify Savio Slurm scripts enforce Mumps, UmfPack guard, and SLURM_ARRAY_TASK_ID bounds."""
    for name in (
        "savio_part2_f2_10hz_sections.slurm",
        "savio_part2_f2_10hz_external.slurm",
        "savio_steep_wedge_p2.slurm",
    ):
        text = (HPC_DIR / name).read_text()
        assert "export BASIN_SOLVER=Mumps" in text
        assert "UmfPack fallback is not allowed" in text
        assert "SLURM_ARRAY_TASK_ID" in text

    # Verify N_ROWS bash array-bounds guard matches manifest lengths
    for fname, n_rows in (
        ("manifold150_f2_10hz.csv", 312),
        ("canonical_basins_t2_f2_10hz.csv", 96),
        ("case7_round0_f2_10hz.csv", 64),
        ("steep_dipping_wedge_p2.csv", 92),
    ):
        manifest = PART2_DIR / fname
        cmd = (
            f'MANIFEST="{manifest}"; '
            'N_ROWS=$(($(wc -l < "${MANIFEST}") - 1)); '
            f'test "$N_ROWS" -eq {n_rows}'
        )
        res = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Bounds guard check failed for {fname}: {res.stderr}"


def test_steep_dipping_wedge_p2_geometry() -> None:
    """Verify Steep-Dipping & Wedge manifest: 10 m bedrock, anti-clamping angles, zero NaNs."""
    # Ensure legacy ood_dipping remains untouched
    ood_f1 = np.load(REPO_ROOT / "data" / "vardomain" / "cache_t2" / "ood_dipping" / "rayleigh_f1.npy")
    assert len(ood_f1) == 960

    path = PART2_DIR / "steep_dipping_wedge_p2.csv"
    assert path.is_file()
    rows = sg.read_rows(path)

    n_dip = len(STEEP_ANGLES_DEG) * 2 * 2
    n_wedge = len(WEDGE_H_MAX_M) * len(WEDGE_H_MIN_M) * len(WEDGE_ANGLES_DEG) * 2
    assert len(rows) == n_dip + n_wedge == 92

    dip_angles_seen = set()
    wedge_hmin_seen = set()
    for r in rows:
        realized = verify_row_geometry(r)
        assert abs(realized - float(r["dip_deg"])) <= 0.35
        if r["stratum"] == "steep_dip_sweep":
            dip_angles_seen.add(float(r["dip_deg"]))
        else:
            wedge_hmin_seen.add(float(r["min_soil_m"]))

    assert dip_angles_seen == set(STEEP_ANGLES_DEG)
    assert wedge_hmin_seen == set(WEDGE_H_MIN_M)


def _run_opensees_2d_quad(
    vs_grid: np.ndarray,
    *,
    dx: float,
    dz: float,
    dt: float,
    duration: float,
    a0: float,
    a1: float,
    acc_in: np.ndarray,
    tie_1d: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Run a fast 2D PlaneStrain quad dynamic solve in local openseespy via UniformExcitation."""
    _preload_opensees_libs()
    import openseespy.opensees as ops

    nz, nx = vs_grid.shape
    rho = 2000.0
    nu = 0.3
    n_steps = len(acc_in)

    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 2)

    def nid(ix: int, iy: int) -> int:
        return iy * (nx + 1) + ix + 1

    # Bottom row iy=0 (z=nz*dz), top surface row iy=nz (z=0)
    for iy in range(nz + 1):
        for ix in range(nx + 1):
            ops.node(nid(ix, iy), ix * dx, iy * dz)

    for ix in range(nx + 1):
        ops.fix(nid(ix, 0), 1, 1)

    if tie_1d:
        for iy in range(1, nz + 1):
            for ix in range(1, nx + 1):
                ops.equalDOF(nid(0, iy), nid(ix, iy), 1, 2)
    else:
        # Tied periodic / shear-beam side walls for 2D wedge interior pilot
        for iy in range(1, nz + 1):
            ops.equalDOF(nid(0, iy), nid(nx, iy), 1, 2)

    # Group elements by unique Vs values (integer rounded to avoid duplicate materials)
    vs_bot_up = vs_grid[::-1, :]
    mat_map: dict[float, int] = {}
    ele_tag = 1
    for iy in range(nz):
        for ix in range(nx):
            v_val = round(float(vs_bot_up[iy, ix]), 2)
            if v_val not in mat_map:
                mtag = len(mat_map) + 1
                g_mod = rho * v_val * v_val
                e_mod = 2.0 * g_mod * (1.0 + nu)
                ops.nDMaterial("ElasticIsotropic", mtag, e_mod, nu, rho)
                mat_map[v_val] = mtag
            ops.element(
                "quad",
                ele_tag,
                nid(ix, iy),
                nid(ix + 1, iy),
                nid(ix + 1, iy + 1),
                nid(ix, iy + 1),
                1.0,
                "PlaneStrain",
                mat_map[v_val],
            )
            ele_tag += 1

    ops.timeSeries("Path", 1, "-dt", dt, "-values", *acc_in.tolist())
    ops.pattern("UniformExcitation", 1, 1, "-accel", 1)
    ops.rayleigh(a0, a1, 0.0, 0.0)
    ops.constraints("Transformation")
    ops.numberer("RCM")
    ops.system("ProfileSPD")
    ops.algorithm("Linear")
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")

    surf_rel = np.zeros((n_steps, nx + 1), dtype=np.float64)
    for k in range(n_steps):
        ok = ops.analyze(1, dt)
        if ok != 0:
            raise RuntimeError(f"OpenSees analyze failed at step {k}: code {ok}")
        for ix in range(nx + 1):
            surf_rel[k, ix] = ops.nodeAccel(nid(ix, nz), 1)

    ops.wipe()
    # Total acceleration at step k corresponds to time (k + 1) * dt
    surf_total = surf_rel[:-1, :] + acc_in[1:, None]
    return surf_total, acc_in[1:]


def test_openseespy_2d_dynamic_pilot_1d_and_steep_wedge() -> None:
    """Local 2D openseespy dynamic pilot (dt=0.01 s, f2=10.0 Hz): 1D TF match & 15-deg wedge stability."""
    dt = 0.01
    f2_hz = 10.0
    zeta = 0.025

    # Part A: Uniform 1D control column (40 m Vs=200 + 10 m Vs=1100 = 50 m)
    nz_soil, nz_rock = 40, 10
    vs_soil, vs_rock = 200.0, 1100.0
    vs_1d_ctrl = np.concatenate(
        [np.full((nz_soil, 1), vs_soil), np.full((nz_rock, 1), vs_rock)], axis=0
    )
    f1_ctrl = vs_soil / (4.0 * nz_soil)  # 1.25 Hz
    a0, a1 = rayleigh_coefficients(zeta, f1_ctrl, f2_hz)

    duration_a = 25.0
    t_a = np.arange(int(round(duration_a / dt))) * dt
    acc_a = seiskit_input_acceleration(2.5, 0.6, t_a, "acceleration")
    surf_a, base_a = _run_opensees_2d_quad(
        vs_1d_ctrl, dx=1.0, dz=1.0, dt=dt, duration=duration_a, a0=a0, a1=a1, acc_in=acc_a, tie_1d=True
    )
    assert np.isfinite(surf_a).all()
    assert 0.5 < float(np.max(np.abs(surf_a))) < 10.0

    freq = np.logspace(np.log10(0.4), np.log10(6.0), 150)
    h_2d = complex_tf_over_input(
        surf_a[:, :1], base_a, dt, freq, scale=1.0, window_s=100.0, water_level=1e-12
    )[0]
    h_1d = surface_over_within(
        freq, vs_1d_ctrl[:, 0], float(nz_soil + nz_rock), dz=1.0, xi=rayleigh_xi(freq, a0, a1)
    )
    mean_log_err = float(np.mean(np.abs(np.log(np.abs(h_2d)) - np.log(np.abs(h_1d)))))
    assert mean_log_err < 0.05, f"2D 1D-limit TF mismatch at dt=0.01s, f2=10Hz: {mean_log_err:.4f}"

    # Part B: Reduced-width 15-deg symmetric double-wedge pilot built from steep_dipping_wedge_p2.csv
    wedge_rows = sg.read_rows(PART2_DIR / "steep_dipping_wedge_p2.csv")
    row_15 = next(r for r in wedge_rows if r["sample_id"] == "sdw_wedge2_h40_e00_t15")
    vs_full, _, _ = sg.section_field(row_15)
    # Crop centered around the 15-deg symmetric double-wedge valley (width ~378.6 m) and coarsen to 5 m cells
    xc = int(round(0.5 * float(row_15["lx_m"])))
    vs_5m = vs_full[::5, xc - 200 : xc + 200 : 5]  # (10, 80) at 5 m cells (400 m wide x 50 m deep)

    f1_w = float(row_15["rayleigh_f1_hz"])
    f2_w = float(row_15["rayleigh_f2_hz"])
    assert f2_w == 10.0 and float(row_15["dt_s"]) == 0.01
    a0_w, a1_w = rayleigh_coefficients(zeta, f1_w, f2_w)

    duration_b = 8.0
    t_b = np.arange(int(round(duration_b / dt))) * dt
    acc_b = seiskit_input_acceleration(3.0, 0.5, t_b, "acceleration")
    surf_b, _ = _run_opensees_2d_quad(
        vs_5m, dx=5.0, dz=5.0, dt=dt, duration=duration_b, a0=a0_w, a1=a1_w, acc_in=acc_b, tie_1d=False
    )
    assert np.isfinite(surf_b).all()
    peaks = np.max(np.abs(surf_b), axis=0)
    assert float(peaks.min()) >= 0.8 and float(peaks.max()) < 10.0
    # Basin interior amplifies distinctly relative to outcropping rock flanks
    mid = len(peaks) // 2
    assert float(peaks[mid - 5 : mid + 5].mean()) > float(peaks[:4].mean())
    assert float(peaks[mid - 5 : mid + 5].mean()) > float(peaks[-4:].mean())
