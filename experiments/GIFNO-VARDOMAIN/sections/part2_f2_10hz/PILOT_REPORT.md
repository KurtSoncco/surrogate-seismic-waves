# Part 2 Physics Cleanup (`f2 = 10.0 Hz`, `dt = 0.01 s`) & Steep-Dipping/Wedge Pilot Report

## 1. Generated Clean Manifests (`experiments/GIFNO-VARDOMAIN/sections/part2_f2_10hz/`)

| Manifest | Rows | $f_1$ Range (Hz) | $f_2$ (Hz) | `dt_s` | Duration (s) | Damping Family | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `manifold150_f2_10hz.csv` | `312` | `0.2089–1.5279` | `10.0` | `0.01` | `50.0` | `qvs`, `explicit` (preserved) | `was_solved_301 = 1` for `301` legacy solved `man_*` IDs |
| `manifold150_wide_f2_10hz.csv` | `34` | `0.4794–1.4682` | `10.0` | `0.01` | `50.0` | `qvs`, `explicit` (preserved) | `was_solved_301 = 1` for all `34` wide sections |
| `canonical_basins_t2_f2_10hz.csv` | `96` | `0.3536–2.6704` | `10.0` | `0.01` | `100.0` | `qvs`, `explicit` (preserved) | `is_cached_local_43 = 1` for `43` locally cached `canon__*.npz` |
| `case7_round0_f2_10hz.csv` | `64` | `0.4382–1.4983` | `10.0` | `0.01` | `50.0` | `explicit` | Standardizes legacy `15 s` / `f2 = 3*f1` `round0` |
| `external_sections_f2_10hz.csv` | `3` | `0.6008–1.7987` | `10.0` | `0.01` | `100.0` | `qvs` | `ti_center` (`150x2000`), `nice` (`75x2000`), `nice_pey` (`79x1500`) |
| `steep_dipping_wedge_p2.csv` | `92` | `0.6250–1.2500` | `10.0` | `0.01` | `30.0 / 50.0` | `qvs` | `20` steep-dip ramps (`3–25 deg`) + `72` pinch-out wedges (`6–25 deg`), `10 m` bedrock |

## 2. Ready-to-Run Savio Scripts (`experiments/GIFNO-VARDOMAIN/hpc/`)
- `savio_part2_f2_10hz_sections.slurm` — Reusable array job (`BASIN_SOLVER=Mumps`, `SECTION_PAD_M=500`, `UmfPack` fallback abort guard, `N_ROWS` `SLURM_ARRAY_TASK_ID` bounds guard exiting `0` cleanly when `SLURM_ARRAY_TASK_ID >= N_ROWS`).
- `savio_external_f2_10hz.py` + `savio_part2_f2_10hz_external.slurm` — External site runner (`--site {ti,nice,nice_pey}`, `--f2-hz 10.0`, `--dt-s 0.01`, `--duration-s 100.0`) preserving exact rock thresholds (`ti`: `vs > 760`, `nice`: `vs >= 1399`, `nice_pey`: `vs >= 999` + `(79, 1500)` bedrock-edge check) without modifying legacy `savio_{ti,nice,nice_pey}.py`.
- `savio_steep_wedge_p2.slurm` — Array job (`0-91%24`) for `steep_dipping_wedge_p2.csv` with `BASIN_SOLVER=Mumps`, `UmfPack` guard, and `N_ROWS` bounds guard.

## 3. Local Pilot Physics Validation (`experiments/GIFNO-VARDOMAIN/tests/test_part2_physics_pilot.py`)
Executed locally with `.venv/bin/python` + `openseespy` (`3.7.1.2`) without `seiskit` or cluster submissions:
- **Manifest & Geometry Checks:** All `312 + 34 + 96 + 64 + 3 + 92` rows satisfy `rayleigh_f2_hz == 10.0`, `dt_s == 0.01`, `0.2 <= rayleigh_f1_hz <= 3.0`, zero NaNs, and preserved `damping_family`. Every row in `steep_dipping_wedge_p2.csv` enforces `10 m` bedrock, explicit `min_soil_m` (including `0.0 m`), and realizes target dip $\theta$ on `contact_depth(row, x)` with `0.000 deg` discretization error (zero silent `trapezoid` clamping). Legacy `ood_dipping` (`960` runs) remains untouched.
- **2D `openseespy` Dynamic Pilot (`dt = 0.01 s`, `f2 = 10.0 Hz`, matched `(a0, a1)`):**
  - Uniform 1D control column (`40 m` soil $V_s = 200\text{ m/s}$ + `10 m` bedrock $V_s = 1100\text{ m/s}$, `f1 = 1.25 Hz`, `f2 = 10.0 Hz`): Newmark trapezoidal integration at `dt = 0.01 s` is numerically stable, produces finite surface accelerations, and matches `section_1d.surface_over_within` (`mean |log|TF_2D| - log|TF_1D|| = 0.0238 < 0.05` across `0.4–6.0 Hz`).
  - Reduced-width `15 deg` symmetric double-wedge pilot (`sdw_wedge2_h40_e00_t15`, coarsened interior, `f1 = 1.25 Hz`, `f2 = 10.0 Hz`, `dt = 0.01 s`): completes cleanly with finite surface accelerations and physically consistent basin-interior amplification over outcropping bedrock flanks.
- **Pytest Verification:** `5 passed in 24.79s`.
