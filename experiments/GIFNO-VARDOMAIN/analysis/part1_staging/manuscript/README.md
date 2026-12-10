# SDEE Part 1 Manuscript & Canonical Assets

**Title:** *GSR-ResNO: Accelerating Seismic Ground Site Response Analysis Using Residual Neural Operators — Part 1: Horizontal Intra-Layer Random-Field Heterogeneity*  
**Standards:** [`../../NOMENCLATURE.md`](../../NOMENCLATURE.md) and [`../../JOURNAL_OUTLINE.md`](../../JOURNAL_OUTLINE.md)  
**Canonical Exporter:** `experiments/GIFNO-VARDOMAIN/v3/build_part1_sdee_assets.py`  
**Neural Operator Comparisons in Part 1 Paper:** `GSR-ResNO (IID-500m)` vs. `GSR-ResNO (IID-LocalScale)` (other exploratory ablations archived internally)  
**CI Source:** `experiments/GIFNO-VARDOMAIN/analysis/part1_ci/` ($N_{\mathrm{draw}} = 2000$, `seed = 42`, $\alpha = 0.05$)

## Manuscript Sections (`part_1/manuscript/`)

1. [`00_front_matter_and_abstract.md`](00_front_matter_and_abstract.md) — Title, keywords, highlights, and structured abstract.
2. [`01_introduction.md`](01_introduction.md) — Engineering motivation, co-located residual paradigm, Part 1 / Part 2 division, and core takeaways.
3. [`02_problem_formulation_and_physics.md`](02_problem_formulation_and_physics.md) — $\Delta_{\mathrm{TF}}(x, f)$ formulation, Rayleigh $f_2 = 10.0\text{ Hz}$ hygiene, $f_{\mathrm{res}}(x)$, $\Delta t$ Newmark roll-off, and pooled skill metrics.
4. [`03_methodology_ressiteno.md`](03_methodology_ressiteno.md) — `GSR-ResNO` (`SeisOperatorV3` / `SeisCNO2Dv4` / `JointXFSurfaceWaveHead`) architecture, local scattering-horizon calibration (`IID-LocalScale` vs. `IID-500m`), and `ShiftAwareSpectralLoss`.
5. [`04_experimental_setup_and_baselines.md`](04_experimental_setup_and_baselines.md) — Pure $f_2 = 10.0\text{ Hz}$ datasets (`cache_t2/iid`, `width_gen_p1`, `narrow_horiz_p1`), Backus sub-meter experiment, `IID-500m` vs. `IID-LocalScale`, SoP baselines, `LOGLO-POD`, and bootstrap CI design.
6. [`05_results_and_takeaways.md`](05_results_and_takeaways.md) — Quantitative findings across Takeaways 1–3, $\Delta t$ offset isolation, harmonic modes, Backus homogenization, and operator certification.
7. [`06_conclusions.md`](06_conclusions.md) — Conclusions and bridge to Part 2.

## Hygiene & Scope Notes

- **2-Model Neural Operator Paper Scope:** Part 1 tables (`../tables/*.{csv,tex}`), figures (`../figures/*.{pdf,png}`), manuscript prose, and `JOURNAL_OUTLINE.md` include strictly `GSR-ResNO (IID-500m)` and `GSR-ResNO (IID-LocalScale)` alongside 1D State-of-Practice baselines (`Toro`, `Passeri`, `Pretell`, `Dmult`) and `LOGLO-POD (P128n128)`. Internal-only neural ablations are archived outside the canonical Part 1 paper directory.
- **Rayleigh $f_2 = 10.0\text{ Hz}$ Purity:** All Part 1 tables and figures contain **zero** rows or panels from `f2 = 3 * f1` or non-horizontal campaigns (`manifold`, `ood_dipping`, `ood_three_layer`, `S2`, or `S0+S2`).
- **Legacy Figure Archival:** Stale pre-refactor figure `fig_p1_02_center_station_sop_dmult.{png,pdf}` (superseded by `fig_p1_02a_skill_comparison`, `fig_p1_02b_harm_rate_and_severity`, and `fig_p1_02c_spectral_bias_vs_freq`) has been archived to `sdee_paper/appendix/legacy/`.
