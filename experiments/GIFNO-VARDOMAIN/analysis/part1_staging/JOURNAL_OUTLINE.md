# SDEE Journal Outline (Two-Paper Part 1 / Part 2 Structure)

**Program Title:** *GSR-ResNO: Accelerating Seismic Ground Site Response Analysis Using Residual Neural Operators*  
**Target Journal:** *Soil Dynamics and Earthquake Engineering* (Elsevier)  
**Canonical Notation & Visual Standards:** [`NOMENCLATURE.md`](NOMENCLATURE.md) ($\Delta_{\mathrm{TF}}(x, f)$ at co-located station $x$, Crameri `batlow` / `lajolla` / `vik` / `broc` 2D colormaps, Okabe–Ito 1D palette, `190 mm` double-column figures, vector `.pdf` + `600 dpi` `.png`, minimum text size $\ge 6.5\text{ pt}$).

---

## Program Split Overview (Rayleigh $f_2$ Physics Hygiene)

Following a corpus-wide Rayleigh second-anchor audit (`RAYLEIGH_F2_AUDIT.md`, `DATA.md`), the study is divided into two self-contained, physics-consistent *Soil Dynamics and Earthquake Engineering* (SDEE) companion papers:

1. **Part 1 (`part_1/`) — Horizontal Intra-Layer Spatially Variable Soils ($f_2 = 10.0\text{ Hz}$ Pure IID):**  
   Focuses exclusively on 2-layer uniform-trend horizontal soil–bedrock profiles with 2D intra-layer random-field heterogeneity ($r_H, \mathrm{CoV}, a_{HV}$), uniform Rayleigh second anchor $f_2 = 10.0\text{ Hz}$, fixed $10\text{ m}$ bedrock, and Rayleigh-free (`no_rayleigh_anchors = True`) cold-scratch training of **GSR-ResNO**, comparing the fixed-width baseline **`GSR-ResNO (IID-500m)`** against the local scattering-horizon operator **`GSR-ResNO (IID-LocalScale)`**. Covers $N=720$ center-station comparisons against State-of-Practice (SoP) 1D randomization (`Toro`, `Passeri`, `Pretell`, `Dmult`), local scattering-horizon calibration (`gate_radii_m = (15, 50, 125, 250) m`, `coarse_contrast_radius_m = 250.0 m`, $\alpha$-keyed `AxialDistanceAttentionX`, `pad_jitter_range = (96, 640)`), width generalization across $W \in [50, 1500]\text{ m}$, high-band $\Delta t$ integrator offset isolation ($\Delta t = 0.02\text{ s}$ vs. $0.01\text{ s}$), harmonic-mode & $H^1_f$ sharpness vs. `LOGLO-POD (P128n128)`, sub-meter $r_V$ Backus homogenization, and function-space operator certification.

2. **Part 2 (`part_2/`) — Non-Horizontal Stratigraphy, Sedimentary Basins, Steep-Dipping Wedges & Flow-Matching Refinement ($f_2 = 10.0\text{ Hz}$ Unified Corpus):**  
   Addresses inter-layer / geometric variability across non-horizontal interfaces, dipping strata, multi-layer valleys, sedimentary basins, and real cross-sections (`manifold150`, `canonical_basins_t2`, `case7_sections/round0`, and external basins `Treasure Island`, `Nice`, `Peyrusse`). Eliminates the legacy $f_2 = 3 f_1$ damping inconsistency across $\sim 411$ non-horizontal sections (standardizing on $f_2 = 10.0\text{ Hz}$, $\Delta t = 0.01\text{ s}$, `BASIN_SOLVER=Mumps`), introduces a controlled **Steep-Dipping & Wedge** benchmark ($\theta \in \{3^\circ, 6^\circ, 10^\circ, 15^\circ, 25^\circ\}$ plus single/double pinch-out wedges with $10\text{ m}$ bedrock) supplementing `ood_dipping`, and evaluates **GSR-ResNO** + **GSR-ResNO-FM** (`S3` 8-step Heun flow-matching refiner) on $|\mathrm{TF}(x, f)|$, $S_a(T)$, $\mathrm{KO}_{20}$/$\mathrm{KO}_{40}$, and zero-shot real basins.

*(Note: Legacy pre-split combined-paper exploratory assets remain archived at root `figures/` and `tables/`.)*

---

## Part 1 Outline (`part_1/`)

### Part 1 Manuscript Sections (`part_1/manuscript/`)
1. `00_front_matter_and_abstract.md` — Title, keywords, highlights, and structured abstract anchored on the Part 1 takeaways and paired 95% bootstrap CIs.
2. `01_introduction.md` — Limitations of 1D SoP randomization (`Toro`, `Passeri`, `Pretell`, `Dmult`), motivation for co-located 2D-to-1D residual neural operators, and Part 1 / Part 2 scope separation.
3. `02_problem_formulation_and_physics.md` — 2D elastodynamic SH outcrop transfer function $|\mathrm{TF}_{2\mathrm{D}}(x, f)|$, co-located 1D column prior $|\mathrm{TF}_{1\mathrm{D}}(x, f)|$, log-correction $\Delta_{\mathrm{TF}}(x, f)$, Rayleigh $f_2 = 10.0\text{ Hz}$ hygiene, FE dispersion cutoff $f_{\mathrm{res}}(x)$, and $\Delta t$ Newmark integration roll-off.
4. `03_methodology_ressiteno.md` — Exact **GSR-ResNO** operator architecture (`TravelTimeCoords`, `LocalContextStats`, `LateralHeterogeneityGate` $\alpha(x)$, `ParityEquivariantWrapper(SeisCNO2Dv4)` with `HighFreqScaleSkip2d` & `SelfComposingScatter2d`, `JointXFSurfaceWaveHead` with $\alpha$-keyed `AxialDistanceAttentionX`), local scattering-horizon calibration (`IID-LocalScale` vs. `IID-500m`), and `ShiftAwareSpectralLoss`.
5. `04_experimental_setup_and_baselines.md` — Pure $f_2 = 10.0\text{ Hz}$ datasets (`cache_t2/iid`, `narrow_horiz_p1`, `width_gen_p1`), sub-meter $r_V$ Backus experiment, `IID-500m` vs. `IID-LocalScale` model configurations, SoP implementations, `LOGLO-POD (P128n128)`, and paired record/cluster bootstrap CI methodology (`N_draw = 2000`, `seed = 42`).
6. `05_results_and_takeaways.md` — Comprehensive quantitative results comparing `GSR-ResNO (IID-LocalScale)` and `GSR-ResNO (IID-500m)` against 1D SoP baselines and `LOGLO-POD`, width generalization ($50\text{–}1500\text{ m}$), $\Delta t$ offset isolation, latent geometry, Backus homogenization, and operator certification.
7. `06_conclusions.md` — Engineering synthesis, practical 2D site-response guidance, and bridge to Part 2.

### Part 1 Figures (`part_1/figures/`)
- **`fig_p1_01_iid_vs_multidomain_tf2d.{pdf,png}`** — 2D spatial–spectral fields ($V_s$ in `batlow`, $|\mathrm{TF}|$ in `lajolla`, $\varepsilon_\Delta$ in `broc`, linear error in `vik`) across $W \in \{100, 500, 1500\}\text{ m}$ comparing `GSR-ResNO (IID-500m)` vs. `GSR-ResNO (IID-LocalScale)`.
- **`fig_p1_02a_skill_comparison.{pdf,png}`** — Track 1 center-station Skill $S$ (Mid, High, Overall) with 95% bootstrap CIs comparing `GSR-ResNO (IID-LocalScale)`, `GSR-ResNO (IID-500m)`, and 1D SoP baselines (`N = 720`).
- **`fig_p1_02b_harm_rate_and_severity.{pdf,png}`** — Track 1 harm rate (%) and paired error-difference quantiles ($\mathcal{E}_{L_1,\mathrm{model}} - \mathcal{E}_{L_1,1\mathrm{D}}$).
- **`fig_p1_02c_spectral_bias_vs_freq.{pdf,png}`** — Signed spectral bias $\varepsilon_\Delta(f)$ across $0.1\text{–}10\text{ Hz}$ with IQR envelopes.
- **`fig_p1_03_latent_coverage.{pdf,png}`** — 3D t-SNE, TwoNN intrinsic dimension, and participation ratio ($\mathrm{PR}$) across training/test widths and $\mathrm{CoV}$ strata for `IID-500m` and `IID-LocalScale`.
- **`fig_p1_04_tf_vs_freq_sop_models.{pdf,png}`** — Representative low/mid/high-$\mathrm{CoV}$ center-station $|\mathrm{TF}(f)|$ spectra vs. SoP baselines.
- **`fig_p1_05_cov_sensitivity.{pdf,png}`** — Skill $S$ sensitivity across $\mathrm{CoV}_{V_s}$ quintiles in Mid and High bands.
- **`fig_p1_05b_rh_ahv_sensitivity.{pdf,png}`** — Skill $S$ sensitivity across $r_H$ and anisotropy $a_{HV} = r_H / r_V$ quintiles.
- **`fig_p1_06_f0_and_peak_amp.{pdf,png}`** — Fundamental frequency shift $\Delta f_0 / f_0$ and peak amplitude ratio distributions.
- **`fig_p1_07_spatial_coherence.{pdf,png}`** — Cross-station spatial coherence $\rho(\Delta x)$ and within-site spatial log-std $\sigma_{\ln,\mathrm{spatial}}(f)$.
- **`fig_p1_08_corr_vs_l1_misfit.{pdf,png}`** — Scale-blind Pearson $r$ vs. scale-aware Lin's CCC against Skill $S$.
- **`fig_p1_09_higher_modes_analysis.{pdf,png}`** — Harmonic-order skill $S(f/f_0)$, grouped mode bars ($f_0, 3f_0, 5f_0+$) with 95% bootstrap CIs, and $H^1_f$ spectral sharpness vs. `LOGLO-POD (P128n128)`.
- **`fig_p1_10_operator_meshfree_superres_cert.{pdf,png}`** — Discretization invariance (CNO vs. raw), zero-shot $15 \to 1\text{ m}$ spatial super-resolution, $\pm 5\%\,V_s$ perturbation tube, and pooled width generalization ($50\text{–}1500\text{ m}$) with 95% bootstrap CIs.
- **`fig_p1_11_narrow_widths_fe_skill.{pdf,png}`** — Width generalization ($50\text{–}1500\text{ m}$, $\Delta t = 0.01\text{ s}$) in Mid and High bands with 95% bootstrap CIs plus $100\text{ m}$ spatial $\Delta_{\mathrm{TF}}(x, 2\text{ Hz})$ profile.
- **`fig_p1_11b_dt_offset_comparison.{pdf,png}`** — High-band $\Delta t$ integrator offset isolation: bit-identical $\mathrm{CoV}=0$ $100\text{ m}$ control ($\Delta t = 0.02\text{ s}$ vs. $0.01\text{ s}$) and matching-width ($50, 100, 250\text{ m}$) vs. extrapolation ($1000, 1500\text{ m}$) skill curves for `IID-LocalScale`, `IID-500m`, and `Pretell (active W)`.
- **`fig_p1_12_sub1m_rv_backus.{pdf,png}`** — Sub-meter $r_V \in [0.15, 2.5]\text{ m}$ 1D aliasing vs. $1\text{ m}$ Backus effective-modulus homogenization $\langle V_s^{-2} \rangle^{-1/2}$ for `IID-LocalScale` and `IID-500m`.

### Part 1 Tables (`part_1/tables/`)
- `track1_center_sop_metrics.{csv,tex}` — Center-station metrics ($N = 720$) with paired 95% bootstrap CIs (record & 24-site cluster) for `IID-LocalScale`, `IID-500m`, and 1D SoP baselines.
- `pairwise_bootstrap_ci.{csv,tex}` — Paired 95% bootstrap $\Delta S$, $\Delta \mathcal{E}_{L_1}$, $\Delta\mathrm{KO}_{20}$, $\Delta\mathrm{harm}$, and win rates comparing `GSR-ResNO (IID-LocalScale)` against `GSR-ResNO (IID-500m)` and the 1D SoP baselines (record & site-cluster).
- `track1_cov_stratified.{csv,tex}` — $\mathrm{CoV}$ tertile-stratified skill, harm rate, and $\mathcal{E}_{L_1}$ with 95% bootstrap CIs.
- `track1_tf_diff_diagnostics.{csv,tex}` — Signed mid/high bias, $f_0$ shift, and peak amplitude ratio diagnostics.
- `failure_mode_correlations.{csv,tex}` — Spearman rank correlations of physical site parameters with per-record $\mathcal{E}_{L_1}$.
- `track2_2d_heatmap_width_ablation.{csv,tex}` — Multi-station 2D width-bucket ($W<500$, $W=500$, $W>500\text{ m}$) evaluation with 95% bootstrap CIs.
- `narrow_widths_fe_metrics.{csv,tex}` — Per-width ($50, 100, 250, 1000, 1500\text{ m}$) `width_gen_p1` ($\Delta t = 0.01\text{ s}$) metrics with 95% bootstrap CIs.
- `dt_offset_comparison.{csv,tex}` — `narrow_horiz_p1` ($\Delta t = 0.02\text{ s}$) vs. `width_gen_p1` ($\Delta t = 0.01\text{ s}$) side-by-side metrics, $\mathrm{CoV}=0$ controls, and $\Delta S_{\Delta t}$.
- `higher_modes_metrics.{csv,tex}` — Harmonic-window ($f_0, 3f_0, 5f_0+$) and $H^1_f$ sharpness metrics with 95% bootstrap CIs vs. `LOGLO-POD (P128n128)`.
- `operator_certification_metrics.{csv,tex}` — Off-grid smoothness, CNO discretization invariance, spatial/spectral super-resolution, exact $\mathrm{CoV}=0$/$Z_2$ certificates, $\pm 1\text{–}5\%$ perturbation tubes, and pooled width skills.
- `latent_coverage_metrics.{csv,tex}` — Participation ratio, TwoNN intrinsic dimension, NN distances, and t-SNE trustworthiness.
- `sub1m_rv_backus_metrics.{csv,tex}` — Sub-meter $r_V$ 1D error and 2D operator residual drift under naive, log-mean, and Backus $1\text{ m}$ homogenization.

---

## Part 2 Outline (`part_2/`)

Detailed specification maintained in [`part_2/PART2_SPEC.md`](part_2/PART2_SPEC.md):
- **Corpus Cleanup ($f_2 = 10.0\text{ Hz}$, $\Delta t = 0.01\text{ s}$):** Re-simulation of all $\sim 411$ non-horizontal sections (`manifold150`, `canonical_basins_t2`, `case7_sections/round0`, `ti`, `nice`, `nice_pey`) under `BASIN_SOLVER=Mumps`.
- **Steep-Dipping & Wedge Benchmark:** Controlled dip sweep $\theta \in \{3^\circ, 6^\circ, 10^\circ, 15^\circ, 25^\circ\}$ and single/double pinch-out wedges ($10\text{ m}$ bedrock) supplementing `ood_dipping`.
- **Unified Multi-Geometry Evaluation:** Retrained `GSR-ResNO` + `GSR-ResNO-FM` (`S3` 8-step Heun ODE refiner) scored with paired 95% bootstrap CIs on $|\mathrm{TF}(x, f)|$, $S_a(T)$, $\mathrm{KO}_{20}$/$\mathrm{KO}_{40}$, and zero-shot external basins.
