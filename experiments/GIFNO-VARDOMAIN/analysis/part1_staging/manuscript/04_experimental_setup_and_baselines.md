# 4. Experimental Setup, Datasets, and Baselines

## 4.1 Pure $f_2 = 10.0\text{ Hz}$ Horizontal Datasets

All Part 1 experiments strictly enforce $f_2 = 10.0\text{ Hz}$ uniform-trend 2-layer soil–bedrock profiles with $10\text{ m}$ bedrock (`require_f2_10hz = True`):

1. **Primary IID Corpus (`cache_t2/iid`, $7,680$ runs, $\Delta t = 0.02\text{ s}$):**
   Each realization spans a $1500\text{ m}$ domain consisting of a $500\text{ m}$ active variable-soil strip ($x \in [500, 1000]\text{ m}$) flanked by $500\text{ m}$ laterally replicated 1D absorbing pads, with $21$ surface receivers spaced every $15\text{ m}$ ($x_{\mathrm{rel}} \in [100, 400]\text{ m}$, center station index $10$). The corpus comprises $256$ Sobol macro-parameterizations $(V_{s1} \in [101, 356]\text{ m/s},\ V_{s2} \in [767, 1464]\text{ m/s},\ H \in [15, 100]\text{ m},\ \mathrm{CoV} \in [0.10, 0.30],\ r_H \in [10, 100]\text{ m},\ a_{HV} \in [10, 48])$ $\times\ 30$ random-field seeds ($f_0 \in [0.31, 4.51]\text{ Hz}$, $f_1 \in [0.308, 3.000]\text{ Hz}$, $f_2 = 10.0\text{ Hz}$). Stratified group-disjoint splits yield $720$ validation records and $720$ held-out test records (`iid:test`: $24$ Sobol site groups $\times\ 30$ random-field seeds).

2. **Fine Time-Step Width-Generalization Suite (`width_gen_p1`, $31$ OpenSees FE domains, $\Delta t = 0.01\text{ s}$):**
   Constructed from $6$ independent Sobol site parameterizations (`m0..m5`, random-field seeds `7101–7106`, $10\text{ m}$ bedrock) extracted at five active variable-soil widths $W \in \{50, 100, 250, 1000, 1500\}\text{ m}$ from a $1500\text{ m}$ master random-field realization (`master_lx_m = 1500 m`) with $500\text{ m}$ free-field pads during OpenSees solves, plus a uniform 1D control `canon__wg_ctrl_cov0_w0100m.npz` ($\mathrm{CoV} = 0$, $W = 100\text{ m}$). Surface stations are packed at $2\text{ m}$ spacing; excluding a $5\text{ m}$ edge margin yields $n_{\mathrm{stations}} \in \{120, 270, 720, 2970, 4470\}$ interior stations across $W \in \{50, 100, 250, 1000, 1500\}\text{ m}$.

3. **Coarse Time-Step Narrow-Width Suite (`narrow_horiz_p1`, $19$ OpenSees FE domains, $\Delta t = 0.02\text{ s}$):**
   Shares the exact same $6$ Sobol macro-parameters (`m0..m5`), random-field seeds (`7101–7106`), $10\text{ m}$ bedrock, and $f_2 = 10.0\text{ Hz}$ across $W \in \{50, 100, 250\}\text{ m}$, plus the **bit-identical** $\mathrm{CoV} = 0$ control `canon__nh_ctrl_cov0_w100m.npz`, simulated at $\Delta t = 0.02\text{ s}$ (`master_lx_m = 500 m`). Because `m0..m5` differ in FFT realization grid size ($500\text{ m}$ vs. $1500\text{ m}$), matching-width comparisons ($50, 100, 250\text{ m}$) form a macro-parameter-matched suite comparison, while `ctrl_cov0_w100m` isolates the exact Newmark $\Delta t = 0.02\text{ s}$ vs. $0.01\text{ s}$ high-band numerical roll-off.

4. **Sub-Meter Vertical Correlation & Backus Homogenization Experiment (`eval_sub1m_rv_vs_1m.py`):**
   Evaluates $12$ representative Sobol sites from `cache_t2/iid` across six vertical correlation lengths $r_V \in \{0.15, 0.25, 0.40, 0.60, 1.00, 2.50\}\text{ m}$ ($\mathrm{CoV} = 0.25$, $r_H = 30\text{ m}$, $W = 500\text{ m}$) generated on a $\Delta z_{\mathrm{fine}} = 0.05\text{ m}$ grid ($20\times$ finer than $1\text{ m}$). Reference $0.05\text{ m}$ 1D transfer functions (`outcrop_tf_rayleigh`) are compared against three $1\text{ m}$ coarsenings: (i) naive $1\text{ m}$ point sampling, (ii) geometric/log-mean $\exp\langle \ln V_s \rangle$, and (iii) **Backus effective-modulus homogenization** $\langle V_s^{-2} \rangle^{-1/2}$, as well as operator residual drift $|\widehat{\Delta}_{\mathrm{TF}} - \widehat{\Delta}_{\mathrm{TF}}^{\mathrm{Backus\,1m}}|$.

## 4.2 Neural Operator Configurations (`IID-500m` vs. `IID-LocalScale`)

Under the identical 20-epoch cold-scratch pure-IID training budget (`f2 = 10.0 Hz`, `no_rayleigh_anchors = True`), we compare two `GSR-ResNO` configurations sharing the exact same `SeisCNO2Dv4` + `JointXFSurfaceWaveHead` parameter count (`5,985,313` parameters):
- **`GSR-ResNO (IID-500m)` (`h1_iid_500m`, fixed-width baseline):** Trained solely on $W = 500\text{ m}$ crops with fixed $384\text{ m}$ replicate edge padding, legacy gate stencils $(50, 200, 600, 1200)\text{ m}$, $R_{\mathrm{coarse}} = 500\text{ m}$, and unmasked `AxialDistanceAttentionX` (`alpha_mask_attn = False`, `min_decay_per_cell = 0.0`).
- **`GSR-ResNO (IID-LocalScale)` (`h4_iid_local_scale_r6k`, primary scale-calibrated operator):** Trained strictly on the same $500\text{ m}$ active variable-soil horizontal IID runs (never seeing $>500\text{ m}$ or $<500\text{ m}$ variable-soil zones during training), using local scattering gates $(15, 50, 125, 250)\text{ m}$, $R_{\mathrm{coarse}} = 250\text{ m}$, $\alpha$-masked `AxialDistanceAttentionX` (`alpha_mask_attn = True`, `min_decay_per_cell = 0.025`), and asymmetric 1D free-field buffer / outer replicate edge-pad jitter (`iid_widths = (500, 1000, 1500) m` across the $1500\text{ m}$ free-field-buffered FE mesh plus `pad_jitter_range = [96, 640] m`).

We also include frozen **`LOGLO-POD (P128n128)`** (`analysis/frozen/center_iid.npz`, linear-POD spectral decoder) for the harmonic-order ($f_0, 3f_0, 5f_0+$) and $H^1_f$ sharpness benchmark.

## 4.3 State-of-Practice (SoP) 1D Baselines

All SoP baselines (`v3/sop_baselines.py`) are evaluated using the exact same `outcrop_tf_rayleigh` physics and Rayleigh $(a_0, a_1)$ parameters as OpenSees 2D FE:
- **Toro (1995/2022, frozen known bedrock):** $N = 100$ Monte Carlo depth-dependent lognormal $V_s$ + NHPP intra-soil layer-thickness randomizations around each site's base profile with bedrock depth $H$ and $V_{s2}$ held fixed (`randomize_bedrock_depth = False`, `vary_bedrock_vs = False`) so known stratigraphy is not artificially smeared, combined via geometric mean $\exp(\overline{\ln|\mathrm{TF}|})$.
- **Passeri (2019/2020 TTS, frozen known bedrock):** $N = 100$ travel-time-scaled randomizations with $H$ and $V_{s2}$ held fixed (`randomize_bedrock_depth = False`, `vary_bedrock_vs = False`).
- **Pretell (2022/2023 spatial 1D averaging):** Geometric mean of $200$ (or up to $50$ on narrow active strips) 1D column $|\mathrm{TF}_{1\mathrm{D}}|$ evaluations sampled uniformly across the active $500\text{ m}$ strip (`pretell_500m`) or active width $W$ (`Pretell (active W)`).
- **$D_{\min}$-Multiplier (`Dmult`: `dmult_3x`, `dmult_6x`):** Single deterministic 1D column with small-strain damping scaled by $3\times$ or $6\times$ as an empirical proxy for scattering attenuation.

## 4.4 Paired Bootstrap 95% Confidence Intervals

Uncertainty quantification (`v3/eval_p1_dt_and_ci.py`, `analysis/bootstrap_ci.py`) uses $N_{\mathrm{draw}} = 2000$ paired bootstrap resamples (`seed = 42`, $\alpha = 0.05$) indexing identical resampled units across compared models so pooled ratio-of-means skills $S = 1 - \sum \mathcal{E}_{\mathrm{model}} / \sum \mathcal{E}_{1\mathrm{D}}$ and paired differences $\Delta S = S_A - S_B$ are evaluated on exact matched draws:
- **Track 1 (`iid:test`) & Harmonic Modes:** Both **record-level** ($n = 720$ records) and **site-cluster** ($n = 24$ independent Sobol site groups, keeping all $30$ RF seeds per site together) to guard against within-site correlation.
- **Width Generalization (`width_gen_p1`, `narrow_horiz_p1`):** Both **`master_cluster`** ($n_{\mathrm{masters}} = 6$ site parameterizations, $6^6$ discrete draws) and **`domain_record`** ($n_{\mathrm{domains}} = 6$ per single width, $18$ for $W < 500\text{ m}$, $12$ for $W > 500\text{ m}$), keeping all interior stations of a drawn FE domain together.
