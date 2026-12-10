# Part 1 High-Band `dt` Offset Verification & Paired 95% Bootstrap CI Report

## 1. `h4_iid_local_scale_r6k` Consistency Probes & `cache_t2` Evaluation (`eval_v3.json`)

- `probe_homogeneous_max`: `0.0` (expected `0.0`)
- `probe_cov0_max`: `0.0` (expected `0.0`)
- `probe_mirror_max`: `0.00010147690773010254` (expected `<= 1e-5`)
- `iid:test` (all 21 stations, masked $f \le f_{\mathrm{res}}$): `n_records=720`, `harm_rate_overall=0.0`
  - `low`: `v3_log_l1=0.0046`, `col_log_l1=0.0173`, `skill=0.7345`
  - `mid`: `v3_log_l1=0.0215`, `col_log_l1=0.1135`, `skill=0.8104`
  - `high`: `v3_log_l1=0.0865`, `col_log_l1=0.2242`, `skill=0.6143`
  - `overall`: `v3_log_l1=0.0356`, `col_log_l1=0.1171`, `skill=0.6958`

## 2. `dt = 0.02 s` (`narrow_horiz_p1`) vs. `dt = 0.01 s` (`width_gen_p1`) High-Band Offset

### Realization Semantics & Sample Size Labeling
- narrow_horiz_p1 (master_lx_m=500 m, dt=0.02 s) and width_gen_p1 (master_lx_m=1500 m, dt=0.01 s) share identical macro-parameters (H, Vs1, Vs2, CoV, rH, rV) and rf_seed (7101-7106) across m0..m5 at matching widths {50, 100, 250} m, but differ in FFT random-field realizations because of master_lx_m; ctrl_cov0_w100m (CoV=0) is bit-identical in Vs(x, z) across both suites and directly isolates the Newmark dt=0.02 s vs dt=0.01 s high-band (2.5-10 Hz) numerical roll-off.
- **Cluster vs. Station Labeling**: Both suites have $n_{\mathrm{masters}} = 6$ independent Sobol site parameterizations (`m0..m5`, seeds `7101–7106`), with $n_{\mathrm{stations}} \in \{120, 270, 720, 2970, 4470\}$ active interior stations (`5 m` edge margin excluded) at $W \in \{50, 100, 250, 1000, 1500\}\text{ m}$ respectively. Because $n_{\mathrm{masters}} = 6$ yields $6^6$ discrete cluster draws, `bootstrap_ci_width_gen.{csv,json}` reports both `master_cluster` ($n_{\mathrm{units}} = 6$) and `domain_record` ($n_{\mathrm{units}} = n_{\mathrm{domains}}$, resampling FE domains `sample_id` with all interior stations kept together per `bootstrap_ci.py`).

### Bit-Identical `CoV = 0` Outcrop Control (`ctrl_cov0_w100m`, $W = 100\text{ m}$)
- `narrow_horiz_p1` (`dt = 0.02 s`): Mid FE-vs-1D $|\varepsilon| = 0.0062$, **High FE-vs-1D $|\varepsilon| = 0.3182$**
- `width_gen_p1` (`dt = 0.01 s`): Mid FE-vs-1D $|\varepsilon| = 0.0076$, **High FE-vs-1D $|\varepsilon| = 0.0940$**

### Matching-Width (`50, 100, 250 m`) & Extrapolation (`1000, 1500 m`) Summary for `GSR-ResNO (IID-LocalScale)`

| Suite | `dt` (s) | $W$ (m) | Band | $S$ | $\mathcal{E}_{L_1}$ | $\mathcal{E}_{L_1,1\mathrm{D}}$ | $\Delta S_{dt} = S(0.02)-S(0.01)$ |
|---|---:|---:|---|---:|---:|---:|---:|
| `narrow_horiz_p1` | 0.02 | 50 | `mid` | 0.7849 | 0.0163 | 0.0756 | -0.0239 |
| `narrow_horiz_p1` | 0.02 | 50 | `high` | 0.0720 | 0.3582 | 0.3859 | -0.2479 |
| `narrow_horiz_p1` | 0.02 | 50 | `overall` | 0.2164 | 0.1152 | 0.1470 | -0.2970 |
| `narrow_horiz_p1` | 0.02 | 100 | `mid` | 0.8075 | 0.0156 | 0.0811 | -0.0690 |
| `narrow_horiz_p1` | 0.02 | 100 | `high` | 0.0977 | 0.3592 | 0.3981 | -0.3024 |
| `narrow_horiz_p1` | 0.02 | 100 | `overall` | 0.2481 | 0.1148 | 0.1527 | -0.3588 |
| `narrow_horiz_p1` | 0.02 | 250 | `mid` | 0.8345 | 0.0174 | 0.1051 | -0.0217 |
| `narrow_horiz_p1` | 0.02 | 250 | `high` | 0.0730 | 0.3728 | 0.4022 | -0.3493 |
| `narrow_horiz_p1` | 0.02 | 250 | `overall` | 0.2686 | 0.1196 | 0.1636 | -0.3113 |
| `width_gen_p1` | 0.01 | 50 | `mid` | 0.8087 | 0.0169 | 0.0883 | -0.0239 |
| `width_gen_p1` | 0.01 | 50 | `high` | 0.3199 | 0.1168 | 0.1717 | -0.2479 |
| `width_gen_p1` | 0.01 | 50 | `overall` | 0.5134 | 0.0427 | 0.0878 | -0.2970 |
| `width_gen_p1` | 0.01 | 100 | `mid` | 0.8765 | 0.0147 | 0.1188 | -0.0690 |
| `width_gen_p1` | 0.01 | 100 | `high` | 0.4002 | 0.1197 | 0.1995 | -0.3024 |
| `width_gen_p1` | 0.01 | 100 | `overall` | 0.6069 | 0.0427 | 0.1087 | -0.3588 |
| `width_gen_p1` | 0.01 | 250 | `mid` | 0.8562 | 0.0145 | 0.1011 | -0.0217 |
| `width_gen_p1` | 0.01 | 250 | `high` | 0.4222 | 0.1296 | 0.2244 | -0.3493 |
| `width_gen_p1` | 0.01 | 250 | `overall` | 0.5799 | 0.0457 | 0.1089 | -0.3113 |
| `width_gen_p1` | 0.01 | 1000 | `mid` | 0.7696 | 0.0241 | 0.1047 | NaN |
| `width_gen_p1` | 0.01 | 1000 | `high` | 0.3916 | 0.1365 | 0.2243 | NaN |
| `width_gen_p1` | 0.01 | 1000 | `overall` | 0.5330 | 0.0514 | 0.1101 | NaN |
| `width_gen_p1` | 0.01 | 1500 | `mid` | 0.7448 | 0.0264 | 0.1036 | NaN |
| `width_gen_p1` | 0.01 | 1500 | `high` | 0.4053 | 0.1367 | 0.2299 | NaN |
| `width_gen_p1` | 0.01 | 1500 | `overall` | 0.5290 | 0.0525 | 0.1114 | NaN |

## 3. Track 1 Center-Station Paired 95% Bootstrap CIs (`iid:test`, `N=720` records, `24` site clusters)

| Unit | Model B | Band | $\Delta S$ (`IID-LocalScale` $-$ B) | 95% CI | Win Rate |
|---|---|---|---|---|---|
| `record` | `GSR-ResNO (IID-500+pads)` | `mid` | +0.0039 | [+0.0016, +0.0062] | 0.561 [0.524, 0.597] |
| `record` | `GSR-ResNO (IID-500+pads)` | `high` | +0.0049 | [+0.0018, +0.0081] | 0.556 [0.521, 0.594] |
| `record` | `GSR-ResNO (IID-500+pads)` | `overall` | +0.0040 | [+0.0021, +0.0061] | 0.572 [0.536, 0.610] |
| `record` | `GSR-ResNO (IID-500m)` | `mid` | +0.0253 | [+0.0223, +0.0284] | 0.797 [0.767, 0.828] |
| `record` | `GSR-ResNO (IID-500m)` | `high` | +0.0023 | [-0.0013, +0.0059] | 0.533 [0.500, 0.571] |
| `record` | `GSR-ResNO (IID-500m)` | `overall` | +0.0115 | [+0.0091, +0.0139] | 0.669 [0.635, 0.703] |
| `record` | `GSR-ResNO (S0+IID-500m)` | `mid` | +0.0347 | [+0.0310, +0.0382] | 0.799 [0.768, 0.828] |
| `record` | `GSR-ResNO (S0+IID-500m)` | `high` | +0.0364 | [+0.0320, +0.0410] | 0.750 [0.718, 0.781] |
| `record` | `GSR-ResNO (S0+IID-500m)` | `overall` | +0.0349 | [+0.0319, +0.0379] | 0.836 [0.810, 0.863] |
| `record` | `GSR-ResNO (S0+IID-500m lowLR)` | `mid` | +0.0488 | [+0.0444, +0.0530] | 0.849 [0.824, 0.875] |
| `record` | `GSR-ResNO (S0+IID-500m lowLR)` | `high` | +0.0847 | [+0.0786, +0.0905] | 0.894 [0.872, 0.917] |
| `record` | `GSR-ResNO (S0+IID-500m lowLR)` | `overall` | +0.0684 | [+0.0646, +0.0723] | 0.940 [0.922, 0.957] |
| `record` | `pretell_500m` | `mid` | +0.6499 | [+0.6222, +0.6795] | 1.000 [1.000, 1.000] |
| `record` | `pretell_500m` | `high` | +0.7411 | [+0.7132, +0.7700] | 0.997 [0.993, 1.000] |
| `record` | `pretell_500m` | `overall` | +0.6951 | [+0.6728, +0.7187] | 1.000 [1.000, 1.000] |
| `record` | `toro` | `mid` | +1.2653 | [+1.2184, +1.3158] | 0.999 [0.996, 1.000] |
| `record` | `toro` | `high` | +0.9892 | [+0.9595, +1.0213] | 1.000 [1.000, 1.000] |
| `record` | `toro` | `overall` | +1.0992 | [+1.0717, +1.1282] | 1.000 [1.000, 1.000] |
| `record` | `passeri` | `mid` | +1.2239 | [+1.1781, +1.2740] | 1.000 [1.000, 1.000] |
| `record` | `passeri` | `high` | +1.0794 | [+1.0477, +1.1130] | 1.000 [1.000, 1.000] |
| `record` | `passeri` | `overall` | +1.1486 | [+1.1197, +1.1810] | 1.000 [1.000, 1.000] |
| `record` | `dmult_3x` | `mid` | +1.8576 | [+1.7903, +1.9308] | 1.000 [1.000, 1.000] |
| `record` | `dmult_3x` | `high` | +2.3878 | [+2.2891, +2.4926] | 1.000 [1.000, 1.000] |
| `record` | `dmult_3x` | `overall` | +2.2704 | [+2.1968, +2.3483] | 1.000 [1.000, 1.000] |
| `site_cluster` | `GSR-ResNO (IID-500+pads)` | `mid` | +0.0039 | [+0.0024, +0.0054] | 0.542 [0.333, 0.750] |
| `site_cluster` | `GSR-ResNO (IID-500+pads)` | `high` | +0.0049 | [+0.0017, +0.0084] | 0.458 [0.292, 0.667] |
| `site_cluster` | `GSR-ResNO (IID-500+pads)` | `overall` | +0.0040 | [+0.0024, +0.0058] | 0.500 [0.292, 0.708] |
| `site_cluster` | `GSR-ResNO (IID-500m)` | `mid` | +0.0253 | [+0.0216, +0.0297] | 1.000 [1.000, 1.000] |
| `site_cluster` | `GSR-ResNO (IID-500m)` | `high` | +0.0023 | [-0.0012, +0.0053] | 0.500 [0.292, 0.667] |
| `site_cluster` | `GSR-ResNO (IID-500m)` | `overall` | +0.0115 | [+0.0092, +0.0137] | 0.750 [0.582, 0.917] |
| `site_cluster` | `GSR-ResNO (S0+IID-500m)` | `mid` | +0.0347 | [+0.0289, +0.0412] | 1.000 [1.000, 1.000] |
| `site_cluster` | `GSR-ResNO (S0+IID-500m)` | `high` | +0.0364 | [+0.0315, +0.0416] | 0.875 [0.749, 1.000] |
| `site_cluster` | `GSR-ResNO (S0+IID-500m)` | `overall` | +0.0349 | [+0.0306, +0.0392] | 1.000 [1.000, 1.000] |
| `site_cluster` | `GSR-ResNO (S0+IID-500m lowLR)` | `mid` | +0.0488 | [+0.0396, +0.0591] | 1.000 [1.000, 1.000] |
| `site_cluster` | `GSR-ResNO (S0+IID-500m lowLR)` | `high` | +0.0847 | [+0.0749, +0.0946] | 1.000 [1.000, 1.000] |
| `site_cluster` | `GSR-ResNO (S0+IID-500m lowLR)` | `overall` | +0.0684 | [+0.0617, +0.0759] | 1.000 [1.000, 1.000] |
| `site_cluster` | `pretell_500m` | `mid` | +0.6499 | [+0.5795, +0.7396] | 1.000 [1.000, 1.000] |
| `site_cluster` | `pretell_500m` | `high` | +0.7411 | [+0.6686, +0.8168] | 1.000 [1.000, 1.000] |
| `site_cluster` | `pretell_500m` | `overall` | +0.6951 | [+0.6257, +0.7754] | 1.000 [1.000, 1.000] |
| `site_cluster` | `toro` | `mid` | +1.2653 | [+1.1602, +1.3770] | 1.000 [1.000, 1.000] |
| `site_cluster` | `toro` | `high` | +0.9892 | [+0.9058, +1.0870] | 1.000 [1.000, 1.000] |
| `site_cluster` | `toro` | `overall` | +1.0992 | [+1.0273, +1.1850] | 1.000 [1.000, 1.000] |
| `site_cluster` | `passeri` | `mid` | +1.2239 | [+1.1199, +1.3401] | 1.000 [1.000, 1.000] |
| `site_cluster` | `passeri` | `high` | +1.0794 | [+1.0077, +1.1585] | 1.000 [1.000, 1.000] |
| `site_cluster` | `passeri` | `overall` | +1.1486 | [+1.0782, +1.2268] | 1.000 [1.000, 1.000] |
| `site_cluster` | `dmult_3x` | `mid` | +1.8576 | [+1.6442, +2.1137] | 1.000 [1.000, 1.000] |
| `site_cluster` | `dmult_3x` | `high` | +2.3878 | [+1.9798, +2.8461] | 1.000 [1.000, 1.000] |
| `site_cluster` | `dmult_3x` | `overall` | +2.2704 | [+1.9967, +2.5859] | 1.000 [1.000, 1.000] |

## 4. Higher-Modes & $H^1_f$ 95% Bootstrap CIs (`iid:test`, `record` vs `site_cluster`)

| Unit | Method | Mode | $S$ [95% CI] | $\Delta S$ vs `LOGLO-POD (P128n128)` [95% CI] |
|---|---|---|---|---|
| `record` | `pretell_500m` | `mode_0_f0` | 0.2693 [0.2323, 0.3032] | -0.3383 [-0.3733, -0.3040] |
| `record` | `pretell_500m` | `mode_1_3f0` | 0.0821 [0.0434, 0.1210] | -0.4022 [-0.4378, -0.3667] |
| `record` | `pretell_500m` | `mode_2p_5f0p` | -0.1589 [-0.1932, -0.1271] | -0.4414 [-0.4755, -0.4072] |
| `record` | `pretell_500m` | `h1f_high` | 0.0585 [0.0425, 0.0735] | -0.0514 [-0.0674, -0.0349] |
| `record` | `dmult_3x` | `mode_0_f0` | -1.1228 [-1.2197, -1.0344] | -1.7304 [-1.8234, -1.6460] |
| `record` | `dmult_3x` | `mode_1_3f0` | -0.6439 [-0.7121, -0.5771] | -1.1282 [-1.1934, -1.0664] |
| `record` | `dmult_3x` | `mode_2p_5f0p` | -1.4960 [-1.5888, -1.4065] | -1.7785 [-1.8756, -1.6862] |
| `record` | `dmult_3x` | `h1f_high` | -0.1037 [-0.1222, -0.0860] | -0.2136 [-0.2339, -0.1946] |
| `record` | `LOGLO-POD (P128n128)` | `mode_0_f0` | 0.6076 [0.5867, 0.6272] | +0.0000 [+0.0000, +0.0000] |
| `record` | `LOGLO-POD (P128n128)` | `mode_1_3f0` | 0.4843 [0.4662, 0.5034] | +0.0000 [+0.0000, +0.0000] |
| `record` | `LOGLO-POD (P128n128)` | `mode_2p_5f0p` | 0.2824 [0.2652, 0.2991] | +0.0000 [+0.0000, +0.0000] |
| `record` | `LOGLO-POD (P128n128)` | `h1f_high` | 0.1099 [0.0987, 0.1213] | +0.0000 [+0.0000, +0.0000] |
| `record` | `GSR-ResNO (IID-500m)` | `mode_0_f0` | 0.8217 [0.8130, 0.8299] | +0.2141 [+0.1978, +0.2312] |
| `record` | `GSR-ResNO (IID-500m)` | `mode_1_3f0` | 0.7514 [0.7395, 0.7628] | +0.2671 [+0.2512, +0.2831] |
| `record` | `GSR-ResNO (IID-500m)` | `mode_2p_5f0p` | 0.6111 [0.5982, 0.6234] | +0.3287 [+0.3153, +0.3422] |
| `record` | `GSR-ResNO (IID-500m)` | `h1f_high` | 0.4444 [0.4313, 0.4573] | +0.3345 [+0.3238, +0.3454] |
| `record` | `GSR-ResNO (IID-500+pads)` | `mode_0_f0` | 0.8503 [0.8427, 0.8574] | +0.2427 [+0.2267, +0.2596] |
| `record` | `GSR-ResNO (IID-500+pads)` | `mode_1_3f0` | 0.7614 [0.7497, 0.7732] | +0.2771 [+0.2608, +0.2935] |
| `record` | `GSR-ResNO (IID-500+pads)` | `mode_2p_5f0p` | 0.6092 [0.5966, 0.6220] | +0.3268 [+0.3131, +0.3402] |
| `record` | `GSR-ResNO (IID-500+pads)` | `h1f_high` | 0.4409 [0.4275, 0.4542] | +0.3310 [+0.3201, +0.3423] |
| `record` | `GSR-ResNO (IID-LocalScale)` | `mode_0_f0` | 0.8535 [0.8464, 0.8602] | +0.2459 [+0.2301, +0.2628] |
| `record` | `GSR-ResNO (IID-LocalScale)` | `mode_1_3f0` | 0.7646 [0.7532, 0.7760] | +0.2803 [+0.2639, +0.2967] |
| `record` | `GSR-ResNO (IID-LocalScale)` | `mode_2p_5f0p` | 0.6148 [0.6023, 0.6271] | +0.3323 [+0.3186, +0.3457] |
| `record` | `GSR-ResNO (IID-LocalScale)` | `h1f_high` | 0.4429 [0.4297, 0.4559] | +0.3330 [+0.3221, +0.3444] |
| `record` | `GSR-ResNO (S0+IID-500m)` | `mode_0_f0` | 0.8173 [0.8078, 0.8260] | +0.2097 [+0.1933, +0.2268] |
| `record` | `GSR-ResNO (S0+IID-500m)` | `mode_1_3f0` | 0.7402 [0.7284, 0.7520] | +0.2559 [+0.2401, +0.2728] |
| `record` | `GSR-ResNO (S0+IID-500m)` | `mode_2p_5f0p` | 0.5642 [0.5504, 0.5776] | +0.2818 [+0.2693, +0.2951] |
| `record` | `GSR-ResNO (S0+IID-500m)` | `h1f_high` | 0.4135 [0.3999, 0.4269] | +0.3036 [+0.2928, +0.3149] |
| `record` | `GSR-ResNO (S0+IID-500m lowLR)` | `mode_0_f0` | 0.8138 [0.8047, 0.8224] | +0.2062 [+0.1904, +0.2226] |
| `record` | `GSR-ResNO (S0+IID-500m lowLR)` | `mode_1_3f0` | 0.7161 [0.7030, 0.7289] | +0.2318 [+0.2166, +0.2477] |
| `record` | `GSR-ResNO (S0+IID-500m lowLR)` | `mode_2p_5f0p` | 0.4988 [0.4837, 0.5134] | +0.2164 [+0.2025, +0.2302] |
| `record` | `GSR-ResNO (S0+IID-500m lowLR)` | `h1f_high` | 0.3821 [0.3686, 0.3952] | +0.2722 [+0.2619, +0.2833] |
| `site_cluster` | `pretell_500m` | `mode_0_f0` | 0.2693 [0.1724, 0.3576] | -0.3383 [-0.4426, -0.2246] |
| `site_cluster` | `pretell_500m` | `mode_1_3f0` | 0.0821 [-0.0090, 0.1646] | -0.4022 [-0.4956, -0.2991] |
| `site_cluster` | `pretell_500m` | `mode_2p_5f0p` | -0.1589 [-0.2187, -0.1039] | -0.4414 [-0.5301, -0.3539] |
| `site_cluster` | `pretell_500m` | `h1f_high` | 0.0585 [0.0363, 0.0801] | -0.0514 [-0.0987, -0.0061] |
| `site_cluster` | `dmult_3x` | `mode_0_f0` | -1.1228 [-1.4300, -0.8625] | -1.7304 [-2.0482, -1.4742] |
| `site_cluster` | `dmult_3x` | `mode_1_3f0` | -0.6439 [-0.7946, -0.5096] | -1.1282 [-1.2963, -0.9856] |
| `site_cluster` | `dmult_3x` | `mode_2p_5f0p` | -1.4960 [-1.8221, -1.2130] | -1.7785 [-2.1430, -1.4496] |
| `site_cluster` | `dmult_3x` | `h1f_high` | -0.1037 [-0.1291, -0.0789] | -0.2136 [-0.2736, -0.1584] |
| `site_cluster` | `LOGLO-POD (P128n128)` | `mode_0_f0` | 0.6076 [0.5323, 0.6678] | +0.0000 [+0.0000, +0.0000] |
| `site_cluster` | `LOGLO-POD (P128n128)` | `mode_1_3f0` | 0.4843 [0.4312, 0.5330] | +0.0000 [+0.0000, +0.0000] |
| `site_cluster` | `LOGLO-POD (P128n128)` | `mode_2p_5f0p` | 0.2824 [0.2247, 0.3444] | +0.0000 [+0.0000, +0.0000] |
| `site_cluster` | `LOGLO-POD (P128n128)` | `h1f_high` | 0.1099 [0.0703, 0.1534] | +0.0000 [+0.0000, +0.0000] |
| `site_cluster` | `GSR-ResNO (IID-500m)` | `mode_0_f0` | 0.8217 [0.8035, 0.8377] | +0.2141 [+0.1620, +0.2765] |
| `site_cluster` | `GSR-ResNO (IID-500m)` | `mode_1_3f0` | 0.7514 [0.7239, 0.7783] | +0.2671 [+0.2200, +0.3223] |
| `site_cluster` | `GSR-ResNO (IID-500m)` | `mode_2p_5f0p` | 0.6111 [0.5688, 0.6544] | +0.3287 [+0.2905, +0.3705] |
| `site_cluster` | `GSR-ResNO (IID-500m)` | `h1f_high` | 0.4444 [0.3947, 0.4955] | +0.3345 [+0.3002, +0.3710] |
| `site_cluster` | `GSR-ResNO (IID-500+pads)` | `mode_0_f0` | 0.8503 [0.8351, 0.8641] | +0.2427 [+0.1906, +0.3044] |
| `site_cluster` | `GSR-ResNO (IID-500+pads)` | `mode_1_3f0` | 0.7614 [0.7318, 0.7906] | +0.2771 [+0.2285, +0.3342] |
| `site_cluster` | `GSR-ResNO (IID-500+pads)` | `mode_2p_5f0p` | 0.6092 [0.5655, 0.6536] | +0.3268 [+0.2877, +0.3697] |
| `site_cluster` | `GSR-ResNO (IID-500+pads)` | `h1f_high` | 0.4409 [0.3893, 0.4943] | +0.3310 [+0.2963, +0.3681] |
| `site_cluster` | `GSR-ResNO (IID-LocalScale)` | `mode_0_f0` | 0.8535 [0.8370, 0.8672] | +0.2459 [+0.1942, +0.3067] |
| `site_cluster` | `GSR-ResNO (IID-LocalScale)` | `mode_1_3f0` | 0.7646 [0.7356, 0.7930] | +0.2803 [+0.2323, +0.3369] |
| `site_cluster` | `GSR-ResNO (IID-LocalScale)` | `mode_2p_5f0p` | 0.6148 [0.5716, 0.6584] | +0.3323 [+0.2927, +0.3762] |
| `site_cluster` | `GSR-ResNO (IID-LocalScale)` | `h1f_high` | 0.4429 [0.3919, 0.4945] | +0.3330 [+0.2985, +0.3688] |
| `site_cluster` | `GSR-ResNO (S0+IID-500m)` | `mode_0_f0` | 0.8173 [0.7990, 0.8328] | +0.2097 [+0.1580, +0.2721] |
| `site_cluster` | `GSR-ResNO (S0+IID-500m)` | `mode_1_3f0` | 0.7402 [0.7134, 0.7674] | +0.2559 [+0.2096, +0.3100] |
| `site_cluster` | `GSR-ResNO (S0+IID-500m)` | `mode_2p_5f0p` | 0.5642 [0.5203, 0.6118] | +0.2818 [+0.2464, +0.3208] |
| `site_cluster` | `GSR-ResNO (S0+IID-500m)` | `h1f_high` | 0.4135 [0.3620, 0.4666] | +0.3036 [+0.2683, +0.3407] |
| `site_cluster` | `GSR-ResNO (S0+IID-500m lowLR)` | `mode_0_f0` | 0.8138 [0.7976, 0.8286] | +0.2062 [+0.1549, +0.2678] |
| `site_cluster` | `GSR-ResNO (S0+IID-500m lowLR)` | `mode_1_3f0` | 0.7161 [0.6854, 0.7474] | +0.2318 [+0.1889, +0.2854] |
| `site_cluster` | `GSR-ResNO (S0+IID-500m lowLR)` | `mode_2p_5f0p` | 0.4988 [0.4524, 0.5506] | +0.2164 [+0.1786, +0.2601] |
| `site_cluster` | `GSR-ResNO (S0+IID-500m lowLR)` | `h1f_high` | 0.3821 [0.3342, 0.4332] | +0.2722 [+0.2395, +0.3093] |

## 5. Width Generalization 95% Bootstrap CIs (`width_gen_p1`, `dt = 0.01 s`)

| Unit ($n_{\mathrm{units}}$) | Width | Band | Method | $S$ [95% CI] | $\Delta S$ (`LocalScale` $-$ Method) [95% CI] |
|---|---|---|---|---|---|
| `master_cluster` (6) | `50` | `mid` | `Pretell (active W)` | 0.3617 [0.2008, 0.5614] | +0.4470 [+0.2640, +0.5932] |
| `master_cluster` (6) | `50` | `high` | `Pretell (active W)` | 0.1779 [0.0113, 0.2750] | +0.1420 [+0.0135, +0.2095] |
| `master_cluster` (6) | `50` | `overall` | `Pretell (active W)` | 0.2536 [0.1090, 0.3409] | +0.2598 [+0.1450, +0.3328] |
| `master_cluster` (6) | `50` | `mid` | `GSR-ResNO (IID-500+pads)` | 0.8116 [0.6852, 0.8748] | -0.0029 [-0.0421, +0.0336] |
| `master_cluster` (6) | `50` | `high` | `GSR-ResNO (IID-500+pads)` | 0.2971 [0.0491, 0.4451] | +0.0228 [+0.0056, +0.0430] |
| `master_cluster` (6) | `50` | `overall` | `GSR-ResNO (IID-500+pads)` | 0.5011 [0.3198, 0.5962] | +0.0123 [-0.0009, +0.0246] |
| `master_cluster` (6) | `50` | `mid` | `GSR-ResNO (IID-LocalScale)` | 0.8087 [0.6726, 0.8698] | +0.0000 [+0.0000, +0.0000] |
| `master_cluster` (6) | `50` | `high` | `GSR-ResNO (IID-LocalScale)` | 0.3199 [0.0683, 0.4702] | +0.0000 [+0.0000, +0.0000] |
| `master_cluster` (6) | `50` | `overall` | `GSR-ResNO (IID-LocalScale)` | 0.5134 [0.3292, 0.6083] | +0.0000 [+0.0000, +0.0000] |
| `master_cluster` (6) | `50` | `mid` | `GSR-ResNO (S0+IID-500m)` | 0.6902 [0.5823, 0.7909] | +0.1186 [-0.0257, +0.2495] |
| `master_cluster` (6) | `50` | `high` | `GSR-ResNO (S0+IID-500m)` | 0.1405 [-0.0510, 0.2513] | +0.1794 [+0.0797, +0.2360] |
| `master_cluster` (6) | `50` | `overall` | `GSR-ResNO (S0+IID-500m)` | 0.3614 [0.2290, 0.4486] | +0.1520 [+0.0397, +0.2288] |
| `domain_record` (6) | `50` | `mid` | `Pretell (active W)` | 0.3617 [0.2008, 0.5614] | +0.4470 [+0.2640, +0.5932] |
| `domain_record` (6) | `50` | `high` | `Pretell (active W)` | 0.1779 [0.0113, 0.2750] | +0.1420 [+0.0135, +0.2095] |
| `domain_record` (6) | `50` | `overall` | `Pretell (active W)` | 0.2536 [0.1090, 0.3409] | +0.2598 [+0.1450, +0.3328] |
| `domain_record` (6) | `50` | `mid` | `GSR-ResNO (IID-500+pads)` | 0.8116 [0.6852, 0.8748] | -0.0029 [-0.0421, +0.0336] |
| `domain_record` (6) | `50` | `high` | `GSR-ResNO (IID-500+pads)` | 0.2971 [0.0491, 0.4451] | +0.0228 [+0.0056, +0.0430] |
| `domain_record` (6) | `50` | `overall` | `GSR-ResNO (IID-500+pads)` | 0.5011 [0.3198, 0.5962] | +0.0123 [-0.0009, +0.0246] |
| `domain_record` (6) | `50` | `mid` | `GSR-ResNO (IID-LocalScale)` | 0.8087 [0.6726, 0.8698] | +0.0000 [+0.0000, +0.0000] |
| `domain_record` (6) | `50` | `high` | `GSR-ResNO (IID-LocalScale)` | 0.3199 [0.0683, 0.4702] | +0.0000 [+0.0000, +0.0000] |
| `domain_record` (6) | `50` | `overall` | `GSR-ResNO (IID-LocalScale)` | 0.5134 [0.3292, 0.6083] | +0.0000 [+0.0000, +0.0000] |
| `domain_record` (6) | `50` | `mid` | `GSR-ResNO (S0+IID-500m)` | 0.6902 [0.5823, 0.7909] | +0.1186 [-0.0257, +0.2495] |
| `domain_record` (6) | `50` | `high` | `GSR-ResNO (S0+IID-500m)` | 0.1405 [-0.0510, 0.2513] | +0.1794 [+0.0797, +0.2360] |
| `domain_record` (6) | `50` | `overall` | `GSR-ResNO (S0+IID-500m)` | 0.3614 [0.2290, 0.4486] | +0.1520 [+0.0397, +0.2288] |
| `master_cluster` (6) | `100` | `mid` | `Pretell (active W)` | 0.3540 [0.2178, 0.4870] | +0.5225 [+0.4060, +0.6178] |
| `master_cluster` (6) | `100` | `high` | `Pretell (active W)` | 0.0635 [-0.0785, 0.1734] | +0.3367 [+0.1810, +0.4665] |
| `master_cluster` (6) | `100` | `overall` | `Pretell (active W)` | 0.1938 [0.0583, 0.3076] | +0.4130 [+0.3158, +0.5024] |
| `master_cluster` (6) | `100` | `mid` | `GSR-ResNO (IID-500+pads)` | 0.8803 [0.8312, 0.9098] | -0.0039 [-0.0182, +0.0087] |
| `master_cluster` (6) | `100` | `high` | `GSR-ResNO (IID-500+pads)` | 0.3828 [0.1942, 0.4907] | +0.0174 [+0.0040, +0.0345] |
| `master_cluster` (6) | `100` | `overall` | `GSR-ResNO (IID-500+pads)` | 0.5990 [0.4616, 0.6724] | +0.0079 [-0.0008, +0.0184] |
| `master_cluster` (6) | `100` | `mid` | `GSR-ResNO (IID-LocalScale)` | 0.8765 [0.8258, 0.9044] | +0.0000 [+0.0000, +0.0000] |
| `master_cluster` (6) | `100` | `high` | `GSR-ResNO (IID-LocalScale)` | 0.4002 [0.2307, 0.4998] | +0.0000 [+0.0000, +0.0000] |
| `master_cluster` (6) | `100` | `overall` | `GSR-ResNO (IID-LocalScale)` | 0.6069 [0.4746, 0.6800] | +0.0000 [+0.0000, +0.0000] |
| `master_cluster` (6) | `100` | `mid` | `GSR-ResNO (S0+IID-500m)` | 0.7884 [0.7226, 0.8532] | +0.0881 [+0.0069, +0.1621] |
| `master_cluster` (6) | `100` | `high` | `GSR-ResNO (S0+IID-500m)` | 0.2663 [0.1713, 0.3239] | +0.1338 [+0.0401, +0.2062] |
| `master_cluster` (6) | `100` | `overall` | `GSR-ResNO (S0+IID-500m)` | 0.4945 [0.4110, 0.5631] | +0.1124 [+0.0252, +0.1827] |
| `domain_record` (6) | `100` | `mid` | `Pretell (active W)` | 0.3540 [0.2178, 0.4870] | +0.5225 [+0.4060, +0.6178] |
| `domain_record` (6) | `100` | `high` | `Pretell (active W)` | 0.0635 [-0.0785, 0.1734] | +0.3367 [+0.1810, +0.4665] |
| `domain_record` (6) | `100` | `overall` | `Pretell (active W)` | 0.1938 [0.0583, 0.3076] | +0.4130 [+0.3158, +0.5024] |
| `domain_record` (6) | `100` | `mid` | `GSR-ResNO (IID-500+pads)` | 0.8803 [0.8312, 0.9098] | -0.0039 [-0.0182, +0.0087] |
| `domain_record` (6) | `100` | `high` | `GSR-ResNO (IID-500+pads)` | 0.3828 [0.1942, 0.4907] | +0.0174 [+0.0040, +0.0345] |
| `domain_record` (6) | `100` | `overall` | `GSR-ResNO (IID-500+pads)` | 0.5990 [0.4616, 0.6724] | +0.0079 [-0.0008, +0.0184] |
| `domain_record` (6) | `100` | `mid` | `GSR-ResNO (IID-LocalScale)` | 0.8765 [0.8258, 0.9044] | +0.0000 [+0.0000, +0.0000] |
| `domain_record` (6) | `100` | `high` | `GSR-ResNO (IID-LocalScale)` | 0.4002 [0.2307, 0.4998] | +0.0000 [+0.0000, +0.0000] |
| `domain_record` (6) | `100` | `overall` | `GSR-ResNO (IID-LocalScale)` | 0.6069 [0.4746, 0.6800] | +0.0000 [+0.0000, +0.0000] |
| `domain_record` (6) | `100` | `mid` | `GSR-ResNO (S0+IID-500m)` | 0.7884 [0.7226, 0.8532] | +0.0881 [+0.0069, +0.1621] |
| `domain_record` (6) | `100` | `high` | `GSR-ResNO (S0+IID-500m)` | 0.2663 [0.1713, 0.3239] | +0.1338 [+0.0401, +0.2062] |
| `domain_record` (6) | `100` | `overall` | `GSR-ResNO (S0+IID-500m)` | 0.4945 [0.4110, 0.5631] | +0.1124 [+0.0252, +0.1827] |
| `master_cluster` (6) | `250` | `mid` | `Pretell (active W)` | 0.2953 [0.0305, 0.5100] | +0.5609 [+0.3640, +0.7998] |
| `master_cluster` (6) | `250` | `high` | `Pretell (active W)` | -0.0578 [-0.1913, 0.0453] | +0.4800 [+0.3792, +0.5849] |
| `master_cluster` (6) | `250` | `overall` | `Pretell (active W)` | 0.0772 [-0.0946, 0.2118] | +0.5027 [+0.3897, +0.6401] |
| `master_cluster` (6) | `250` | `mid` | `GSR-ResNO (IID-500+pads)` | 0.8565 [0.8200, 0.8849] | -0.0004 [-0.0065, +0.0068] |
| `master_cluster` (6) | `250` | `high` | `GSR-ResNO (IID-500+pads)` | 0.4214 [0.3143, 0.4869] | +0.0008 [-0.0071, +0.0115] |
| `master_cluster` (6) | `250` | `overall` | `GSR-ResNO (IID-500+pads)` | 0.5800 [0.5131, 0.6214] | -0.0001 [-0.0059, +0.0066] |
| `master_cluster` (6) | `250` | `mid` | `GSR-ResNO (IID-LocalScale)` | 0.8562 [0.8243, 0.8816] | +0.0000 [+0.0000, +0.0000] |
| `master_cluster` (6) | `250` | `high` | `GSR-ResNO (IID-LocalScale)` | 0.4222 [0.3224, 0.4819] | +0.0000 [+0.0000, +0.0000] |
| `master_cluster` (6) | `250` | `overall` | `GSR-ResNO (IID-LocalScale)` | 0.5799 [0.5119, 0.6217] | +0.0000 [+0.0000, +0.0000] |
| `master_cluster` (6) | `250` | `mid` | `GSR-ResNO (S0+IID-500m)` | 0.5987 [0.3409, 0.8107] | +0.2575 [+0.0517, +0.4921] |
| `master_cluster` (6) | `250` | `high` | `GSR-ResNO (S0+IID-500m)` | 0.1772 [0.0577, 0.3245] | +0.2451 [+0.0456, +0.4084] |
| `master_cluster` (6) | `250` | `overall` | `GSR-ResNO (S0+IID-500m)` | 0.3308 [0.1611, 0.5050] | +0.2491 [+0.0459, +0.4413] |
| `domain_record` (6) | `250` | `mid` | `Pretell (active W)` | 0.2953 [0.0305, 0.5100] | +0.5609 [+0.3640, +0.7998] |
| `domain_record` (6) | `250` | `high` | `Pretell (active W)` | -0.0578 [-0.1913, 0.0453] | +0.4800 [+0.3792, +0.5849] |
| `domain_record` (6) | `250` | `overall` | `Pretell (active W)` | 0.0772 [-0.0946, 0.2118] | +0.5027 [+0.3897, +0.6401] |
| `domain_record` (6) | `250` | `mid` | `GSR-ResNO (IID-500+pads)` | 0.8565 [0.8200, 0.8849] | -0.0004 [-0.0065, +0.0068] |
| `domain_record` (6) | `250` | `high` | `GSR-ResNO (IID-500+pads)` | 0.4214 [0.3143, 0.4869] | +0.0008 [-0.0071, +0.0115] |
| `domain_record` (6) | `250` | `overall` | `GSR-ResNO (IID-500+pads)` | 0.5800 [0.5131, 0.6214] | -0.0001 [-0.0059, +0.0066] |
| `domain_record` (6) | `250` | `mid` | `GSR-ResNO (IID-LocalScale)` | 0.8562 [0.8243, 0.8816] | +0.0000 [+0.0000, +0.0000] |
| `domain_record` (6) | `250` | `high` | `GSR-ResNO (IID-LocalScale)` | 0.4222 [0.3224, 0.4819] | +0.0000 [+0.0000, +0.0000] |
| `domain_record` (6) | `250` | `overall` | `GSR-ResNO (IID-LocalScale)` | 0.5799 [0.5119, 0.6217] | +0.0000 [+0.0000, +0.0000] |
| `domain_record` (6) | `250` | `mid` | `GSR-ResNO (S0+IID-500m)` | 0.5987 [0.3409, 0.8107] | +0.2575 [+0.0517, +0.4921] |
| `domain_record` (6) | `250` | `high` | `GSR-ResNO (S0+IID-500m)` | 0.1772 [0.0577, 0.3245] | +0.2451 [+0.0456, +0.4084] |
| `domain_record` (6) | `250` | `overall` | `GSR-ResNO (S0+IID-500m)` | 0.3308 [0.1611, 0.5050] | +0.2491 [+0.0459, +0.4413] |
| `master_cluster` (6) | `1000` | `mid` | `Pretell (active W)` | 0.1276 [0.0559, 0.2171] | +0.6419 [+0.5577, +0.7139] |
| `master_cluster` (6) | `1000` | `high` | `Pretell (active W)` | -0.1259 [-0.2027, -0.0639] | +0.5176 [+0.4564, +0.5801] |
| `master_cluster` (6) | `1000` | `overall` | `Pretell (active W)` | -0.0270 [-0.0867, 0.0411] | +0.5599 [+0.4985, +0.6099] |
| `master_cluster` (6) | `1000` | `mid` | `GSR-ResNO (IID-500+pads)` | 0.7604 [0.7219, 0.8014] | +0.0092 [-0.0008, +0.0183] |
| `master_cluster` (6) | `1000` | `high` | `GSR-ResNO (IID-500+pads)` | 0.3816 [0.3051, 0.4222] | +0.0101 [+0.0038, +0.0172] |
| `master_cluster` (6) | `1000` | `overall` | `GSR-ResNO (IID-500+pads)` | 0.5240 [0.4715, 0.5532] | +0.0090 [+0.0051, +0.0141] |
| `master_cluster` (6) | `1000` | `mid` | `GSR-ResNO (IID-LocalScale)` | 0.7696 [0.7403, 0.8017] | +0.0000 [+0.0000, +0.0000] |
| `master_cluster` (6) | `1000` | `high` | `GSR-ResNO (IID-LocalScale)` | 0.3916 [0.3175, 0.4291] | +0.0000 [+0.0000, +0.0000] |
| `master_cluster` (6) | `1000` | `overall` | `GSR-ResNO (IID-LocalScale)` | 0.5330 [0.4845, 0.5590] | +0.0000 [+0.0000, +0.0000] |
| `master_cluster` (6) | `1000` | `mid` | `GSR-ResNO (S0+IID-500m)` | 0.4890 [0.2781, 0.7090] | +0.2806 [+0.0630, +0.4797] |
| `master_cluster` (6) | `1000` | `high` | `GSR-ResNO (S0+IID-500m)` | 0.1705 [0.0303, 0.3287] | +0.2211 [+0.0422, +0.3844] |
| `master_cluster` (6) | `1000` | `overall` | `GSR-ResNO (S0+IID-500m)` | 0.2895 [0.1279, 0.4696] | +0.2434 [+0.0499, +0.4179] |
| `domain_record` (6) | `1000` | `mid` | `Pretell (active W)` | 0.1276 [0.0559, 0.2171] | +0.6419 [+0.5577, +0.7139] |
| `domain_record` (6) | `1000` | `high` | `Pretell (active W)` | -0.1259 [-0.2027, -0.0639] | +0.5176 [+0.4564, +0.5801] |
| `domain_record` (6) | `1000` | `overall` | `Pretell (active W)` | -0.0270 [-0.0867, 0.0411] | +0.5599 [+0.4985, +0.6099] |
| `domain_record` (6) | `1000` | `mid` | `GSR-ResNO (IID-500+pads)` | 0.7604 [0.7219, 0.8014] | +0.0092 [-0.0008, +0.0183] |
| `domain_record` (6) | `1000` | `high` | `GSR-ResNO (IID-500+pads)` | 0.3816 [0.3051, 0.4222] | +0.0101 [+0.0038, +0.0172] |
| `domain_record` (6) | `1000` | `overall` | `GSR-ResNO (IID-500+pads)` | 0.5240 [0.4715, 0.5532] | +0.0090 [+0.0051, +0.0141] |
| `domain_record` (6) | `1000` | `mid` | `GSR-ResNO (IID-LocalScale)` | 0.7696 [0.7403, 0.8017] | +0.0000 [+0.0000, +0.0000] |
| `domain_record` (6) | `1000` | `high` | `GSR-ResNO (IID-LocalScale)` | 0.3916 [0.3175, 0.4291] | +0.0000 [+0.0000, +0.0000] |
| `domain_record` (6) | `1000` | `overall` | `GSR-ResNO (IID-LocalScale)` | 0.5330 [0.4845, 0.5590] | +0.0000 [+0.0000, +0.0000] |
| `domain_record` (6) | `1000` | `mid` | `GSR-ResNO (S0+IID-500m)` | 0.4890 [0.2781, 0.7090] | +0.2806 [+0.0630, +0.4797] |
| `domain_record` (6) | `1000` | `high` | `GSR-ResNO (S0+IID-500m)` | 0.1705 [0.0303, 0.3287] | +0.2211 [+0.0422, +0.3844] |
| `domain_record` (6) | `1000` | `overall` | `GSR-ResNO (S0+IID-500m)` | 0.2895 [0.1279, 0.4696] | +0.2434 [+0.0499, +0.4179] |
| `master_cluster` (6) | `1500` | `mid` | `Pretell (active W)` | 0.1344 [0.0640, 0.2132] | +0.6105 [+0.5397, +0.6730] |
| `master_cluster` (6) | `1500` | `high` | `Pretell (active W)` | -0.1044 [-0.1627, -0.0593] | +0.5097 [+0.4672, +0.5468] |
| `master_cluster` (6) | `1500` | `overall` | `Pretell (active W)` | -0.0134 [-0.0639, 0.0381] | +0.5424 [+0.4968, +0.5816] |
| `master_cluster` (6) | `1500` | `mid` | `GSR-ResNO (IID-500+pads)` | 0.7427 [0.7062, 0.7846] | +0.0021 [-0.0037, +0.0078] |
| `master_cluster` (6) | `1500` | `high` | `GSR-ResNO (IID-500+pads)` | 0.3954 [0.3196, 0.4372] | +0.0099 [+0.0042, +0.0168] |
| `master_cluster` (6) | `1500` | `overall` | `GSR-ResNO (IID-500+pads)` | 0.5225 [0.4649, 0.5558] | +0.0066 [+0.0043, +0.0098] |
| `master_cluster` (6) | `1500` | `mid` | `GSR-ResNO (IID-LocalScale)` | 0.7448 [0.7113, 0.7813] | +0.0000 [+0.0000, +0.0000] |
| `master_cluster` (6) | `1500` | `high` | `GSR-ResNO (IID-LocalScale)` | 0.4053 [0.3311, 0.4449] | +0.0000 [+0.0000, +0.0000] |
| `master_cluster` (6) | `1500` | `overall` | `GSR-ResNO (IID-LocalScale)` | 0.5290 [0.4729, 0.5613] | +0.0000 [+0.0000, +0.0000] |
| `master_cluster` (6) | `1500` | `mid` | `GSR-ResNO (S0+IID-500m)` | 0.4939 [0.3107, 0.6775] | +0.2509 [+0.0532, +0.4298] |
| `master_cluster` (6) | `1500` | `high` | `GSR-ResNO (S0+IID-500m)` | 0.1984 [0.0750, 0.3314] | +0.2069 [+0.0475, +0.3618] |
| `master_cluster` (6) | `1500` | `overall` | `GSR-ResNO (S0+IID-500m)` | 0.3059 [0.1662, 0.4557] | +0.2231 [+0.0503, +0.3820] |
| `domain_record` (6) | `1500` | `mid` | `Pretell (active W)` | 0.1344 [0.0640, 0.2132] | +0.6105 [+0.5397, +0.6730] |
| `domain_record` (6) | `1500` | `high` | `Pretell (active W)` | -0.1044 [-0.1627, -0.0593] | +0.5097 [+0.4672, +0.5468] |
| `domain_record` (6) | `1500` | `overall` | `Pretell (active W)` | -0.0134 [-0.0639, 0.0381] | +0.5424 [+0.4968, +0.5816] |
| `domain_record` (6) | `1500` | `mid` | `GSR-ResNO (IID-500+pads)` | 0.7427 [0.7062, 0.7846] | +0.0021 [-0.0037, +0.0078] |
| `domain_record` (6) | `1500` | `high` | `GSR-ResNO (IID-500+pads)` | 0.3954 [0.3196, 0.4372] | +0.0099 [+0.0042, +0.0168] |
| `domain_record` (6) | `1500` | `overall` | `GSR-ResNO (IID-500+pads)` | 0.5225 [0.4649, 0.5558] | +0.0066 [+0.0043, +0.0098] |
| `domain_record` (6) | `1500` | `mid` | `GSR-ResNO (IID-LocalScale)` | 0.7448 [0.7113, 0.7813] | +0.0000 [+0.0000, +0.0000] |
| `domain_record` (6) | `1500` | `high` | `GSR-ResNO (IID-LocalScale)` | 0.4053 [0.3311, 0.4449] | +0.0000 [+0.0000, +0.0000] |
| `domain_record` (6) | `1500` | `overall` | `GSR-ResNO (IID-LocalScale)` | 0.5290 [0.4729, 0.5613] | +0.0000 [+0.0000, +0.0000] |
| `domain_record` (6) | `1500` | `mid` | `GSR-ResNO (S0+IID-500m)` | 0.4939 [0.3107, 0.6775] | +0.2509 [+0.0532, +0.4298] |
| `domain_record` (6) | `1500` | `high` | `GSR-ResNO (S0+IID-500m)` | 0.1984 [0.0750, 0.3314] | +0.2069 [+0.0475, +0.3618] |
| `domain_record` (6) | `1500` | `overall` | `GSR-ResNO (S0+IID-500m)` | 0.3059 [0.1662, 0.4557] | +0.2231 [+0.0503, +0.3820] |
| `master_cluster` (6) | `W<500m` | `mid` | `Pretell (active W)` | 0.3177 [0.1020, 0.4914] | +0.5398 [+0.3916, +0.7206] |
| `master_cluster` (6) | `W<500m` | `high` | `Pretell (active W)` | -0.0097 [-0.1301, 0.0873] | +0.4180 [+0.3127, +0.5152] |
| `master_cluster` (6) | `W<500m` | `overall` | `Pretell (active W)` | 0.1218 [-0.0378, 0.2398] | +0.4589 [+0.3704, +0.5668] |
| `master_cluster` (6) | `W<500m` | `mid` | `GSR-ResNO (IID-500+pads)` | 0.8590 [0.8154, 0.8912] | -0.0016 [-0.0111, +0.0089] |
| `master_cluster` (6) | `W<500m` | `high` | `GSR-ResNO (IID-500+pads)` | 0.4018 [0.2723, 0.4799] | +0.0065 [-0.0029, +0.0189] |
| `master_cluster` (6) | `W<500m` | `overall` | `GSR-ResNO (IID-500+pads)` | 0.5777 [0.4877, 0.6324] | +0.0030 [-0.0038, +0.0100] |
| `master_cluster` (6) | `W<500m` | `mid` | `GSR-ResNO (IID-LocalScale)` | 0.8575 [0.8199, 0.8851] | +0.0000 [+0.0000, +0.0000] |
| `master_cluster` (6) | `W<500m` | `high` | `GSR-ResNO (IID-LocalScale)` | 0.4083 [0.2889, 0.4806] | +0.0000 [+0.0000, +0.0000] |
| `master_cluster` (6) | `W<500m` | `overall` | `GSR-ResNO (IID-LocalScale)` | 0.5807 [0.4909, 0.6349] | +0.0000 [+0.0000, +0.0000] |
| `master_cluster` (6) | `W<500m` | `mid` | `GSR-ResNO (S0+IID-500m)` | 0.6598 [0.4763, 0.8205] | +0.1977 [+0.0345, +0.3641] |
| `master_cluster` (6) | `W<500m` | `high` | `GSR-ResNO (S0+IID-500m)` | 0.1943 [0.1127, 0.2879] | +0.2140 [+0.0468, +0.3527] |
| `master_cluster` (6) | `W<500m` | `overall` | `GSR-ResNO (S0+IID-500m)` | 0.3741 [0.2596, 0.5042] | +0.2066 [+0.0404, +0.3511] |
| `domain_record` (18) | `W<500m` | `mid` | `Pretell (active W)` | 0.3177 [0.1540, 0.4661] | +0.5398 [+0.4067, +0.6834] |
| `domain_record` (18) | `W<500m` | `high` | `Pretell (active W)` | -0.0097 [-0.1105, 0.0871] | +0.4180 [+0.3119, +0.5032] |
| `domain_record` (18) | `W<500m` | `overall` | `Pretell (active W)` | 0.1218 [0.0050, 0.2361] | +0.4589 [+0.3664, +0.5492] |
| `domain_record` (18) | `W<500m` | `mid` | `GSR-ResNO (IID-500+pads)` | 0.8590 [0.8301, 0.8819] | -0.0016 [-0.0082, +0.0049] |
| `domain_record` (18) | `W<500m` | `high` | `GSR-ResNO (IID-500+pads)` | 0.4018 [0.3125, 0.4604] | +0.0065 [-0.0011, +0.0176] |
| `domain_record` (18) | `W<500m` | `overall` | `GSR-ResNO (IID-500+pads)` | 0.5777 [0.5164, 0.6181] | +0.0030 [-0.0021, +0.0094] |
| `domain_record` (18) | `W<500m` | `mid` | `GSR-ResNO (IID-LocalScale)` | 0.8575 [0.8299, 0.8778] | +0.0000 [+0.0000, +0.0000] |
| `domain_record` (18) | `W<500m` | `high` | `GSR-ResNO (IID-LocalScale)` | 0.4083 [0.3253, 0.4616] | +0.0000 [+0.0000, +0.0000] |
| `domain_record` (18) | `W<500m` | `overall` | `GSR-ResNO (IID-LocalScale)` | 0.5807 [0.5226, 0.6200] | +0.0000 [+0.0000, +0.0000] |
| `domain_record` (18) | `W<500m` | `mid` | `GSR-ResNO (S0+IID-500m)` | 0.6598 [0.4821, 0.7971] | +0.1977 [+0.0611, +0.3619] |
| `domain_record` (18) | `W<500m` | `high` | `GSR-ResNO (S0+IID-500m)` | 0.1943 [0.1055, 0.2881] | +0.2140 [+0.0789, +0.3317] |
| `domain_record` (18) | `W<500m` | `overall` | `GSR-ResNO (S0+IID-500m)` | 0.3741 [0.2531, 0.4892] | +0.2066 [+0.0727, +0.3404] |
| `master_cluster` (6) | `W>500m` | `mid` | `Pretell (active W)` | 0.1316 [0.0611, 0.2145] | +0.6231 [+0.5477, +0.6890] |
| `master_cluster` (6) | `W>500m` | `high` | `Pretell (active W)` | -0.1129 [-0.1776, -0.0616] | +0.5128 [+0.4636, +0.5598] |
| `master_cluster` (6) | `W>500m` | `overall` | `Pretell (active W)` | -0.0188 [-0.0711, 0.0386] | +0.5494 [+0.4991, +0.5929] |
| `master_cluster` (6) | `W>500m` | `mid` | `GSR-ResNO (IID-500+pads)` | 0.7498 [0.7135, 0.7916] | +0.0049 [-0.0022, +0.0112] |
| `master_cluster` (6) | `W>500m` | `high` | `GSR-ResNO (IID-500+pads)` | 0.3899 [0.3155, 0.4313] | +0.0100 [+0.0041, +0.0170] |
| `master_cluster` (6) | `W>500m` | `overall` | `GSR-ResNO (IID-500+pads)` | 0.5231 [0.4671, 0.5542] | +0.0075 [+0.0047, +0.0111] |
| `master_cluster` (6) | `W>500m` | `mid` | `GSR-ResNO (IID-LocalScale)` | 0.7548 [0.7231, 0.7893] | +0.0000 [+0.0000, +0.0000] |
| `master_cluster` (6) | `W>500m` | `high` | `GSR-ResNO (IID-LocalScale)` | 0.3999 [0.3285, 0.4383] | +0.0000 [+0.0000, +0.0000] |
| `master_cluster` (6) | `W>500m` | `overall` | `GSR-ResNO (IID-LocalScale)` | 0.5306 [0.4781, 0.5597] | +0.0000 [+0.0000, +0.0000] |
| `master_cluster` (6) | `W>500m` | `mid` | `GSR-ResNO (S0+IID-500m)` | 0.4919 [0.3002, 0.6888] | +0.2628 [+0.0587, +0.4506] |
| `master_cluster` (6) | `W>500m` | `high` | `GSR-ResNO (S0+IID-500m)` | 0.1874 [0.0562, 0.3303] | +0.2125 [+0.0451, +0.3706] |
| `master_cluster` (6) | `W>500m` | `overall` | `GSR-ResNO (S0+IID-500m)` | 0.2994 [0.1495, 0.4616] | +0.2312 [+0.0496, +0.3955] |
| `domain_record` (12) | `W>500m` | `mid` | `Pretell (active W)` | 0.1316 [0.0773, 0.1919] | +0.6231 [+0.5685, +0.6761] |
| `domain_record` (12) | `W>500m` | `high` | `Pretell (active W)` | -0.1129 [-0.1586, -0.0745] | +0.5128 [+0.4766, +0.5474] |
| `domain_record` (12) | `W>500m` | `overall` | `Pretell (active W)` | -0.0188 [-0.0592, 0.0224] | +0.5494 [+0.5121, +0.5834] |
| `domain_record` (12) | `W>500m` | `mid` | `GSR-ResNO (IID-500+pads)` | 0.7498 [0.7223, 0.7798] | +0.0049 [-0.0004, +0.0105] |
| `domain_record` (12) | `W>500m` | `high` | `GSR-ResNO (IID-500+pads)` | 0.3899 [0.3391, 0.4228] | +0.0100 [+0.0054, +0.0149] |
| `domain_record` (12) | `W>500m` | `overall` | `GSR-ResNO (IID-500+pads)` | 0.5231 [0.4867, 0.5467] | +0.0075 [+0.0054, +0.0104] |
| `domain_record` (12) | `W>500m` | `mid` | `GSR-ResNO (IID-LocalScale)` | 0.7548 [0.7309, 0.7801] | +0.0000 [+0.0000, +0.0000] |
| `domain_record` (12) | `W>500m` | `high` | `GSR-ResNO (IID-LocalScale)` | 0.3999 [0.3520, 0.4302] | +0.0000 [+0.0000, +0.0000] |
| `domain_record` (12) | `W>500m` | `overall` | `GSR-ResNO (IID-LocalScale)` | 0.5306 [0.4961, 0.5531] | +0.0000 [+0.0000, +0.0000] |
| `domain_record` (12) | `W>500m` | `mid` | `GSR-ResNO (S0+IID-500m)` | 0.4919 [0.3545, 0.6322] | +0.2628 [+0.1159, +0.3980] |
| `domain_record` (12) | `W>500m` | `high` | `GSR-ResNO (S0+IID-500m)` | 0.1874 [0.0913, 0.2881] | +0.2125 [+0.0953, +0.3220] |
| `domain_record` (12) | `W>500m` | `overall` | `GSR-ResNO (S0+IID-500m)` | 0.2994 [0.1916, 0.4106] | +0.2312 [+0.1031, +0.3501] |
