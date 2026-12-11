# Complexity vs. Results & Information-Gain Analysis (`GSR-ResNO`)

## 1. Runtime & Parameter Complexity
- **Model Parameters (`GSR-ResNO`, `arch_version=v4`):** `5,985,313`
- **Inference Latency (500 m × 85 m section, 101 surface stations, 1000 freqs):** `1788.8 ms` (CPU) / `121.9 ms` (NVIDIA GeForce RTX 5080 Laptop GPU)
- **Information Metric:** $\Delta I_{\mathrm{bits}} = -\log_2(1 - S) = \log_2(\mathcal{E}_{L_1,1\mathrm{D}} / \mathcal{E}_{L_1,\mathrm{model}})$ measures bits of log-amplitude precision gained over the co-located 1D column ($S = 0 \implies 0$ bits; $S < 0 \implies$ negative bits / information loss).

## 2. Physical Channel Complexity vs. IID & OOD Generalization (6-Arm Ablation)

| Arm | Active Ch | IID Test Skill | IID Gain (bits) | OOD Dip All ($n=960$) Skill | OOD Dip All Gain (bits) | OOD Dip Test ($n=90$) Skill | $\Delta I_{\mathrm{dip,all}}$ (bits) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Minimal (4 ch: raw + z_norm) | 4 | 0.6864 | 1.673 | 0.2738 | 0.462 | 0.2682 | +0.000 |
| No col_stats (8 ch) | 8 | 0.6948 | 1.712 | 0.3239 | 0.565 | 0.3938 | +0.103 |
| No grad (8 ch) | 8 | 0.6920 | 1.699 | 0.3422 | 0.604 | 0.3671 | +0.143 |
| No tts (8 ch) | 8 | 0.6894 | 1.687 | 0.4148 | 0.773 | 0.4178 | +0.311 |
| No z_norm, tts_norm (8 ch) | 8 | 0.6911 | 1.695 | 0.3602 | 0.644 | 0.4367 | +0.183 |
| Full GSR-ResNO (10 ch) | 10 | 0.6937 | 1.707 | 0.4352 | 0.824 | 0.4361 | +0.363 |

## 3. Model Family Complexity vs. Information Gain (`iid:test`, $N = 720$)

| Method | Overall $\mathcal{E}_{L_1}$ | Skill $S$ | Error Ratio $\mathcal{E}_{1\mathrm{D}}/\mathcal{E}$ | Info Gain (bits) | $f_0$ Skill | $H^1_f$ High Skill |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1D SoP: Toro (2022) | 0.1671 | -0.4061 | 0.71× | -0.492 | — | — |
| 1D SoP: Passeri (2019) | 0.1729 | -0.4555 | 0.69× | -0.542 | — | — |
| 1D SoP: Pretell (2023) | 0.1191 | -0.0021 | 1.00× | -0.003 | 0.2693 | 0.0585 |
| 1D SoP: Dmult (3x) | 0.3062 | -1.5773 | 0.39× | -1.366 | -1.1228 | -0.1037 |
| GSR-ResNO (IID-500m) | 0.0378 | 0.6816 | 3.14× | +1.651 | 0.8217 | 0.4444 |
| GSR-ResNO (IID-LocalScale) | 0.0365 | 0.6931 | 3.26× | +1.704 | 0.8535 | 0.4429 |

## 4. Zero-Shot OOD Dipping (`cache_t2/ood_dipping`, $f_2 = 10.0\text{ Hz}$, 32 dip angles in $[-2.94^\circ, +2.85^\circ]$): `IID-500m` vs. `IID-LocalScale`

| Method | Dip All ($n=960$) Skill | Dip All Mid / High | Harm Rate | Error Ratio | Dip All Gain (bits) | Dip Test ($n=90$) Skill |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| GSR-ResNO (IID-500m) | 0.2632 | 0.4772 / 0.1193 | 12.81% | 1.36× | +0.441 | -0.0021 |
| GSR-ResNO (IID-LocalScale) | 0.4436 | 0.6022 / 0.3283 | 0.21% | 1.80× | +0.846 | 0.4356 |

## 5. Zero-Shot Real-Basin Outlook: Treasure Island (`f2 = 10.0 Hz`, `dt = 0.01 s`, $W = 2000\text{ m}$)

| Method | Mid $\mathcal{E}_{L_1}$ ($S_{\mathrm{mid}}$) | High $\mathcal{E}_{L_1}$ ($S_{\mathrm{high}}$) | Overall $\mathcal{E}_{L_1}$ | Overall Skill $S$ | Info Gain (bits) | Overall Pearson |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LOGLO-POD (P128n128) | 0.0939 (-0.0102) | 0.1655 (-0.0084) | 0.0880 | +0.0021 | +0.003 | 0.9592 |
| GSR-ResNO (IID-500m) | 0.0936 (-0.0067) | 0.1404 (+0.1444) | 0.0821 | +0.0690 | +0.103 | 0.9693 |
| GSR-ResNO (IID-LocalScale) | 0.0878 (+0.0554) | 0.1235 (+0.2475) | 0.0747 | +0.1527 | +0.239 | 0.9728 |
