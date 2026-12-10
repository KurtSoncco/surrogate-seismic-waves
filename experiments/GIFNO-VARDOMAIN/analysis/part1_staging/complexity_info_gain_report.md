# Complexity vs. Results & Information-Gain Analysis (`GSR-ResNO`)

## 1. Runtime & Parameter Complexity
- **Model Parameters (`GSR-ResNO`, `arch_version=v4`):** `5,985,313`
- **Inference Latency (500 m × 85 m section, 101 surface stations, 1000 freqs):** `1777.6 ms` (CPU) / `149.9 ms` (NVIDIA GeForce RTX 5080 Laptop GPU)
- **Information Metric:** $\Delta I_{\mathrm{bits}} = -\log_2(1 - S) = \log_2(\mathcal{E}_{L_1,1\mathrm{D}} / \mathcal{E}_{L_1,\mathrm{model}})$ measures bits of log-amplitude precision gained over the co-located 1D column ($S = 0 \implies 0$ bits; $S < 0 \implies$ negative bits / information loss).

## 2. Physical Channel Complexity vs. IID & OOD Generalization (6-Arm Ablation)

| Arm | Active Ch | IID Test Skill | IID Gain (bits) | OOD Dip Test Skill | OOD Dip Gain (bits) | $\Delta S_{\mathrm{dip}}$ vs Minimal | $\Delta I_{\mathrm{dip}}$ (bits) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Minimal (4 ch: raw + z_norm) | 4 | 0.6864 | 1.673 | 0.2682 | 0.450 | +0.0000 | +0.000 |
| No col_stats (8 ch) | 8 | 0.6948 | 1.712 | 0.3938 | 0.722 | +0.1256 | +0.272 |
| No grad (8 ch) | 8 | 0.6920 | 1.699 | 0.3671 | 0.660 | +0.0989 | +0.209 |
| No tts (8 ch) | 8 | 0.6894 | 1.687 | 0.4178 | 0.780 | +0.1496 | +0.330 |
| No z_norm, tts_norm (8 ch) | 8 | 0.6911 | 1.695 | 0.4367 | 0.828 | +0.1685 | +0.378 |
| Full GSR-ResNO (10 ch) | 10 | 0.6937 | 1.707 | 0.4361 | 0.826 | +0.1679 | +0.376 |

## 3. Model Family Complexity vs. Information Gain (`iid:test`, $N = 720$)

| Method | Overall $\mathcal{E}_{L_1}$ | Skill $S$ | Error Ratio $\mathcal{E}_{1\mathrm{D}}/\mathcal{E}$ | Info Gain (bits) | $f_0$ Skill | $H^1_f$ High Skill |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1D SoP: Toro (2022) | 0.1671 | -0.4061 | 0.71× | -0.492 | — | — |
| 1D SoP: Passeri (2019) | 0.1729 | -0.4555 | 0.69× | -0.542 | — | — |
| 1D SoP: Pretell (2023) | 0.1191 | -0.0021 | 1.00× | -0.003 | 0.2693 | 0.0585 |
| 1D SoP: Dmult (3x) | 0.3062 | -1.5773 | 0.39× | -1.366 | -1.1228 | -0.1037 |
| GSR-ResNO (IID-500m) | 0.0378 | 0.6816 | 3.14× | +1.651 | 0.8217 | 0.4444 |
| GSR-ResNO (IID-LocalScale) | 0.0365 | 0.6931 | 3.26× | +1.704 | 0.8535 | 0.4429 |
