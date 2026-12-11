"""Complexity vs. Accuracy and Information-Gain analysis for GSR-ResNO.

Reads:
1. 6-arm physical channel ablation results under
   ``checkpoints/vardomain/v3_operator/channel_ablation/*/eval_v3.json``
2. Part 1 center-station metrics under
   ``experiments/GIFNO-VARDOMAIN/analysis/part1_staging/tables/``
3. Live ``SeisOperatorV3`` (``v4``) parameter count and inference timing benchmark.

Quantifies:
- Error-reduction ratio ``R_E = E_L1_1D / E_L1_model = 1 / (1 - S)``
- Log-precision information gain in bits ``Delta_I_bits = -log2(1 - S)``
  (differential Laplace/L1 precision gain relative to the co-located 1D column)
- Marginal OOD dipping skill & bit gain per physical channel group
  (``tts``, ``grad``, ``col_stats``, ``z_tts_norm``) over the 4-channel ``minimal`` stem.
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v3.eval_v3 import load_v3_checkpoint  # noqa: E402
from v3.physics_invariants import PHYS_CHANNELS, resolve_ablation_channels  # noqa: E402

ABLATION_ROOT = REPO / "checkpoints" / "vardomain" / "v3_operator" / "channel_ablation"
STAGING_DIR = ROOT / "analysis" / "part1_staging"
TABLES_DIR = STAGING_DIR / "tables"

ARM_ORDER = [
    ("minimal", "Minimal (4 ch: raw + z_norm)"),
    ("col_stats", "No col_stats (8 ch)"),
    ("grad", "No grad (8 ch)"),
    ("tau", "No tts (8 ch)"),
    ("z_tau_norm", "No z_norm, tts_norm (8 ch)"),
    ("baseline", "Full GSR-ResNO (10 ch)"),
]


def _info_bits(skill: float) -> float:
    """Differential L1 log-precision gain in bits relative to 1D prior: -log2(1 - S)."""
    if skill >= 1.0:
        return float("inf")
    ratio = 1.0 - skill
    if ratio <= 0.0:
        return float("inf")
    return -math.log2(ratio)


def _err_ratio(skill: float) -> float:
    denom = 1.0 - skill
    return float("inf") if denom <= 0.0 else 1.0 / denom


def benchmark_gsr_resno_inference(ckpt_path: Path) -> dict[str, float | int | str]:
    """Measure exact parameter count and forward-pass wall-clock latency."""
    model, _ = load_v3_checkpoint(ckpt_path, torch.device("cpu"))
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    # Representative 500 m x 85 m section (85 m depth = 75 m soil + 10 m bedrock)
    H, W, F, K = 85, 500, 1000, 101
    log_vs = torch.full((1, H, W), math.log(250.0))
    log_vs[:, 75:, :] = math.log(1000.0)
    log_zeta = torch.full((1, H, W), math.log(0.02))
    row_mask = torch.ones((1, H, W))
    log_f1 = torch.full((1,), math.log(1.0))
    log_f2 = torch.full((1,), math.log(10.0))
    freq = torch.logspace(-1, 1, F)
    query_x = torch.linspace(0, W - 1, K).unsqueeze(0)
    prior_log_tf = torch.zeros((1, K, F))

    def _run(device: str, n_warmup: int = 2, n_iters: int = 5) -> float:
        m = model.to(device)
        lv, lz, rm, lf1, lf2, qx, p1d, fr = (
            log_vs.to(device),
            log_zeta.to(device),
            row_mask.to(device),
            log_f1.to(device),
            log_f2.to(device),
            query_x.to(device),
            prior_log_tf.to(device),
            freq.to(device),
        )
        with torch.no_grad():
            for _ in range(n_warmup):
                _ = m.forward_fields(lv, lz, rm, lf1, lf2, qx, p1d, fr)
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_iters):
                _ = m.forward_fields(lv, lz, rm, lf1, lf2, qx, p1d, fr)
            if device == "cuda":
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / n_iters
        return dt

    cpu_s = _run("cpu", n_warmup=1, n_iters=3)
    gpu_s = _run("cuda", n_warmup=3, n_iters=10) if torch.cuda.is_available() else None
    return {
        "n_params": n_params,
        "cpu_ms_per_section": cpu_s * 1e3,
        "gpu_ms_per_section": gpu_s * 1e3 if gpu_s is not None else -1.0,
        "device_gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    }


def collect_channel_ablation() -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    minimal_dip_test = None
    minimal_bits_dip_test = None

    ood_all_path = STAGING_DIR / "ood_dipping_all_eval.json"
    ood_all = json.loads(ood_all_path.read_text(encoding="utf-8")) if ood_all_path.exists() else {}

    for arm, label in ARM_ORDER:
        ev_path = ABLATION_ROOT / arm / "eval_v3.json"
        cfg_path = ABLATION_ROOT / arm / "config.json"
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        ablated = resolve_ablation_channels(cfg.get("ablate_groups", ""))
        # 2 Rayleigh channels are always zeroed under --no-rayleigh-anchors
        n_active = (PHYS_CHANNELS - 2) - len(ablated)

        sm = ev["splits_masked_fres"]
        iid_s = float(sm["iid:test"]["bands"]["overall"]["skill"])
        dip_val_s = float(sm["ood_dipping:val"]["bands"]["overall"]["skill"])
        dip_test_s = float(sm["ood_dipping:test"]["bands"]["overall"]["skill"])
        dip_test_hi = float(sm["ood_dipping:test"]["bands"]["high"]["skill"])
        dip_test_mid = float(sm["ood_dipping:test"]["bands"]["mid"]["skill"])

        dip_all_entry = ood_all.get(arm, {})
        dip_all_bands = dip_all_entry.get("bands", {})
        dip_all_s = float(dip_all_bands.get("overall", {}).get("skill", float("nan")))
        dip_all_harm = float(dip_all_entry.get("harm_rate_overall", float("nan")))

        iid_bits = _info_bits(iid_s)
        dip_test_bits = _info_bits(dip_test_s)
        dip_all_bits = _info_bits(dip_all_s) if not math.isnan(dip_all_s) else float("nan")
        if arm == "minimal":
            minimal_dip_test = dip_test_s
            minimal_bits_dip_test = dip_test_bits
            minimal_dip_all = dip_all_s
            minimal_bits_dip_all = dip_all_bits

        rows.append(
            {
                "arm": arm,
                "label": label,
                "n_active_channels": n_active,
                "iid_test_skill": iid_s,
                "iid_test_err_ratio": _err_ratio(iid_s),
                "iid_test_info_bits": iid_bits,
                "ood_dip_val_skill": dip_val_s,
                "ood_dip_test_skill": dip_test_s,
                "ood_dip_test_mid_skill": dip_test_mid,
                "ood_dip_test_high_skill": dip_test_hi,
                "ood_dip_test_err_ratio": _err_ratio(dip_test_s),
                "ood_dip_test_info_bits": dip_test_bits,
                "ood_dip_all_skill": dip_all_s,
                "ood_dip_all_harm": dip_all_harm,
                "ood_dip_all_info_bits": dip_all_bits,
            }
        )

    for r in rows:
        r["delta_dip_test_skill_vs_min"] = float(r["ood_dip_test_skill"]) - float(minimal_dip_test)
        r["delta_dip_test_bits_vs_min"] = float(r["ood_dip_test_info_bits"]) - float(minimal_bits_dip_test)
        r["delta_dip_all_skill_vs_min"] = float(r["ood_dip_all_skill"]) - float(minimal_dip_all)
        r["delta_dip_all_bits_vs_min"] = float(r["ood_dip_all_info_bits"]) - float(minimal_bits_dip_all)
    return rows


def collect_model_family_comparison() -> list[dict[str, float | str]]:
    sop_csv = TABLES_DIR / "track1_center_sop_metrics.csv"
    hm_csv = TABLES_DIR / "higher_modes_metrics.csv"

    overall_map: dict[str, tuple[float, float, float]] = {}
    with sop_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "iid" and r["band"] == "overall":
                overall_map[r["method"]] = (
                    float(r["e_l1"]),
                    float(r["skill"]),
                    float(r["ko20_skill"]),
                )

    hm_map: dict[str, tuple[float, float]] = {}
    with hm_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            hm_map[r["method"]] = (float(r["mode_0_skill"]), float(r["h1f_high_skill"]))

    order = [
        ("toro", "1D SoP: Toro (2022)"),
        ("passeri", "1D SoP: Passeri (2019)"),
        ("pretell_500m", "1D SoP: Pretell (2023)"),
        ("dmult_3x", "1D SoP: Dmult (3x)"),
        ("GSR-ResNO (IID-500m)", "GSR-ResNO (IID-500m)"),
        ("GSR-ResNO (IID-LocalScale)", "GSR-ResNO (IID-LocalScale)"),
    ]
    out: list[dict[str, float | str]] = []
    for key, display in order:
        e_l1, skill, ko20 = overall_map[key]
        m0, h1f = hm_map.get(key, (float("nan"), float("nan")))
        out.append(
            {
                "method": display,
                "e_l1_overall": e_l1,
                "skill_overall": skill,
                "ko20_skill_overall": ko20,
                "err_reduction_ratio": _err_ratio(skill),
                "info_gain_bits": _info_bits(skill),
                "mode_0_skill": m0,
                "h1f_high_skill": h1f,
            }
        )
    return out


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    ablation_rows = collect_channel_ablation()
    model_rows = collect_model_family_comparison()
    bench = benchmark_gsr_resno_inference(ABLATION_ROOT / "baseline" / "best_model.pt")

    csv_path = TABLES_DIR / "complexity_info_gain.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ablation_rows)

    tex_path = TABLES_DIR / "complexity_info_gain.tex"
    tex_lines = [
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Ablation Arm & Active Ch & IID Skill & OOD Dip Skill & $\\Delta S_{\\mathrm{dip}}$ & $\\Delta I_{\\mathrm{dip}}$ (bits) \\\\",
        "\\midrule",
    ]
    for r in ablation_rows:
        tex_lines.append(
            f"{r['label']} & {r['n_active_channels']} & {r['iid_test_skill']:.4f} & "
            f"{r['ood_dip_test_skill']:.4f} & {r['delta_dip_test_skill_vs_min']:+.4f} & "
            f"{r['delta_dip_test_bits_vs_min']:+.3f} \\\\"
        )
    tex_lines.extend(["\\bottomrule", "\\end{tabular}"])
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    md_lines = [
        "# Complexity vs. Results & Information-Gain Analysis (`GSR-ResNO`)",
        "",
        "## 1. Runtime & Parameter Complexity",
        f"- **Model Parameters (`GSR-ResNO`, `arch_version=v4`):** `{bench['n_params']:,}`",
        f"- **Inference Latency (500 m × 85 m section, 101 surface stations, 1000 freqs):** "
        f"`{bench['cpu_ms_per_section']:.1f} ms` (CPU)"
        + (
            f" / `{bench['gpu_ms_per_section']:.1f} ms` ({bench['device_gpu']})"
            if float(bench["gpu_ms_per_section"]) > 0
            else ""
        ),
        "- **Information Metric:** $\\Delta I_{\\mathrm{bits}} = -\\log_2(1 - S) = \\log_2(\\mathcal{E}_{L_1,1\\mathrm{D}} / \\mathcal{E}_{L_1,\\mathrm{model}})$ "
        "measures bits of log-amplitude precision gained over the co-located 1D column ($S = 0 \\implies 0$ bits; $S < 0 \\implies$ negative bits / information loss).",
        "",
        "## 2. Physical Channel Complexity vs. IID & OOD Generalization (6-Arm Ablation)",
        "",
        "| Arm | Active Ch | IID Test Skill | IID Gain (bits) | OOD Dip All ($n=960$) Skill | OOD Dip All Gain (bits) | OOD Dip Test ($n=90$) Skill | $\\Delta I_{\\mathrm{dip,all}}$ (bits) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ablation_rows:
        md_lines.append(
            f"| {r['label']} | {r['n_active_channels']} | {r['iid_test_skill']:.4f} | "
            f"{r['iid_test_info_bits']:.3f} | {r['ood_dip_all_skill']:.4f} | "
            f"{r['ood_dip_all_info_bits']:.3f} | {r['ood_dip_test_skill']:.4f} | "
            f"{r['delta_dip_all_bits_vs_min']:+.3f} |"
        )

    md_lines.extend(
        [
            "",
            "## 3. Model Family Complexity vs. Information Gain (`iid:test`, $N = 720$)",
            "",
            "| Method | Overall $\\mathcal{E}_{L_1}$ | Skill $S$ | Error Ratio $\\mathcal{E}_{1\\mathrm{D}}/\\mathcal{E}$ | Info Gain (bits) | $f_0$ Skill | $H^1_f$ High Skill |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in model_rows:
        m0 = f"{r['mode_0_skill']:.4f}" if not math.isnan(float(r["mode_0_skill"])) else "—"
        h1 = f"{r['h1f_high_skill']:.4f}" if not math.isnan(float(r["h1f_high_skill"])) else "—"
        md_lines.append(
            f"| {r['method']} | {r['e_l1_overall']:.4f} | {r['skill_overall']:.4f} | "
            f"{r['err_reduction_ratio']:.2f}× | {r['info_gain_bits']:+.3f} | {m0} | {h1} |"
        )

    ood_all_path = STAGING_DIR / "ood_dipping_all_eval.json"
    ood_all = json.loads(ood_all_path.read_text(encoding="utf-8")) if ood_all_path.exists() else {}
    ood_rows = []
    for label, key_all, ckpt_dir in [
        ("GSR-ResNO (IID-500m)", "h3_s0_iid_500m", REPO / "checkpoints" / "vardomain" / "v3_operator" / "h3_s0_iid_500m"),
        ("GSR-ResNO (IID-LocalScale)", "h4_iid_local_scale", REPO / "checkpoints" / "vardomain" / "v3_operator" / "h4_iid_local_scale"),
    ]:
        ev_p = ckpt_dir / "eval_v3.json"
        if ev_p.exists():
            ev = json.loads(ev_p.read_text(encoding="utf-8"))
            sm = ev["splits_masked_fres"]
            s_tst = float(sm["ood_dipping:test"]["bands"]["overall"]["skill"])
            all_entry = ood_all.get(key_all, {})
            all_bands = all_entry.get("bands", {})
            s_all = float(all_bands.get("overall", {}).get("skill", float("nan")))
            s_all_mid = float(all_bands.get("mid", {}).get("skill", float("nan")))
            s_all_hi = float(all_bands.get("high", {}).get("skill", float("nan")))
            harm_all = float(all_entry.get("harm_rate_overall", float("nan")))
            ood_rows.append(
                {
                    "method": label,
                    "ood_dip_all_skill": s_all,
                    "ood_dip_all_mid_skill": s_all_mid,
                    "ood_dip_all_high_skill": s_all_hi,
                    "ood_dip_all_harm": harm_all,
                    "ood_dip_all_err_ratio": _err_ratio(s_all),
                    "ood_dip_all_bits": _info_bits(s_all),
                    "ood_dip_test_skill": s_tst,
                    "ood_dip_test_bits": _info_bits(s_tst),
                }
            )

    md_lines.extend(
        [
            "",
            "## 4. Zero-Shot OOD Dipping (`cache_t2/ood_dipping`, $f_2 = 10.0\\text{ Hz}$, 32 dip angles in $[-2.94^\\circ, +2.85^\\circ]$): `IID-500m` vs. `IID-LocalScale`",
            "",
            "| Method | Dip All ($n=960$) Skill | Dip All Mid / High | Harm Rate | Error Ratio | Dip All Gain (bits) | Dip Test ($n=90$) Skill |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in ood_rows:
        md_lines.append(
            f"| {r['method']} | {r['ood_dip_all_skill']:.4f} | {r['ood_dip_all_mid_skill']:.4f} / {r['ood_dip_all_high_skill']:.4f} | "
            f"{100.0 * r['ood_dip_all_harm']:.2f}% | {r['ood_dip_all_err_ratio']:.2f}× | "
            f"{r['ood_dip_all_bits']:+.3f} | {r['ood_dip_test_skill']:.4f} |"
        )

    ti_path = STAGING_DIR / "ti_f2_10hz_eval.json"
    if ti_path.exists():
        ti_data = json.loads(ti_path.read_text(encoding="utf-8"))
        # Extract col and p128 from the first entry
        first = next(iter(ti_data.values()))["bands"]
        ti_rows = [
            (
                "LOGLO-POD (P128n128)",
                first["mid"]["p128_log_l1"],
                1.0 - first["mid"]["p128_log_l1"] / first["mid"]["col_log_l1"],
                first["high"]["p128_log_l1"],
                1.0 - first["high"]["p128_log_l1"] / first["high"]["col_log_l1"],
                first["overall"]["p128_log_l1"],
                1.0 - first["overall"]["p128_log_l1"] / first["overall"]["col_log_l1"],
                first["overall"]["p128_pearson"],
            )
        ]
        for label in ("GSR-ResNO (IID-500m)", "GSR-ResNO (IID-LocalScale)"):
            if label in ti_data:
                b = ti_data[label]["bands"]
                ti_rows.append(
                    (
                        label,
                        b["mid"]["v3_log_l1"],
                        1.0 - b["mid"]["v3_log_l1"] / b["mid"]["col_log_l1"],
                        b["high"]["v3_log_l1"],
                        1.0 - b["high"]["v3_log_l1"] / b["high"]["col_log_l1"],
                        b["overall"]["v3_log_l1"],
                        1.0 - b["overall"]["v3_log_l1"] / b["overall"]["col_log_l1"],
                        b["overall"]["v3_pearson"],
                    )
                )

        md_lines.extend(
            [
                "",
                "## 5. Zero-Shot Real-Basin Outlook: Treasure Island (`f2 = 10.0 Hz`, `dt = 0.01 s`, $W = 2000\\text{ m}$)",
                "",
                "| Method | Mid $\\mathcal{E}_{L_1}$ ($S_{\\mathrm{mid}}$) | High $\\mathcal{E}_{L_1}$ ($S_{\\mathrm{high}}$) | Overall $\\mathcal{E}_{L_1}$ | Overall Skill $S$ | Info Gain (bits) | Overall Pearson |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        ti_tex = [
            "\\begin{tabular}{lccccc}",
            "\\toprule",
            "Method & $S_{\\mathrm{mid}}$ & $S_{\\mathrm{high}}$ & Overall $\\mathcal{E}_{L_1}$ & Overall Skill $S$ & $\\Delta I$ (bits) \\\\",
            "\\midrule",
        ]
        for name, e_m, s_m, e_h, s_h, e_o, s_o, r_o in ti_rows:
            bits_o = _info_bits(s_o)
            md_lines.append(
                f"| {name} | {e_m:.4f} ({s_m:+.4f}) | {e_h:.4f} ({s_h:+.4f}) | "
                f"{e_o:.4f} | {s_o:+.4f} | {bits_o:+.3f} | {r_o:.4f} |"
            )
            ti_tex.append(
                f"{name} & {s_m:+.4f} & {s_h:+.4f} & {e_o:.4f} & {s_o:+.4f} & {bits_o:+.3f} \\\\"
            )
        ti_tex.extend(["\\bottomrule", "\\end{tabular}"])
        (TABLES_DIR / "ti_f2_10hz_outlook.tex").write_text("\n".join(ti_tex) + "\n", encoding="utf-8")

    report_path = STAGING_DIR / "complexity_info_gain_report.md"
    report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote {csv_path}, {tex_path}, and {report_path}")
    print(f"Params={bench['n_params']:,}, CPU={bench['cpu_ms_per_section']:.1f} ms, GPU={bench['gpu_ms_per_section']:.1f} ms")


if __name__ == "__main__":
    main()
