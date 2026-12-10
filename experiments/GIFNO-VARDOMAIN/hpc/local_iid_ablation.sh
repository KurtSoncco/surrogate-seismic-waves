#!/usr/bin/env bash
# Controlled Horizontal-IID Ablation (H1: 500 m, H2: 500/1000/1500 m) on local RTX 5080 (16 GB).
# Matches abl_a0_noray / abl_a0_s0pre hyperparameters with batch=4, grad-accum=2 and early stopping.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PY="${PY:-${REPO}/.venv/bin/python}"
if [ ! -x "$PY" ]; then
    PY="python3"
fi
CACHE="${CACHE:-$REPO/data/vardomain/cache_t2}"
CKPT_ROOT="$REPO/checkpoints/vardomain/v3_operator"
V3="$REPO/experiments/GIFNO-VARDOMAIN/v3"

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

run_iid_arm() {
    local name="$1"
    local widths="$2"
    local out_dir="$CKPT_ROOT/$name"

    if [ ! -f "$out_dir/best_model.pt" ]; then
        echo "=== [IID-Only Arm $name] widths=$widths: $(date -u) ==="
        "$PY" -u "$V3/train_v3.py" \
            --cache "$CACHE" \
            --out "$out_dir" \
            --arch-version v4 \
            --readout warped \
            --no-rayleigh-anchors \
            --band-split-mode none \
            --train-families iid \
            --iid-widths "$widths" \
            --select-families iid \
            --early-stop-patience 4 \
            --base-channels 32 \
            --head-hidden 96 \
            --xf-hidden 64 \
            --f-coarse 192 \
            --unroll-schedule 2,3,4 \
            --section-stride 5 \
            --max-train-stations 0 \
            --canon-share 0.0 \
            --near-1d-share 0.0 \
            --epochs 25 \
            --batches-per-epoch 240 \
            --batch 4 \
            --grad-accum 2 \
            --lr 2.5e-4 \
            --warmup-epochs 2.0 \
            --weight-decay 1e-3 \
            --band-weights 0.25,1.25,1.75 \
            --focal-beta 0.5 \
            --lambda-calib 0.05 \
            --lambda-spatial-std 0.30 \
            --lambda-h1 0.10 \
            --lambda-ms 0.15 \
            --lambda-ot 0.25 \
            --lambda-wot 0.35 \
            --lambda-warp 0.03 \
            --ema-decay 0.994 \
            --workers 4 \
            --seed 0
    fi

    if [ ! -f "$out_dir/eval_expanded.json" ]; then
        echo "=== [Eval $name] expanded suite: $(date -u) ==="
        "$PY" -u "$V3/eval_expanded_suite.py" \
            --ckpt "$out_dir/best_model.pt" \
            --cache "$CACHE" \
            --batch 8 \
            --out-json "$out_dir/eval_expanded.json"
    fi
}

run_iid_arm "h1_iid_500m" "500"
run_iid_arm "h2_iid_500_1000_1500m" "500,1000,1500"

echo "=== Horizontal-IID Ablation Complete: $(date -u) ==="
