#!/usr/bin/env bash
# Wait for s2_v4_final_a0s0_s0 on Lambda A100, evaluate it, then run controlled
# Horizontal-IID arms (H1: 500 m, H2: 500/1000/1500 m) with early stopping + SoP (Dmult).
set -euo pipefail

REPO="${REPO:-$HOME/surrogate-seismic-waves}"
PY="${PY:-python3}"
CACHE="$REPO/data/vardomain/cache_t2"
CKPT_ROOT="$REPO/checkpoints/vardomain/v3_operator"
V3="$REPO/experiments/GIFNO-VARDOMAIN/v3"

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MPLCONFIGDIR="/tmp/mpl_lambda_iid"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export SEISKIT_ROOT="${SEISKIT_ROOT:-$HOME/seiskit}"

cd "$REPO"
echo "=== Lambda IID + Final Eval Pipeline Start: $(date -u) ==="

# 1. Wait for active s2_v4_final_a0s0_s0 training to finish
while pgrep -f "s2_v4_final_a0s0_s0" >/dev/null 2>&1; do
    echo "Waiting for s2_v4_final_a0s0_s0 to finish ($(date -u))..."
    sleep 120
done

FINAL_DIR="$CKPT_ROOT/s2_v4_final_a0s0_s0"
if [ -f "$FINAL_DIR/best_model.pt" ] && [ ! -f "$FINAL_DIR/eval_expanded.json" ]; then
    echo "=== [Eval s2_v4_final_a0s0_s0] expanded suite: $(date -u) ==="
    "$PY" -u "$V3/eval_expanded_suite.py" \
        --ckpt "$FINAL_DIR/best_model.pt" \
        --cache "$CACHE" \
        --batch 16 \
        --out-json "$FINAL_DIR/eval_expanded.json"
fi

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
            --epochs 20 \
            --batches-per-epoch 180 \
            --batch 8 \
            --grad-accum 1 \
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
            --workers 6 \
            --seed 0
    fi

    if [ ! -f "$out_dir/eval_expanded.json" ]; then
        echo "=== [Eval $name] expanded suite: $(date -u) ==="
        "$PY" -u "$V3/eval_expanded_suite.py" \
            --ckpt "$out_dir/best_model.pt" \
            --cache "$CACHE" \
            --batch 16 \
            --out-json "$out_dir/eval_expanded.json"
    fi
}

run_iid_arm "h1_iid_500m" "500"
run_iid_arm "h2_iid_500_1000_1500m" "500,1000,1500"

# 3. Re-run SoP baselines (including fair Dmult on outcrop_tf_rayleigh physics)
SOP_DIR="$CKPT_ROOT/sop_sdee_n100_dmult"
if [ ! -f "$SOP_DIR/sop_sdee_summary.json" ]; then
    echo "=== [SoP Baselines + Dmult]: $(date -u) ==="
    "$PY" -u "$V3/sop_baselines.py" \
        --cache "$CACHE" \
        --out-dir "$SOP_DIR" \
        --n-seeds 100 \
        --workers 16
fi

echo "=== Lambda IID + Final Eval Pipeline Complete: $(date -u) ==="
