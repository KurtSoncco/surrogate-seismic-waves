#!/usr/bin/env bash
# Stage S0 (arXiv:2611.02066 AREALS + GeoPT Geometry Pretraining) + A0-A4 Decoder Ablations
# Safe to run after lambda_full_pipeline.sh completes (writes to s0_* and abl_* directories).
set -euo pipefail

REPO="${REPO:-$HOME/surrogate-seismic-waves}"
PY="${PY:-python3}"
CACHE="$REPO/data/vardomain/cache_t2"
CKPT_ROOT="$REPO/checkpoints/vardomain/v3_operator"
V3="$REPO/experiments/GIFNO-VARDOMAIN/v3"

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MPLCONFIGDIR="/tmp/mpl_lambda_abl"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

cd "$REPO"
echo "=== Stage S0 + A0-A4 Ablation Pipeline Start: $(date -u) ==="

S0_DIR="$CKPT_ROOT/s0_geom_areals_geopt"
if [ ! -f "$S0_DIR/best_geom_core.pt" ]; then
    echo "=== [Stage S0] AREALS + GeoPT Geometry Pretraining (10k procedural basins, 30 ep): $(date -u) ==="
    "$PY" -u "$V3/pretrain_geom_v4.py" \
        --out "$S0_DIR" \
        --base-channels 32 \
        --n-scatter-steps 4 \
        --n-samples 10000 \
        --epochs 30 \
        --batch 8 \
        --lr 3e-4 \
        --workers 6 \
        --seed 0
fi

run_ablation() {
    local name="$1"
    local mode="$2"
    local use_pre="$3"
    local out_dir="$CKPT_ROOT/$name"
    local pre_args=()
    if [ "$use_pre" = "1" ]; then
        pre_args=(--pretrained-core "$S0_DIR/best_geom_core.pt" --core-lr-mult 0.5)
    fi

    if [ ! -f "$out_dir/best_model.pt" ]; then
        echo "=== [Ablation $name] mode=$mode pretrain=$use_pre: $(date -u) ==="
        "$PY" -u "$V3/train_v3.py" \
            --cache "$CACHE" \
            --out "$out_dir" \
            --arch-version v4 \
            --readout warped \
            --no-rayleigh-anchors \
            --band-split-mode "$mode" \
            "${pre_args[@]}" \
            --base-channels 32 \
            --head-hidden 96 \
            --xf-hidden 64 \
            --f-coarse 192 \
            --unroll-schedule 2,3,4 \
            --section-stride 5 \
            --max-train-stations 0 \
            --canon-share 0.25 \
            --near-1d-share 0.05 \
            --epochs 25 \
            --batches-per-epoch 240 \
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

run_ablation "abl_a0_noray"     "none"        "0"
run_ablation "abl_a0_s0pre"     "none"        "1"
run_ablation "abl_a1_hard2p5"   "hard_2p5"    "1"
run_ablation "abl_a2_smooth2p5" "smooth_2p5"  "1"
run_ablation "abl_a3_adapf0"    "adaptive_f0" "1"
run_ablation "abl_a4_threeband" "three_band"  "1"

echo "=== Stage S0 + A0-A4 Ablation Pipeline Complete: $(date -u) ==="
