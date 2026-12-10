#!/usr/bin/env bash
# Full 4-stage Lambda A100-40GB pipeline for SeisOperator V4 + Stage S3 (v4-FM)
#   Step 1: Stage S3 (v4-FM) on existing s2_v4_t2_s0 (+ empirical sigma_0 check)
#   Step 2: Scaled Stage S2 (v4, batch=8, all 5m stations, 60 ep + spatial-std loss)
#   Step 3: Stage S3 (v4-FM) on top of scaled Stage S2
#   Step 4: Expanded eval suite across all 4 models (iid, ood_dipping, ood_three_layer,
#           manifold, canon, external basins, within-site/spatial log-std, KO20/40,
#           cross-station correlation rho(dx, f), and Sa(T) propagation)
set -euo pipefail

REPO="${REPO:-$HOME/surrogate-seismic-waves}"
PY="${PY:-python3}"
CACHE="$REPO/data/vardomain/cache_t2"
CKPT_ROOT="$REPO/checkpoints/vardomain/v3_operator"
V3="$REPO/experiments/GIFNO-VARDOMAIN/v3"

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MPLCONFIGDIR="/tmp/mpl_lambda"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

cd "$REPO"
echo "=== Lambda Pipeline Start: $(date -u) ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

S2_BASE="$CKPT_ROOT/s2_v4_t2_s0"
S3_ON_BASE="$CKPT_ROOT/s3_v4_fm_t2_s0"
S2_SCALED="$CKPT_ROOT/s2_v4_a100_s0"
S3_ON_SCALED="$CKPT_ROOT/s3_v4_fm_a100_s0"

# Step 0: Expanded eval on existing s2_v4_t2_s0 baseline (fast, ~30s on A100)
if [ ! -f "$S2_BASE/eval_expanded.json" ]; then
    echo "=== [Step 0] Expanded eval on s2_v4_t2_s0 baseline: $(date -u) ==="
    "$PY" -u "$V3/eval_expanded_suite.py" \
        --ckpt "$S2_BASE/best_model.pt" \
        --cache "$CACHE" \
        --batch 16 \
        --out-json "$S2_BASE/eval_expanded.json"
fi

# Step 1: Stage S3 (v4-FM) on existing s2_v4_t2_s0 + auto sigma_0 check
if [ ! -f "$S3_ON_BASE/best_refiner.pt" ]; then
    echo "=== [Step 1] Training Stage S3 (v4-FM) on s2_v4_t2_s0: $(date -u) ==="
    "$PY" -u "$V3/train_flow_s3.py" \
        --base-ckpt "$S2_BASE/best_model.pt" \
        --cache "$CACHE" \
        --out "$S3_ON_BASE" \
        --base-ch 48 \
        --f-fm 256 \
        --sigma-0 0.0 \
        --epochs 60 \
        --batches-per-epoch 250 \
        --batch 8 \
        --grad-accum 1 \
        --lr 3e-4 \
        --lambda-energy 0.25 \
        --canon-share 0.30 \
        --workers 6 \
        --seed 0
fi

if [ ! -f "$S3_ON_BASE/eval_s3.json" ]; then
    echo "=== [Step 1b] Eval S3 external + plots on s2_v4_t2_s0: $(date -u) ==="
    "$PY" -u "$V3/eval_flow_s3.py" \
        --base-ckpt "$S2_BASE/best_model.pt" \
        --refiner-ckpt "$S3_ON_BASE/best_refiner.pt" \
        --n-samples 16 \
        --n-steps 8 \
        --out-json "$S3_ON_BASE/eval_s3.json" \
        --fig-dir "$S3_ON_BASE/figures"
fi

if [ ! -f "$S3_ON_BASE/eval_expanded.json" ]; then
    echo "=== [Step 1c] Expanded eval on s3_v4_fm_t2_s0: $(date -u) ==="
    "$PY" -u "$V3/eval_expanded_suite.py" \
        --ckpt "$S2_BASE/best_model.pt" \
        --refiner-ckpt "$S3_ON_BASE/best_refiner.pt" \
        --cache "$CACHE" \
        --batch 16 \
        --n-samples 8 \
        --n-steps 8 \
        --out-json "$S3_ON_BASE/eval_expanded.json"
fi

# Step 2: Scaled Stage S2 (v4, batch=8, all 5m stations, 60 ep + spatial-std loss)
if [ ! -f "$S2_SCALED/best_model.pt" ]; then
    echo "=== [Step 2] Training Scaled Stage S2 (s2_v4_a100_s0): $(date -u) ==="
    "$PY" -u "$V3/train_v3.py" \
        --cache "$CACHE" \
        --out "$S2_SCALED" \
        --arch-version v4 \
        --readout warped \
        --base-channels 32 \
        --head-hidden 96 \
        --xf-hidden 64 \
        --f-coarse 192 \
        --unroll-schedule 2,3,4 \
        --section-stride 5 \
        --max-train-stations 0 \
        --canon-share 0.25 \
        --near-1d-share 0.05 \
        --epochs 60 \
        --batches-per-epoch 300 \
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

if [ ! -f "$S2_SCALED/eval_v3.json" ]; then
    echo "=== [Step 2b] Standard eval + diagnostics on s2_v4_a100_s0: $(date -u) ==="
    "$PY" -u "$V3/eval_v3.py" \
        --ckpt "$S2_SCALED/best_model.pt" \
        --cache "$CACHE" \
        --batch 16 \
        --out-json "$S2_SCALED/eval_v3.json"
    "$PY" -u "$V3/plot_v3_diagnostics.py" \
        --ckpt "$S2_SCALED/best_model.pt" \
        --cache "$CACHE" \
        --out-dir "$S2_SCALED/figures" \
        --tag "S2 v4 Scaled (A100)"
fi

if [ ! -f "$S2_SCALED/eval_expanded.json" ]; then
    echo "=== [Step 2c] Expanded eval on s2_v4_a100_s0: $(date -u) ==="
    "$PY" -u "$V3/eval_expanded_suite.py" \
        --ckpt "$S2_SCALED/best_model.pt" \
        --cache "$CACHE" \
        --batch 16 \
        --out-json "$S2_SCALED/eval_expanded.json"
fi

# Step 3: Stage S3 (v4-FM) on top of scaled Stage S2 (optional; disabled by default for Paper 2 multiscale focus)
RUN_S3="${RUN_S3:-0}"
if [ "$RUN_S3" = "1" ]; then
if [ ! -f "$S3_ON_SCALED/best_refiner.pt" ]; then
    echo "=== [Step 3] Training Stage S3 (v4-FM) on s2_v4_a100_s0: $(date -u) ==="
    "$PY" -u "$V3/train_flow_s3.py" \
        --base-ckpt "$S2_SCALED/best_model.pt" \
        --cache "$CACHE" \
        --out "$S3_ON_SCALED" \
        --base-ch 48 \
        --f-fm 256 \
        --sigma-0 0.0 \
        --epochs 60 \
        --batches-per-epoch 250 \
        --batch 8 \
        --grad-accum 1 \
        --lr 3e-4 \
        --lambda-energy 0.25 \
        --canon-share 0.30 \
        --workers 6 \
        --seed 0
fi

if [ ! -f "$S3_ON_SCALED/eval_s3.json" ]; then
    echo "=== [Step 3b] Eval S3 external + plots on s2_v4_a100_s0: $(date -u) ==="
    "$PY" -u "$V3/eval_flow_s3.py" \
        --base-ckpt "$S2_SCALED/best_model.pt" \
        --refiner-ckpt "$S3_ON_SCALED/best_refiner.pt" \
        --n-samples 16 \
        --n-steps 8 \
        --out-json "$S3_ON_SCALED/eval_s3.json" \
        --fig-dir "$S3_ON_SCALED/figures"
fi

if [ ! -f "$S3_ON_SCALED/eval_expanded.json" ]; then
    echo "=== [Step 3c] Expanded eval on s3_v4_fm_a100_s0: $(date -u) ==="
    "$PY" -u "$V3/eval_expanded_suite.py" \
        --ckpt "$S2_SCALED/best_model.pt" \
        --refiner-ckpt "$S3_ON_SCALED/best_refiner.pt" \
        --cache "$CACHE" \
        --batch 16 \
        --n-samples 8 \
        --n-steps 8 \
        --out-json "$S3_ON_SCALED/eval_expanded.json"
fi
fi

echo "=== Lambda Pipeline Complete: $(date -u) ==="
