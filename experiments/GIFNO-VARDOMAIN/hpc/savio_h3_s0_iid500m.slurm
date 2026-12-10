#!/bin/bash
# Savio GPU training for Part 1 Section 9:
#   Probe whether S0 (AREALS+GeoPT) pretraining + pure 500 m active-domain IID training
#   (no Rayleigh anchors, zero manifold/canon, zero pad-width augmentation) generalizes across widths.
#
# Runs two sequential arms matching h1_iid_500m hyperparameters:
#   1. h3_s0_iid_500m       (--core-lr-mult 0.5, matching S0+S2)
#   2. h3_s0_iid_500m_lowlr (--core-lr-mult 0.1, protecting S0 scale-invariant encoder)
#
#SBATCH --job-name=vd_h3_s0_500m
#SBATCH --account=fc_tfsurrogate
#SBATCH --qos=a5k_gpu4_normal
#SBATCH --partition=savio4_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:A5000:1
#SBATCH --time=06:00:00
#SBATCH --output=/global/scratch/users/kurtwal98/vardomain/logs/vd_%x_%j.out
#SBATCH --error=/global/scratch/users/kurtwal98/vardomain/logs/vd_%x_%j.err

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/global/scratch/users/kurtwal98/vardomain/repo}"
VENV="${VENV:-/global/home/users/kurtwal98/surrogate-seismic-waves/.venv}"
V3="${PROJECT_ROOT}/experiments/GIFNO-VARDOMAIN/v3"
CACHE="${CACHE:-/global/scratch/users/kurtwal98/vardomain/cache}"
OUT_ROOT="${OUT_ROOT:-/global/scratch/users/kurtwal98/vardomain/checkpoints/v3_operator}"
S0_CORE="${OUT_ROOT}/s0_geom_areals_geopt/best_geom_core.pt"

module purge
module load python/3.11 2>/dev/null || true
module load cuda/12.6.0 2>/dev/null || module load cuda/12.4 2>/dev/null || true

cd "${PROJECT_ROOT}"
# shellcheck source=/dev/null
source "${VENV}/bin/activate"
mkdir -p "${OUT_ROOT}"

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

echo "=== Savio GPU H3 (S0 + pure 500 m IID, no Rayleigh anchors) ==="
echo "Host: $(hostname) | Date: $(date -u)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo n/a)"

run_arm() {
    local name="$1"
    local core_lr_mult="$2"
    local out_dir="${OUT_ROOT}/${name}"

    if [ ! -f "${out_dir}/best_model.pt" ]; then
        echo "=== [${name}] core_lr_mult=${core_lr_mult} START: $(date -u) ==="
        python -u "${V3}/train_v3.py" \
            --cache "${CACHE}" \
            --out "${out_dir}" \
            --arch-version v4 \
            --readout warped \
            --no-rayleigh-anchors \
            --band-split-mode none \
            --pretrained-core "${S0_CORE}" \
            --core-lr-mult "${core_lr_mult}" \
            --train-families iid \
            --iid-widths 500 \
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
            --workers 4 \
            --seed 0
        echo "=== [${name}] DONE: $(date -u) ==="
    else
        echo "=== [${name}] already has best_model.pt, skipping ==="
    fi
}

run_arm "h3_s0_iid_500m" "0.5"
run_arm "h3_s0_iid_500m_lowlr" "0.1"

echo "=== All H3 Savio GPU arms finished: $(date -u) ==="
