#!/bin/bash
# Savio A40 (48 GB) cold-scratch 20-epoch pure-IID training for Part 1:
#   h4_iid_local_scale_scratch — strictly f2 == 10.0 Hz 2-layer horizontal IID (zero S0,
#   zero manifold/canon f2=3*f1, no Rayleigh anchors), fixing the 500m width-leakage
#   bottlenecks via physical scattering gate radii (15,50,125,250 m), coarse contrast
#   radius 250 m, alpha-keyed AxialDistanceAttentionX, and edge-pad jitter [96, 640] m.
#
#SBATCH --job-name=vd_h4_local
#SBATCH --account=fc_tfsurrogate
#SBATCH --qos=a40_gpu3_normal
#SBATCH --partition=savio3_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:A40:1
#SBATCH --time=06:00:00
#SBATCH --output=/global/scratch/users/kurtwal98/vardomain/logs/vd_%x_%j.out
#SBATCH --error=/global/scratch/users/kurtwal98/vardomain/logs/vd_%x_%j.err

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/global/scratch/users/kurtwal98/vardomain/repo}"
VENV="${VENV:-/global/home/users/kurtwal98/surrogate-seismic-waves/.venv}"
V3="${PROJECT_ROOT}/experiments/GIFNO-VARDOMAIN/v3"
CACHE="${CACHE:-/global/scratch/users/kurtwal98/vardomain/cache}"
WIDTH_GEN="${WIDTH_GEN:-/global/scratch/users/kurtwal98/vardomain/width_gen_p1/packed}"
OUT_ROOT="${OUT_ROOT:-/global/scratch/users/kurtwal98/vardomain/checkpoints/v3_operator}"
OUT_DIR="${OUT_DIR:-${OUT_ROOT}/h4_iid_local_scale_scratch}"

module purge
module load python/3.11 2>/dev/null || true
module load cuda/12.6.0 2>/dev/null || module load cuda/12.4 2>/dev/null || true

cd "${PROJECT_ROOT}"
# shellcheck source=/dev/null
source "${VENV}/bin/activate"
mkdir -p "${OUT_ROOT}" "/global/scratch/users/kurtwal98/vardomain/logs"

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

echo "=== Savio A40 H4 (Cold-Scratch Width-Invariant Pure f2=10Hz IID, Zero S0) ==="
echo "Host: $(hostname) | Date: $(date -u)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo n/a)"

python -u "${V3}/train_v3.py" \
    --cache "${CACHE}" \
    --out "${OUT_DIR}" \
    --arch-version v4 \
    --readout warped \
    --no-rayleigh-anchors \
    --require-f2-10hz \
    --band-split-mode none \
    --gate-radii-m 15,50,125,250 \
    --coarse-contrast-radius-m 250.0 \
    --alpha-mask-attn \
    --min-decay-per-cell 0.025 \
    --pad-jitter-range 96,640 \
    --train-families iid \
    --iid-widths 500,1000,1500 \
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
    --val-iid-limit 0 \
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
    --seed 0 \
    --amp

echo "=== Training complete: $(date -u) ==="

if [ -d "${WIDTH_GEN}" ]; then
    python -u "${V3}/eval_narrow_horiz_p1.py" \
        --npz-dir "${WIDTH_GEN}" \
        --freq "${CACHE}/freq.npy" \
        --models "GSR-ResNO (IID-LocalScale)=${OUT_DIR}/best_model.pt" \
        --out-dir "${OUT_DIR}/width_gen_eval"
fi

echo "=== Savio H4 pipeline finished: $(date -u) ==="
