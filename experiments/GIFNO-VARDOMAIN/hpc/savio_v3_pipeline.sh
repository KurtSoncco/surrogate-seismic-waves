#!/bin/bash
# Savio GPU pipeline for High-Frequency g(x, f) Stages S1 (v3.2), S2 (v4), and S3 (v4-FM).
# Ready to submit once Savio maintenance lifts (defaults to savio4_gpu A5000; set GPU_TIER=a40 for 48 GB A40).
#
# Usage on Savio:
#   STAGE=s1_t2 sbatch experiments/GIFNO-VARDOMAIN/hpc/savio_v3_pipeline.sh
#   STAGE=s2_v4 sbatch --partition=savio3_gpu --qos=a40_gpu3_normal --gres=gpu:A40:1 experiments/GIFNO-VARDOMAIN/hpc/savio_v3_pipeline.sh
#   STAGE=s3_fm BASE_CKPT=... sbatch experiments/GIFNO-VARDOMAIN/hpc/savio_v3_pipeline.sh
#
#SBATCH --job-name=vd_hifreq
#SBATCH --account=fc_tfsurrogate
#SBATCH --qos=a5k_gpu4_normal
#SBATCH --partition=savio4_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:A5000:1
#SBATCH --time=24:00:00
#SBATCH --output=/global/scratch/users/kurtwal98/vardomain/logs/vd_%x_%j.out
#SBATCH --error=/global/scratch/users/kurtwal98/vardomain/logs/vd_%x_%j.err

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/global/scratch/users/kurtwal98/vardomain/repo}"
VENV="${VENV:-/global/home/users/kurtwal98/surrogate-seismic-waves/.venv}"
VD_DIR="${PROJECT_ROOT}/experiments/GIFNO-VARDOMAIN"
CACHE="${CACHE:-/global/scratch/users/kurtwal98/vardomain/cache_t2}"
OUT_ROOT="${OUT_ROOT:-/global/scratch/users/kurtwal98/vardomain/checkpoints/v3_operator}"
STAGE="${STAGE:-s1_t2}"
SEED="${SEED:-0}"

module purge
module load python/3.11 2>/dev/null || true
module load cuda/12.6.0 2>/dev/null || module load cuda/12.4 2>/dev/null || true

cd "${PROJECT_ROOT}"
# shellcheck source=/dev/null
source "${VENV}/bin/activate"
mkdir -p "${OUT_ROOT}"

echo "=== Savio High-Freq Pipeline STAGE=${STAGE} SEED=${SEED} ==="
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo n/a)"

case "${STAGE}" in
  s1_tier1)
    RUN_DIR="${OUT_ROOT}/s1_v3_2_tier1_s${SEED}"
    srun python -u "${VD_DIR}/v3/train_v3.py" \
      --cache "/global/scratch/users/kurtwal98/vardomain/cache" \
      --out "${RUN_DIR}" \
      --arch-version v3_2 --readout warped \
      --section-stride 5 --canon-share 0.0 \
      --epochs 60 --batches-per-epoch 400 --batch 8 --grad-accum 2 \
      --lr 2e-4 --warmup-epochs 2.0 --ema-decay 0.992 --seed "${SEED}"
    python -u "${VD_DIR}/v3/eval_v3.py" --ckpt "${RUN_DIR}/best_model.pt" --cache "${CACHE}"
    ;;
  s1_t2)
    RUN_DIR="${OUT_ROOT}/s1_v3_2_t2_s${SEED}"
    srun python -u "${VD_DIR}/v3/train_v3.py" \
      --cache "${CACHE}" \
      --out "${RUN_DIR}" \
      --arch-version v3_2 --readout warped \
      --section-stride 5 --canon-share 0.25 \
      --epochs 60 --batches-per-epoch 400 --batch 8 --grad-accum 2 \
      --lr 2e-4 --warmup-epochs 2.0 --ema-decay 0.992 --seed "${SEED}"
    python -u "${VD_DIR}/v3/eval_v3.py" --ckpt "${RUN_DIR}/best_model.pt" --cache "${CACHE}"
    ;;
  s2_v4)
    RUN_DIR="${OUT_ROOT}/s2_v4_t2_s${SEED}"
    srun python -u "${VD_DIR}/v3/train_v3.py" \
      --cache "${CACHE}" \
      --out "${RUN_DIR}" \
      --arch-version v4 --readout warped \
      --unroll-schedule 2,4,6 \
      --section-stride 5 --canon-share 0.25 \
      --epochs 60 --batches-per-epoch 400 --batch 4 --grad-accum 4 \
      --lr 2e-4 --warmup-epochs 2.5 --ema-decay 0.992 --seed "${SEED}"
    python -u "${VD_DIR}/v3/eval_v3.py" --ckpt "${RUN_DIR}/best_model.pt" --cache "${CACHE}"
    ;;
  s3_fm)
    BASE_CKPT="${BASE_CKPT:-${OUT_ROOT}/s2_v4_t2_s${SEED}/best_model.pt}"
    RUN_DIR="${OUT_ROOT}/s3_v4_fm_t2_s${SEED}"
    srun python -u "${VD_DIR}/v3/train_flow_s3.py" \
      --base-ckpt "${BASE_CKPT}" \
      --cache "${CACHE}" \
      --out "${RUN_DIR}" \
      --epochs 80 --batches-per-epoch 250 --batch 8 --grad-accum 2 \
      --lr 3e-4 --canon-share 0.30 --seed "${SEED}"
    python -u "${VD_DIR}/v3/eval_flow_s3.py" --base-ckpt "${BASE_CKPT}" --refiner-ckpt "${RUN_DIR}/best_refiner.pt"
    ;;
  *)
    echo "Unknown STAGE=${STAGE} (expected s1_tier1, s1_t2, s2_v4, s3_fm)" >&2
    exit 1
    ;;
esac
