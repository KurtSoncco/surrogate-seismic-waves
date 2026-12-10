#!/bin/bash
# Savio A40 (48 GB) concurrent 5-arm physical channel ablation for v4:
#   array=0: baseline (all 12 PHYS_CHANNELS) + post-hoc channel_importance_v3.py
#   array=1: tau       (zeros CH_TAU_NORM, CH_TAU_FRAC)
#   array=2: grad      (zeros CH_DZ_LOG_VS, CH_DX_LOG_VS)
#   array=3: col_stats (zeros CH_COL_LOG_F0, CH_COL_LOG_IMP)
#   array=4: minimal    (zeros all derived physics 4..9; keeps 0..3 + Rayleigh 10..11)
#   array=5: z_tau_norm (zeros CH_Z_NORM, CH_TAU_NORM — lowest-importance coords)
#
#SBATCH --job-name=vd_ch_ablate
#SBATCH --account=fc_tfsurrogate
#SBATCH --qos=a40_gpu3_normal
#SBATCH --partition=savio3_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:A40:1
#SBATCH --array=0-5
#SBATCH --time=03:00:00
#SBATCH --output=/global/scratch/users/kurtwal98/vardomain/logs/vd_%x_%A_%a.out
#SBATCH --error=/global/scratch/users/kurtwal98/vardomain/logs/vd_%x_%A_%a.err

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/global/scratch/users/kurtwal98/vardomain/repo}"
VENV="${VENV:-/global/home/users/kurtwal98/surrogate-seismic-waves/.venv}"
V3="${PROJECT_ROOT}/experiments/GIFNO-VARDOMAIN/v3"
CACHE="${CACHE:-/global/scratch/users/kurtwal98/vardomain/cache}"
WIDTH_GEN="${WIDTH_GEN:-/global/scratch/users/kurtwal98/vardomain/width_gen_p1/packed}"
OUT_ROOT="${OUT_ROOT:-/global/scratch/users/kurtwal98/vardomain/checkpoints/v3_operator/channel_ablation}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"

ARMS=("baseline" "tau" "grad" "col_stats" "minimal" "z_tau_norm")
ABLATE_GROUPS=("" "tau" "grad" "col_stats" "minimal" "z_tau_norm")
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
ARM="${ARMS[${TASK_ID}]}"
ABLATE_GROUP="${ABLATE_GROUPS[${TASK_ID}]}"
OUT_DIR="${OUT_ROOT}/${ARM}"

module purge
module load python/3.11 2>/dev/null || true
module load cuda/12.6.0 2>/dev/null || module load cuda/12.4 2>/dev/null || true

cd "${PROJECT_ROOT}"
# shellcheck source=/dev/null
source "${VENV}/bin/activate"
mkdir -p "${OUT_DIR}" "/global/scratch/users/kurtwal98/vardomain/logs"

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

echo "=== Savio A40 Channel Ablation [arm=${ARM}, ablate_groups='${ABLATE_GROUP}'] ==="
echo "Host: $(hostname) | Date: $(date -u) | ArrayTask: ${TASK_ID}"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo n/a)"

ABLATE_ARGS=()
if [ -n "${ABLATE_GROUP}" ]; then
    ABLATE_ARGS=(--ablate-groups "${ABLATE_GROUP}")
fi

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
    --batch "${BATCH_SIZE}" \
    --grad-accum "${GRAD_ACCUM}" \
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
    --amp \
    "${ABLATE_ARGS[@]}"

echo "=== Training complete (${ARM}): $(date -u) ==="

if [ "${TASK_ID}" -eq 0 ] && [ -f "${OUT_DIR}/best_model.pt" ]; then
    echo "=== Running post-hoc per-channel importance on baseline ==="
    python -u "${V3}/channel_importance_v3.py" \
        --checkpoint "${OUT_DIR}/best_model.pt" \
        --cache "${CACHE}" \
        --split val \
        --families iid,manifold,canon \
        --max-runs 64 \
        --batch 4 \
        --out "${OUT_DIR}/channel_importance_val.json"
fi

if [ -d "${WIDTH_GEN}" ] && [ -f "${OUT_DIR}/best_model.pt" ]; then
    python -u "${V3}/eval_narrow_horiz_p1.py" \
        --npz-dir "${WIDTH_GEN}" \
        --freq "${CACHE}/freq.npy" \
        --models "v4-${ARM}=${OUT_DIR}/best_model.pt" \
        --out-dir "${OUT_DIR}/width_gen_eval"
fi

echo "=== Savio Channel Ablation (${ARM}) finished: $(date -u) ==="
