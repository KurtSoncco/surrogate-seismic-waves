#!/bin/bash
# Fifteen audit cells: folds 0-4 and nested IID fractions 0.25, 0.50, 1.00.
# Same flags as hpc/audit_learning_curve.sh. The test split stays closed.
# Worker count is the smoke job's workers.txt.
#
#   sbatch experiments/GIFNO-VARDOMAIN/hpc/delta_audit_array.slurm
#SBATCH --job-name=vd_audit
#SBATCH --account=bgpu-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --array=0-14
#SBATCH --output=/work/nvme/bgpu/ksonccosinchi/vardomain/logs/audit-%A_%a.out
#SBATCH --error=/work/nvme/bgpu/ksonccosinchi/vardomain/logs/audit-%A_%a.err

set -euo pipefail

ROOT=/work/nvme/bgpu/ksonccosinchi/vardomain
WORKERS="$(cat "${ROOT}/workers.txt")"
REPO="${ROOT}/repo"
module load craype-network-ofi
module load python/3.13.5-gcc13.3.1
# shellcheck disable=SC1091
source "${ROOT}/.venv/bin/activate"

FRACS=(0.25 0.50 1.00)
FOLD=$(( SLURM_ARRAY_TASK_ID / 3 ))
FRAC="${FRACS[$(( SLURM_ARRAY_TASK_ID % 3 ))]}"
OUT="${ROOT}/audit/iid${FRAC}_f${FOLD}"

echo "cell fold=${FOLD} frac=${FRAC} workers=${WORKERS} root=${ROOT}"
cd "${REPO}/experiments/GIFNO-VARDOMAIN"
python -u train.py \
  --cache "${ROOT}/cache" --stage unified --protocol audit \
  --cv-fold "${FOLD}" --cv-folds 5 --cv-seed 0 \
  --subset-seed 0 --model-seed 0 --sampler-seed 0 \
  --iid-group-frac "${FRAC}" --fixed-batches 1560 \
  --epochs 60 --patience 1000 --skip-test --workers "${WORKERS}" \
  --out "${OUT}"
