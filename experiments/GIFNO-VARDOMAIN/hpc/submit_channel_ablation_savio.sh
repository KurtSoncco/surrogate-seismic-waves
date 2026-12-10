#!/usr/bin/env bash
# Sync updated v3/ and hpc/ files to Savio and submit the 5-arm concurrent GPU array.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
REMOTE_HOST="${SAVIO_HOST:-savio}"
REMOTE_REPO="${SAVIO_REPO:-/global/scratch/users/kurtwal98/vardomain/repo}"

echo "[1/3] Syncing v3/ and hpc/ to ${REMOTE_HOST}:${REMOTE_REPO} ..."
rsync -avz \
  "${REPO_ROOT}/experiments/GIFNO-VARDOMAIN/v3/"*.py \
  "${REMOTE_HOST}:${REMOTE_REPO}/experiments/GIFNO-VARDOMAIN/v3/"
rsync -avz \
  "${SCRIPT_DIR}/savio_channel_ablation.slurm" \
  "${REMOTE_HOST}:${REMOTE_REPO}/experiments/GIFNO-VARDOMAIN/hpc/"

echo "[2/3] Submitting sbatch --array=0-4 on ${REMOTE_HOST} ..."
JOB_OUT="$(ssh "${REMOTE_HOST}" "sbatch '${REMOTE_REPO}/experiments/GIFNO-VARDOMAIN/hpc/savio_channel_ablation.slurm'")"
echo "${JOB_OUT}"

JOB_ID="$(awk '{print $NF}' <<<"${JOB_OUT}")"
echo "[3/3] Queue status for job ${JOB_ID}:"
ssh "${REMOTE_HOST}" "squeue -j '${JOB_ID}'"
