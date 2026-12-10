#!/usr/bin/env bash
# Stage and submit the Part 2 Treasure Island (ti) OpenSees correction job on Savio
# (f1 = 0.6008 Hz, f2 = 10.0 Hz, dt = 0.01 s, duration = 100.0 s, BASIN_SOLVER = Mumps).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
REMOTE_HOST="${SAVIO_HOST:-savio}"
REMOTE_ROOT="/global/scratch/users/kurtwal98/vardomain/part2_ext_f2_10hz"

echo "[1/4] Creating remote directories on ${REMOTE_HOST}:${REMOTE_ROOT} ..."
ssh "${REMOTE_HOST}" "mkdir -p '${REMOTE_ROOT}/logs' '${REMOTE_ROOT}/case7a' '${REMOTE_ROOT}/hpc' '${REMOTE_ROOT}/grids'"

echo "[2/4] Syncing case7a solver helpers, hpc runner, and ti_center_vs.npz ..."
rsync -avz "${REPO_ROOT}/experiments/case7a/"*.py "${REMOTE_HOST}:${REMOTE_ROOT}/case7a/"
rsync -avz \
  "${SCRIPT_DIR}/savio_external_f2_10hz.py" \
  "${SCRIPT_DIR}/savio_part2_f2_10hz_external.slurm" \
  "${REMOTE_HOST}:${REMOTE_ROOT}/hpc/"
rsync -avz \
  "${REPO_ROOT}/experiments/GIFNO-VARDOMAIN/external/grids/ti_center_vs.npz" \
  "${REMOTE_HOST}:${REMOTE_ROOT}/grids/ti_center_vs.npz"

echo "[3/4] Submitting sbatch --array=0 (site=ti) on ${REMOTE_HOST} ..."
JOB_OUT="$(ssh "${REMOTE_HOST}" "sbatch --array=0 '${REMOTE_ROOT}/hpc/savio_part2_f2_10hz_external.slurm'")"
echo "${JOB_OUT}"

JOB_ID="$(awk '{print $NF}' <<<"${JOB_OUT}")"
echo "[4/4] Queue status for job ${JOB_ID}:"
ssh "${REMOTE_HOST}" "squeue -j '${JOB_ID}'"
