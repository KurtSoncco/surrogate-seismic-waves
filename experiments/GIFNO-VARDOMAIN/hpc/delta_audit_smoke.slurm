#!/bin/bash
# Install the training stack and run a closed-test audit smoke.
# This account cannot create /scratch/bbkr. Everything stays on the
# project NVMe allocation.
#
#   sbatch experiments/GIFNO-VARDOMAIN/hpc/delta_audit_smoke.slurm
#SBATCH --job-name=vd_smoke
#SBATCH --account=bgpu-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=/work/nvme/bgpu/ksonccosinchi/vardomain/logs/smoke-%j.out
#SBATCH --error=/work/nvme/bgpu/ksonccosinchi/vardomain/logs/smoke-%j.err

set -euo pipefail

ROOT=/work/nvme/bgpu/ksonccosinchi/vardomain
mkdir -p "${ROOT}/logs"
printf '%s\n' "${ROOT}" > "${ROOT}/ROOT.txt"

REPO="${ROOT}/repo"
[[ -f "${ROOT}/cache/freq.npy" ]] || { echo "missing ${ROOT}/cache/freq.npy"; exit 1; }
# cray-mpich, pulled in by the default PrgEnv, warns unless a network
# target is already loaded. module purge removes that target. This job
# does not use MPI. Do not touch /scratch.
module load craype-network-ofi
module load python/3.13.5-gcc13.3.1
if [[ ! -x "${ROOT}/.venv/bin/python" ]]; then
  python -m venv "${ROOT}/.venv"
fi
# shellcheck disable=SC1091
source "${ROOT}/.venv/bin/activate"
if [[ ! -f "${ROOT}/.venv/.packages-installed" ]]; then
  python -m pip install -U pip
  python -m pip install numpy scipy 'neuraloperator>=2.0.0' h5py tqdm pandas
  python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  touch "${ROOT}/.venv/.packages-installed"
fi
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
if ! python -c "import torch; assert torch.cuda.is_available(), torch.__version__"; then
  echo "cu128 torch cannot see CUDA; retrying cu124"
  python -m pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124
  python -c "import torch; assert torch.cuda.is_available(), torch.__version__"
fi
python -c "import torch; print('cuda', torch.cuda.get_device_name(0), torch.__version__)"

cd "${REPO}/experiments/GIFNO-VARDOMAIN"
python -u train.py \
  --cache "${ROOT}/cache" --stage unified --protocol audit \
  --smoke --skip-test --workers 4 --overwrite \
  --out "${ROOT}/audit/smoke"

# The smoke itself is four batches and does not time the workers. A real
# epoch spends most of its time in validation, and --no-early-stop skips
# that pass, so each timing run is one short training epoch with validation
# on. Python's log stays on the job stdout: capturing it and comparing it
# in (( )) makes bash read "manifold" out of the selection-family string.
time_workers() {
  local workers="$1"
  local dest="${ROOT}/audit/smoke_w${workers}"
  local start elapsed
  start=$(date +%s)
  python -u train.py \
    --cache "${ROOT}/cache" --stage unified --protocol audit \
    --cv-fold 0 --cv-folds 5 --cv-seed 0 \
    --subset-seed 0 --model-seed 0 --sampler-seed 0 \
    --iid-group-frac 0.25 --fixed-batches 16 --epochs 1 \
    --skip-test --workers "${workers}" --overwrite \
    --out "${dest}"
  elapsed=$(( $(date +%s) - start ))
  printf '%s\n' "${elapsed}" > "${dest}.seconds"
  echo "workers ${workers} finished in ${elapsed}s"
}
time_workers 0
time_workers 4
w0="$(tr -cd '0-9' < "${ROOT}/audit/smoke_w0.seconds")"
w4="$(tr -cd '0-9' < "${ROOT}/audit/smoke_w4.seconds")"
echo "worker timing seconds workers4=${w4} workers0=${w0}"
if (( w4 <= w0 )); then
  echo 4 > "${ROOT}/workers.txt"
else
  echo 0 > "${ROOT}/workers.txt"
fi
echo "array workers=$(cat "${ROOT}/workers.txt")"
