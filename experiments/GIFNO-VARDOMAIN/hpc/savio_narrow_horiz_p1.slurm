#!/bin/bash
# Part 1 Narrow-Width (50, 100, 250 m) 2-Layer Horizontal Variable-Soil OpenSees Suite.
#
#SBATCH --job-name=p1_narrow_horiz
#SBATCH --account=fc_tfsurrogate
#SBATCH --partition=savio4_htc
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-18
#SBATCH --output=/global/scratch/users/kurtwal98/vardomain/narrow_horiz_p1/logs/%A_%a.out
#SBATCH --error=/global/scratch/users/kurtwal98/vardomain/narrow_horiz_p1/logs/%A_%a.err

set -euo pipefail

ROOT="${ROOT:-/global/scratch/users/kurtwal98/vardomain/narrow_horiz_p1}"
VENV="${VENV:-/global/home/users/kurtwal98/seiskit/.venv}"
export SEISKIT_ROOT="${SEISKIT_ROOT:-/global/scratch/users/kurtwal98/vardomain/timing15/seiskit}"
CASE_DIR="${CASE_DIR:-/global/scratch/users/kurtwal98/vardomain/canonical_basins_t2/case7a}"
MANIFEST="${MANIFEST:-${ROOT}/narrow_horiz_p1.csv}"

export BASIN_SOLVER=Mumps
export SECTION_PAD_M=500
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${OMP_NUM_THREADS}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"
export NUMEXPR_NUM_THREADS="${OMP_NUM_THREADS}"
export OMP_PROC_BIND=close
export PYTHONDONTWRITEBYTECODE=1

mkdir -p "${ROOT}/logs" "${ROOT}/h5" "${ROOT}/work"

# shellcheck disable=SC1091
source "${VENV}/bin/activate"
WHEEL_LIB="$("${VENV}/bin/python" - <<'PY'
from pathlib import Path
import sys
lib = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "openseespylinux" / "lib"
print(lib)
PY
)"
export LD_LIBRARY_PATH="${WHEEL_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

cd "${ROOT}"
python -u "${CASE_DIR}/run_sections.py" \
    --manifest "${MANIFEST}" \
    --out-dir "${ROOT}" \
    --index "${SLURM_ARRAY_TASK_ID}" \
    --pad-m 500
