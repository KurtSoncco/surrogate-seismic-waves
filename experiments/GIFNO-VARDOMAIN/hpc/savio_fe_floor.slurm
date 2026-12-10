#!/bin/bash
# Workstream A.1: 9-run FE numerical dispersion floor study (dx in {0.5, 1.0, 2.0} m, T = 100 s, Mumps).
#
#SBATCH --job-name=fe_floor_mumps
#SBATCH --account=fc_tfsurrogate
#SBATCH --partition=savio4_htc
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=120G
#SBATCH --time=72:00:00
#SBATCH --array=0-8
#SBATCH --output=/global/scratch/users/kurtwal98/vardomain/fe_floor/logs/%A_%a.out
#SBATCH --error=/global/scratch/users/kurtwal98/vardomain/fe_floor/logs/%A_%a.err

set -euo pipefail

ROOT="${ROOT:-/global/scratch/users/kurtwal98/vardomain/fe_floor}"
VENV="${VENV:-/global/home/users/kurtwal98/seiskit/.venv}"
export SEISKIT_ROOT="${SEISKIT_ROOT:-/global/scratch/users/kurtwal98/vardomain/timing15/seiskit}"
CASE_DIR="${CASE_DIR:-${ROOT}/case7a}"
MANIFEST="${MANIFEST:-${ROOT}/fe_floor_manifest.csv}"

export BASIN_SOLVER=Mumps
export SECTION_PAD_M=500
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-14}"
export OPENBLAS_NUM_THREADS="${OMP_NUM_THREADS}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"
export NUMEXPR_NUM_THREADS="${OMP_NUM_THREADS}"
export OMP_PROC_BIND=close
export PYTHONDONTWRITEBYTECODE=1

mkdir -p "${ROOT}/logs"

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

python - <<'PY'
import inspect, os, sys
sys.path.insert(0, os.environ["SEISKIT_ROOT"])
from seiskit.config import AnalysisConfig
if "xi_soil_base" not in inspect.signature(AnalysisConfig.__init__).parameters:
    raise SystemExit("seiskit rejects xi_soil_base; refusing the home copy")
print("seiskit", os.environ["SEISKIT_ROOT"], flush=True)
print("threads", os.environ["OMP_NUM_THREADS"], "solver", os.environ["BASIN_SOLVER"], flush=True)
PY

cd "${ROOT}"
python -u "${CASE_DIR}/run_sections.py" \
    --manifest "${MANIFEST}" \
    --out-dir "${ROOT}" \
    --index "${SLURM_ARRAY_TASK_ID}" \
    --pad-m 500

LOG="${ROOT}/logs/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
if grep -q "Falling back to UmfPack" "${LOG}" 2>/dev/null; then
  echo "UmfPack fallback is not allowed" >&2
  exit 1
fi
