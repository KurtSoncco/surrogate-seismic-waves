#!/bin/bash
# Part 2 Steep-Dipping & Pinch-Out Wedge Benchmark (f2 = 10.0 Hz, dt = 0.01 s, 10 m bedrock, 500 m pads).
# Ready for manual `sbatch` submission on Savio. Do not run with UmfPack.
#
#SBATCH --job-name=p2_steep_wedge
#SBATCH --account=fc_tfsurrogate
#SBATCH --partition=savio4_htc
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-91%24
#SBATCH --output=/global/scratch/users/kurtwal98/vardomain/steep_wedge_p2/logs/%A_%a.out
#SBATCH --error=/global/scratch/users/kurtwal98/vardomain/steep_wedge_p2/logs/%A_%a.err

set -euo pipefail

ROOT="${ROOT:-/global/scratch/users/kurtwal98/vardomain/steep_wedge_p2}"
VENV="${VENV:-/global/home/users/kurtwal98/seiskit/.venv}"
export SEISKIT_ROOT="${SEISKIT_ROOT:-/global/scratch/users/kurtwal98/vardomain/timing15/seiskit}"
CASE_DIR="${CASE_DIR:-${ROOT}/case7a}"
MANIFEST="${MANIFEST:-${ROOT}/steep_dipping_wedge_p2.csv}"
OUT_DIR="${OUT_DIR:-${ROOT}}"

export BASIN_SOLVER=Mumps
export SECTION_PAD_M=500
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${OMP_NUM_THREADS}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"
export NUMEXPR_NUM_THREADS="${OMP_NUM_THREADS}"
export OMP_PROC_BIND=close
export PYTHONDONTWRITEBYTECODE=1

mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/h5" "${OUT_DIR}/work"

# Array-bounds guard: exit cleanly if SLURM_ARRAY_TASK_ID >= N_ROWS.
N_ROWS=$(($(wc -l < "${MANIFEST}") - 1))
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if [ "${TASK_ID}" -ge "${N_ROWS}" ]; then
  echo "SLURM_ARRAY_TASK_ID=${TASK_ID} >= N_ROWS=${N_ROWS} in ${MANIFEST}; exiting cleanly."
  exit 0
fi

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

cd "${OUT_DIR}"
python -u "${CASE_DIR}/run_sections.py" \
    --manifest "${MANIFEST}" \
    --out-dir "${OUT_DIR}" \
    --index "${TASK_ID}" \
    --pad-m 500

LOG="${OUT_DIR}/logs/${SLURM_ARRAY_JOB_ID:-local}_${TASK_ID}.out"
if grep -q "Falling back to UmfPack" "${LOG}" 2>/dev/null; then
  echo "UmfPack fallback is not allowed" >&2
  exit 1
fi
