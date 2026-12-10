#!/bin/bash
# Part 2 External Real Cross-Sections (ti, nice, nice_pey) at f2 = 10.0 Hz, dt = 0.01 s, T = 100 s.
# Array index 0=ti, 1=nice, 2=nice_pey. Ready for manual `sbatch` submission on Savio.
#
#SBATCH --job-name=p2_ext_f2_10hz
#SBATCH --account=fc_tfsurrogate
#SBATCH --partition=savio4_htc
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --array=0-2
#SBATCH --output=/global/scratch/users/kurtwal98/vardomain/part2_ext_f2_10hz/logs/%A_%a.out
#SBATCH --error=/global/scratch/users/kurtwal98/vardomain/part2_ext_f2_10hz/logs/%A_%a.err

set -euo pipefail

ROOT="${ROOT:-/global/scratch/users/kurtwal98/vardomain/part2_ext_f2_10hz}"
VENV="${VENV:-/global/home/users/kurtwal98/seiskit/.venv}"
export SEISKIT_ROOT="${SEISKIT_ROOT:-/global/scratch/users/kurtwal98/vardomain/timing15/seiskit}"
export CASE_DIR="${CASE_DIR:-${ROOT}/case7a}"
HPC_DIR="${HPC_DIR:-${ROOT}/hpc}"

export BASIN_SOLVER=Mumps
export SECTION_PAD_M=500
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export OPENBLAS_NUM_THREADS="${OMP_NUM_THREADS}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"
export NUMEXPR_NUM_THREADS="${OMP_NUM_THREADS}"
export OMP_PROC_BIND=close
export PYTHONDONTWRITEBYTECODE=1

SITES=("ti" "nice" "nice_pey")
GRIDS=("${ROOT}/grids/ti_center_vs.npz" "${ROOT}/grids/nice_vs.npz" "${ROOT}/grids/nice_pey/section_1500.npz")
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if [ "${TASK_ID}" -ge "${#SITES[@]}" ]; then
  echo "SLURM_ARRAY_TASK_ID=${TASK_ID} >= ${#SITES[@]}; exiting cleanly."
  exit 0
fi

SITE="${SITE:-${SITES[$TASK_ID]}}"
case "${SITE}" in
  ti)       GRID="${GRID:-${GRIDS[0]}}" ;;
  nice)     GRID="${GRID:-${GRIDS[1]}}" ;;
  nice_pey) GRID="${GRID:-${GRIDS[2]}}" ;;
  *) echo "Unknown SITE=${SITE}" >&2; exit 2 ;;
esac
OUT_DIR="${OUT_DIR:-${ROOT}/${SITE}}"
mkdir -p "${ROOT}/logs" "${OUT_DIR}/h5" "${OUT_DIR}/work"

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
python -u "${HPC_DIR}/savio_external_f2_10hz.py" \
    --site "${SITE}" \
    --grid "${GRID}" \
    --out-dir "${OUT_DIR}" \
    --f2-hz 10.0 \
    --dt-s 0.01 \
    --duration-s 100.0

LOG="${ROOT}/logs/${SLURM_ARRAY_JOB_ID:-local}_${TASK_ID}.out"
if grep -q "Falling back to UmfPack" "${LOG}" 2>/dev/null; then
  echo "UmfPack fallback is not allowed" >&2
  exit 1
fi
