#!/bin/bash
# Peyrusse Figure 12 Nice section, 100 s, Mumps. Preserves 15 s run in vardomain/nice_pey.
#
#SBATCH --job-name=nice_pey_100s
#SBATCH --account=fc_tfsurrogate
#SBATCH --partition=savio4_htc
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=/global/scratch/users/kurtwal98/vardomain/nice_pey_100s/logs/%j.out
#SBATCH --error=/global/scratch/users/kurtwal98/vardomain/nice_pey_100s/logs/%j.err

set -euo pipefail

ROOT="${ROOT:-/global/scratch/users/kurtwal98/vardomain/nice_pey_100s}"
VENV="${VENV:-/global/home/users/kurtwal98/seiskit/.venv}"
export SEISKIT_ROOT="${SEISKIT_ROOT:-/global/scratch/users/kurtwal98/vardomain/timing15/seiskit}"
export CASE_DIR="${ROOT}/case7a"
export BASIN_SOLVER=Mumps
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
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
python -u savio_nice_pey.py --grid "${ROOT}/section_1500.npz" --out-dir "${ROOT}" --duration-s 100.0
if grep -q "Falling back to UmfPack" "${ROOT}/logs/${SLURM_JOB_ID}.out" 2>/dev/null; then
  echo "UmfPack fallback is not allowed" >&2
  exit 1
fi
