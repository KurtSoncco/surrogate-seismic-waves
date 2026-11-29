#!/bin/bash
# Nice city section, 15 s, Mumps.
#
# UmfPack on this OpenSees wheel is umfpack_di. On a 3000 x 250 mesh its
# numeric factorization returns UMFPACK_ERROR_out_of_memory at a few GB RSS,
# and raising the Slurm memory to 180G or 200G did not change that. Mumps
# factored that larger mesh in one process at about 6 GB. This mesh is
# 3000 x 75 (2000 m interior, 500 m pads, 75 m depth). One factorization
# cannot be split across independent jobs. The cores below are OpenMP
# threads inside that one Mumps factorization (libgomp is in the wheel).
# Do not set BASIN_SOLVER=UmfPack.
#
#   cd /global/scratch/users/kurtwal98/vardomain/nice
#   sbatch savio_nice.slurm
#
#SBATCH --job-name=nice_sh
#SBATCH --account=fc_tfsurrogate
#SBATCH --partition=savio4_htc
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/global/scratch/users/kurtwal98/vardomain/nice/logs/%j.out
#SBATCH --error=/global/scratch/users/kurtwal98/vardomain/nice/logs/%j.err

set -euo pipefail

ROOT="${ROOT:-/global/scratch/users/kurtwal98/vardomain/nice}"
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

python - <<PY
import inspect, os, sys
sys.path.insert(0, os.environ["SEISKIT_ROOT"])
from seiskit.config import AnalysisConfig
if "xi_soil_base" not in inspect.signature(AnalysisConfig.__init__).parameters:
    raise SystemExit("seiskit rejects xi_soil_base; refusing the home copy")
print("seiskit", os.environ["SEISKIT_ROOT"], flush=True)
print("threads", os.environ["OMP_NUM_THREADS"], "solver", os.environ["BASIN_SOLVER"], flush=True)
PY

cd "${ROOT}"
python -u savio_nice.py --grid "${ROOT}/nice_vs.npz" --out-dir "${ROOT}"
if grep -q "Falling back to UmfPack" "${ROOT}/logs/${SLURM_JOB_ID}.out" 2>/dev/null; then
  echo "UmfPack fallback is not allowed" >&2
  exit 1
fi
