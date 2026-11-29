#!/bin/bash
# Treasure Island, x = -1000 m to 1000 m, 15 s, Mumps.
#
# The interior is 2000 x 150. Pads make the OpenSees mesh 3000 x 150.
# UmfPack on this wheel is umfpack_di and dies in numeric factorization
# on a mesh of this width. Mumps factored a 3000 x 250 mesh at about 6 GB.
# One factorization cannot be split across jobs. The cores below are OpenMP
# threads inside that one process. Do not set BASIN_SOLVER=UmfPack.
#
#   cd /global/scratch/users/kurtwal98/vardomain/ti
#   sbatch savio_ti.slurm
#
#SBATCH --job-name=ti_sh
#SBATCH --account=fc_tfsurrogate
#SBATCH --partition=savio4_htc
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/global/scratch/users/kurtwal98/vardomain/ti/logs/%j.out
#SBATCH --error=/global/scratch/users/kurtwal98/vardomain/ti/logs/%j.err

set -euo pipefail

ROOT="${ROOT:-/global/scratch/users/kurtwal98/vardomain/ti}"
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
python -u savio_ti.py --grid "${ROOT}/ti_center_vs.npz" --out-dir "${ROOT}"
if grep -q "Falling back to UmfPack" "${ROOT}/logs/${SLURM_JOB_ID}.out" 2>/dev/null; then
  echo "UmfPack fallback is not allowed" >&2
  exit 1
fi
