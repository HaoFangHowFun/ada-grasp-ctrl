#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../../.."
export PYTHONPATH="$PWD/src:$PWD/script:$PWD/script/palm187" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl MPLBACKEND=Agg PYTHONHASHSEED=4 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/ada_five_mpl
exec ../ada-grasp-ctrl/.conda/bin/python -u "script/palm187/benchmark/$1.py" "${@:2}"
