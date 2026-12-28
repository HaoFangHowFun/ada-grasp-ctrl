#!/usr/bin/env bash
set -eu
cd "$(dirname "$(realpath "$0")")/.."
export PYTHONPATH="$PWD/src:$PWD/script" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl MPLBACKEND=Agg PYTHONHASHSEED=4 PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON_BIN:-.conda/bin/python}" -u script/palm187/position_speed.py "$@"
