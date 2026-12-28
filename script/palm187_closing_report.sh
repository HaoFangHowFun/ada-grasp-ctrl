#!/usr/bin/env bash
# Rebuild the closing-speed analysis from the published matrix without simulation.
set -eu
cd "$(dirname "$(realpath "$0")")/.."
export PYTHONPATH="$PWD/src:$PWD/script" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
for task in closing_metrics closing_report closing_charts; do
    "${PYTHON_BIN:-.conda/bin/python}" -u "script/palm187/$task.py"
done
