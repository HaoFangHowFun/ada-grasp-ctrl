#!/usr/bin/env bash
# Recompute the comparison offline from the verified raw records.
set -eu
cd "$(dirname "$(realpath "$0")")/.."
export PYTHONPATH="$PWD/src:$PWD/script" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
for task in position_records position_compare position_charts position_report; do
    "${PYTHON_BIN:-.conda/bin/python}" -u "script/palm187/$task.py"
done
