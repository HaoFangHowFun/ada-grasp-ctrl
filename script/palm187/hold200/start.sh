#!/usr/bin/env bash
set -eu
cd "$(dirname "$(realpath "$0")")/../../.."
mkdir -p output/palm187_hold200_01/{logs,cases,pending,analysis}
tmux new-session -d -s hold200_01 -c "$PWD" 'bash script/decay.sh hold200/batch >>output/palm187_hold200_01/logs/run.log 2>&1; echo $? >>output/palm187_hold200_01/logs/exit.log'
