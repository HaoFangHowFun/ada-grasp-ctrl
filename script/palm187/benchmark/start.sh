#!/usr/bin/env bash
set -eu
cd "$(dirname "$(realpath "$0")")/../../.."
mkdir -p output/five_benchmark_01/{logs,cases,pending,analysis}
tmux new-session -d -s palm187_five -c "$PWD" 'bash script/palm187/benchmark/run.sh batch >> output/five_benchmark_01/logs/batch.log 2>&1; echo $? >> output/five_benchmark_01/logs/exit'
