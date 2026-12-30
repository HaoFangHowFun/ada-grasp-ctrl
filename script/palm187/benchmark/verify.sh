#!/usr/bin/env bash
# Recompute only derived artifacts and compare against the delivered tables.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../../.."
export PALM187_ANALYSIS_DIR="$(mktemp -d)"
echo "$PALM187_ANALYSIS_DIR"
for name in extract stats extra package graphs report;do
  bash script/palm187/benchmark/run.sh "$name"
done
for original in output/five_benchmark_01/analysis/{*.csv,*.png,report.md,notion.txt};do
  cmp "$original" "$PALM187_ANALYSIS_DIR/$(basename "$original")"
done
echo 'verified'
