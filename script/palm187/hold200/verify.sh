#!/usr/bin/env bash
# Verify reproducibility of analysis from archived logs in an empty staging tree.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/../../.."
root="$PWD/output/palm187_hold200_01"
tmp=$(mktemp -d)
work="$tmp/tree"
stage="$work/output/palm187_hold200_01"
mkdir -p "$work/script/palm187" "$stage/analysis"
ln -s "$PWD/../palm187_overgrip" "$tmp/palm187_overgrip"
ln -s "$PWD/../ada-grasp-ctrl" "$tmp/ada-grasp-ctrl"
ln -s "$PWD/src" "$work/src"
ln -s "$root/verified.json" "$stage/verified.json"
cp script/decay.sh "$work/script/"
cp -r script/palm187/hold200 "$work/script/palm187/"
cd "$work"
for script in reduce200 offline metrics checks plots; do
  bash script/decay.sh "hold200/$script"
done
for original in "$root"/analysis/*.{csv,png}; do
  cmp "$original" "$stage/analysis/$(basename "$original")"
done
echo "Verified analysis tables and plots in $stage"
