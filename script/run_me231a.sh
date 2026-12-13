#!/usr/bin/env bash
# Reuse a reviewed upright mug fixture. Each invocation owns a fresh output root.
set -eu
cd "$(dirname "$0")/.."
export PATH="$PWD/.conda/bin:$PATH" PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
target=$1
plan=$2
output=$3
shift 3
experiment=("$@")
mkdir "$output"
validator=script/validate_release_aware_simulation.py
status=0
run_case() {
    name=$1
    shift
    echo "$name"
    python "$validator" "$target" "$output/$name" --simplified --me231a "${experiment[@]}" "$@" || status=1
}
for mass in 2 4 6 8; do
    for mode in position coorgrasp load_adaptive; do
        flags=()
        if [[ "$mode" != position ]]; then
            flags=(--mpc --mpc-mode "$mode")
        fi
        run_case "${mode}_${mass}00" --use-plan "$plan" --mass-kg "0.$mass" "${flags[@]}"
    done
done
# The v3 matched set contains only the 12 vertical trials.
if [[ " ${experiment[*]} " == *" --v3 "* ]]; then
    exit "$status"
fi
run_case tilt_plan --planning-only --tilt --mpc
if [[ -f "$output/tilt_plan/simulation_plan.json" ]]; then
    for variant in free locked; do
        flags=()
        if [[ "$variant" == locked ]]; then
            flags=(--lock-rp)
        fi
        run_case "tilt_$variant" --use-plan "$output/tilt_plan/simulation_plan.json" --mass-kg 0.4 --mpc --tilt "${flags[@]}"
    done
fi
exit "$status"
