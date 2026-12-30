#!/usr/bin/env bash
# Run selected cases in independent processes, retaining all failed endpoints.
set -u
cd "$(dirname "$0")/.." || exit 2
export PATH="$PWD/.conda/bin:$PATH" PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=$1
shift
mkdir -p "$root" || exit 2
src=output/me231a_1213/u1/source/placement/target_0001
flat=output/me231a_1213/frozen/simulation_plan.json
tilt=output/me231a_1213/comparison/tilt_plan/simulation_plan.json
common=(--simplified --me231a --v3 --pinky-deg 0 --grip-weight 0.002 --finger-end-factor 0.1 --mpc --mpc-mode load_adaptive)
status=0
for name in "$@"; do
    row=${name%_*}
    case $name in
        B[0-4]) args=(--use-plan "$tilt" --mass-kg 0.4 --tilt)
                if [[ $row == B0 ]]; then args+=(--lock-rp); fi ;;
        A[0-3]_[68]00) args=(--use-plan "$flat" --mass-kg "0.${name:3:1}") ;;
        *) exit 2 ;;
    esac
    if [[ -e "$root/$name" ]]; then echo "Output exists $name"; exit 2; fi
    python script/validate_release_aware_simulation.py "$src" "$root/$name" "${common[@]}" --v4-row "$row" "${args[@]}" >"$root/$name.log" 2>&1
    result=$?
    echo "$name $result"
    tail -5 "$root/$name.log"
    if [[ ! -f "$root/$name/replay.json" ]]; then status=2
    elif ((result && status==0)); then status=1; fi
done
exit "$status"
