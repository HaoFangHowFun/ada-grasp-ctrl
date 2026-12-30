#!/usr/bin/env bash
# Freeze the checked plan once. Each command uses a fresh process and a new directory.
set -eu
cd "$(dirname "$0")/.."
export PATH="$PWD/.conda/bin:$PATH" PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl
root=${1:?Specify a fresh output directory}
shift
plan="$root/plan/simulation_plan.json"
mkdir -p "$root/plan"
if [[ ! -e $plan ]]; then cp output/me231a_v4/compare10_20261213_152303/B1/simulation_plan.json "$plan"; fi
echo "47d4647370e00985bc488f59ef0935bac59583490851806e7f18953f480fb425  $plan" | sha256sum --check || exit 2
if (( $# == 0 )); then set -- R H10 P C N3 N10 H3 L; fi
status=0
for row in "$@"; do
    args=(--mpc --mpc-mode load_adaptive --v3 --grip-weight 0.002 --finger-end-factor 0.1)
    case "$row" in
      R) args+=(--v4-row B1);;
      P) args=();;
      C) args=(--mpc --mpc-mode coorgrasp);;
      H10|H3|L|N10|N3) args+=(--v6-row "$row");;
      *) exit 2;;
    esac
    if [[ -e "$root/$row" || -e "$root/$row.log" ]]; then echo "Output exists $row"; exit 2; fi
    cmd=(python script/validate_release_aware_simulation.py output/me231a_1213/u1/source/placement/target_0001 "$root/$row" --simplified --me231a --pinky-deg 0 --mass-kg 0.4 --tilt --tilt-deg 10 --use-plan "$plan" "${args[@]}")
    printf '%q ' "${cmd[@]}" > "$root/$row.cmd"
    result=0
    "${cmd[@]}" >"$root/$row.log" 2>&1 || result=$?
    echo "$row $result"
    tail -5 "$root/$row.log"
    if [[ ! -f "$root/$row/replay.json" ]]; then status=2
    elif ((result && status==0)); then status=1; fi
done
exit "$status"
