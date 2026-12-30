#!/usr/bin/env bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
if [[ -f "$here/tools/trial_atog.py" ]]; then here="$here/tools"; fi
cd "${ADA_REPO:-/home/hao-fang/hugs-workspace/ada-grasp-ctrl}"
export PATH="$PWD/.conda/bin:$PATH" PYTHONPATH="$here:$PWD/src:$PWD/script:$PWD/tests"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl
default_root="$PWD/output/adaptive_mpc_atog/20261221_125057"
if [[ -f "$here/../manifest.json" ]]; then default_root="$(cd "$here/.." && pwd)"; fi
export ATOG_ROOT="${ATOG_ROOT:-$default_root}"
old="$PWD/output/adaptive_force_cost_abc/20261221_111530"
session="atog_${ATOG_ROOT##*/}"
action="$1"
shift
case "$action" in
 one) export ATOG_ROOT="${4:-$PWD/output/adaptive_mpc_atog/single_$(date +%Y%m%d_%H%M%S)}"; echo "$ATOG_ROOT"; exec python "$here/trial_atog.py" "$1" "$2" "$3" ;;
 all) export ATOG_ROOT="${1:-$PWD/output/adaptive_mpc_atog/$(date +%Y%m%d_%H%M%S)}"; echo "$ATOG_ROOT"; python "$here/batch.py" init; python "$here/fixed.py"; python "$here/batch.py" pilot || test "$?" = 1; python "$here/batch.py" second || test "$?" = 1; exec python "$here/batch.py" resume ;;
 resume) exec python "$here/batch.py" resume ;;
 tests) exec python -m unittest test_atog test_me231a_v5 test_load_adaptive test_me231a_v4 test_adaptive_squeeze_contact test_mpc_contact_completion test_contact_frame test_dual_mpc_core_isolation test_dual_mpc_scheduled test_dual_mpc_integration -v ;;
 start|old)
   if ss -Hltn 'sport = :8089' | grep -q .; then echo '8089 busy'; exit 2; fi
   if [[ "$action" == old ]]; then exec tmux new-session -d -s abc_111530 "bash '$old/run.sh' viewer 8089 >>'$ATOG_ROOT/old_viewer.log' 2>&1"; fi
   exec tmux new-session -d -s "$session" "ATOG_ROOT='$ATOG_ROOT' bash '$here/reproduce.sh' viewer 8089 >>'$ATOG_ROOT/viewer.log' 2>&1" ;;
 stop) pane="$(tmux list-panes -t "=$session" -F '#{pane_id} #{pane_start_command}' | grep -F "reproduce.sh" | grep -F "viewer 8089" | cut -d" " -f1)"; test -n "$pane"; exec tmux send-keys -t "$pane" C-c ;;
 fixed|viewer|wire|capture|analyze|figures|package|audit|diagnose|supplement|examples) exec python "$here/$action.py" "$@" ;;
 *) exit 2 ;;
esac
