#!/usr/bin/env bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
if [[ -f "$here/tools/trial.py" ]]; then here="$here/tools"; fi
cd "${ADA_REPO:-/home/hao-fang/hugs-workspace/ada-grasp-ctrl}"
export PATH="$PWD/.conda/bin:$PATH" PYTHONPATH="$here:$PWD/src:$PWD/script:$PWD/tests"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl
export HTOK_ROOT="${HTOK_ROOT:-$PWD/output/adaptive_mpc_htok/20261221_160000}"
diag="$PWD/output/adaptive_contact_diagnosis/E_c0249_800_20261221_142239"
base="$PWD/output/adaptive_mpc_atog/20261221_125057"
session="htok_${HTOK_ROOT##*/}"
if [[ -f "$HTOK_ROOT/tools/trial.py" && ! -f "$here/../manifest.json" && "$1" != "all" ]]; then
  here="$HTOK_ROOT/tools"
  export PYTHONPATH="$here:$PWD/src:$PWD/script:$PWD/tests"
fi
action="$1"
shift
case "$action" in
  one)
    export HTOK_ROOT="${4:-$PWD/output/adaptive_mpc_htok/single_$(date +%Y%m%d_%H%M%S)}"
    echo "$HTOK_ROOT"
    exec python "$here/trial.py" "$1" "$2" "$3" ;;
  all)
    export HTOK_ROOT="${1:-$PWD/output/adaptive_mpc_htok/$(date +%Y%m%d_%H%M%S)}"
    echo "$HTOK_ROOT"
    mkdir "$HTOK_ROOT"
    python "$here/batch.py" init
    python "$here/check.py"
    for wave in pilot second hij resume; do
      python "$here/batch.py" "$wave" || test "$?" = 1
      python "$here/boundary.py"
    done
    python "$here/analyze.py"
    python "$here/wall_check.py"
    python "$here/audit.py"
    python "$here/supplement.py"
    python "$here/figures.py"
    exec python "$here/batch.py" resume ;;
  resume) exec python "$here/batch.py" resume ;;
  start)
    if ss -Hltn 'sport = :8089' | grep -q .; then echo "8089 busy"; exit 2; fi
    exec tmux new-session -d -s "$session" "export HTOK_ROOT='$HTOK_ROOT'; exec bash '$here/reproduce.sh' viewer 8089 >>'$HTOK_ROOT/viewer.log' 2>&1" ;;
  stop)
    pane="$(tmux list-panes -t "=$session" -F '#{pane_id} #{pane_start_command}' | grep -F "reproduce.sh' viewer 8089" | cut -d' ' -f1)"
    test -n "$pane"
    tmux send-keys -t "$pane" C-c
    for i in {1..30}; do if ! tmux has-session -t "=$session" 2>/dev/null && ! ss -Hltn 'sport = :8089' | grep -q .; then exit 0; fi; sleep .2; done
    exit 1 ;;
  old) exec bash "$diag/view.sh" start 8089 ;;
  atog) export ATOG_ROOT="$base"; exec bash "$base/tools/reproduce.sh" start ;;
  single)
    if ss -Hltn 'sport = :18089' | grep -q .; then echo "18089 busy"; exit 2; fi
    exec tmux new-session -d -s htok_single_18089 "exec bash '$diag/view.sh' serve 18089 >>'$HTOK_ROOT/single18089.log' 2>&1" ;;
  stop-single)
    pane="$(tmux list-panes -t =htok_single_18089 -F '#{pane_id} #{pane_start_command}' | grep -F "$diag/view.sh' serve 18089" | cut -d' ' -f1)"
    test -n "$pane"
    exec tmux send-keys -t "$pane" C-c ;;
  tests) exec python -m unittest test_me231a_v5 test_load_adaptive test_me231a_v4 test_adaptive_squeeze_contact test_mpc_contact_completion test_contact_frame test_dual_mpc_core_isolation test_dual_mpc_scheduled test_dual_mpc_integration -v ;;
  check|viewer|capture|analyze|boundary|wall_check|audit|figures|package|evidence|supplement) exec python "$here/$action.py" "$@" ;;
  *) exit 2 ;;
esac
