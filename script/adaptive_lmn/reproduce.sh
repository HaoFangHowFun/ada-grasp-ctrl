#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
if [[ -f "$here/tools/trial.py" ]]; then here="$here/tools"; fi
cd "${ADA_REPO:-/home/hao-fang/hugs-workspace/ada-grasp-ctrl}"
export PATH="$PWD/.conda/bin:$PATH" PYTHONPATH="$here:$PWD/src:$PWD/script:$PWD/tests"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl PYTHONDONTWRITEBYTECODE=1
export LMN_ROOT="${LMN_ROOT:-$PWD/output/adaptive_mpc_lmn/20261221_172943}"
old="$PWD/output/adaptive_mpc_htok/20261221_160000/reproduce.sh"
name="lmn_${LMN_ROOT##*/}"
action="$1"
shift
case "$action" in
  start)
    if ss -Hltn 'sport = :8089' | grep -q .; then echo "8089 busy"; exit 2; fi
    tmux new-session -d -s "$name" "export LMN_ROOT='$LMN_ROOT'; exec bash '$here/reproduce.sh' viewer 8089 >>'$LMN_ROOT/viewer.log' 2>&1"
    for i in {1..100}; do if grep -q 'LISTEN' < <(ss -Hltn 'sport = :8089'); then exit 0; fi; sleep .2; done
    exit 2 ;;
  stop)
    pane="$(tmux list-panes -t "=$name" -F '#{pane_id} #{pane_start_command}' | grep -F "reproduce.sh' viewer 8089" | cut -d' ' -f1)"
    test -n "$pane"
    tmux send-keys -t "$pane" C-c
    for i in {1..50}; do if ! tmux has-session -t "=$name" 2>/dev/null && ! ss -Hltn 'sport = :8089' | grep -q .; then exit 0; fi; sleep .2; done
    exit 1 ;;
  old) exec bash "$old" start ;;
  stop-old) exec bash "$old" stop ;;
  one)
    export LMN_ROOT="$PWD/output/adaptive_mpc_lmn/single_$(date +%Y%m%d_%H%M%S)"
    echo "$LMN_ROOT"
    exec python "$here/trial.py" "$@" ;;
  all)
    export LMN_ROOT="${1:-$PWD/output/adaptive_mpc_lmn/$(date +%Y%m%d_%H%M%S)}"
    echo "$LMN_ROOT"
    mkdir "$LMN_ROOT"
    python "$here/test_timing.py" -v
    python "$here/batch.py" init
    python "$here/check.py"
    python "$here/batch.py" pilot
    python "$here/boundary.py"
    python "$here/verify.py"
    python "$here/batch.py" resume || test "$?" = 1
    for cmd in boundary verify audit analyze transfer figures; do python "$here/$cmd.py"; done
    exec python "$here/batch.py" resume ;;
  resume) exec python "$here/batch.py" resume ;;
  tests) python "$here/test_timing.py" -v; exec python "$here/check.py" ;;
  viewer|capture|boundary|verify|audit|analyze|transfer|figures) exec python "$here/$action.py" "$@" ;;
  *) exit 2 ;;
esac
