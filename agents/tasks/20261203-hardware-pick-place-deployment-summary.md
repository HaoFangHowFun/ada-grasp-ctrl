# Hardware pick-and-place deployment · 2026-12-03

Started on clean `main` at `443e9ec453ea08e8aed1c742110697a6f6a80da7`. Changes are in the working tree. The application entry is `script/run_dual_grasp_pipeline.py` and the operator interface is <http://localhost:8089>.

| Workflow | Code and offline verification | Real robot |
| --- | --- | --- |
| Full left / right, nominal | Replanned recorded left-three and right-full hardware selections with calibrated geometry. Shared timing and fake hardware publication cover both sides. | Physically untested in this work |
| Full left / right, MPC | Two, three and full on each side. Verified effective side and mode, editable **15 N total normal force**, fake hardware publication through release and retreat, separate native episode/worker tests and missing-sensing failure. | Force, retention and placement untested |
| Simplified left / right, nominal | Replanned both recorded selections. Tested measured start, active-only search, passive geometry, invalidation and retry. | Manual positioning and physical result untested |
| Simplified both, nominal | Replanned a recorded paired selection. Replayed recorded candidates through the real selector, Viser confirmation, state refresh, export and packet review. Shared fake publishers exercised both releases and the final hold. | Manual positioning and physical result untested |

## Operator commands

Start with the existing calibrated dual-arm deployment. The following are command templates for the operator. They were checked against this checkout and the installed launch/config files. No ROS bring-up or live motion was run by the agent. If the stack already runs with these settings, use that instance. The documented writable launch enables the hand motors.

In the ROS terminal, export hand mounts from the same master calibration used by the pipeline, then launch the established two-arm stack with the stationary D415. Both CRX arms and both Sharpa hands supply joint feedback, including in single-arm runs. The installed MIT profile enables the ten tactile streams used by the force overlay and single-hand MPC. The ratios below come from the existing hardware deployment guide.

```bash
cd /home/hao-fang/hugs-workspace/ada-grasp-ctrl
mounts="$PWD/output/calibration/ros_mounts_$(date +%Y%m%d_%H%M%S)/hand_mounts.yaml"
PYTHONPATH="$PWD/src" .conda/bin/python -m ada_grasp_ctrl.calibration --output "$mounts"

source /opt/ros/jazzy/setup.bash
source /home/hao-fang/ws_fanuc/install/setup.bash
export ROS_DOMAIN_ID=87
export PYTHONPATH="/opt/sharpa-wave-sdk/python${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="/opt/sharpa-wave-sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ros2 launch bimanual_manipulation bimanual_system.launch.py \
  hand_mounts:="$mounts" crx_mock:=false sharpa_backend:=sharpa_sdk \
  sharpa_config:=/home/hao-fang/ws_fanuc/install/dual_sharpa_wave/share/dual_sharpa_wave/config/dual_sharpa_mit.yaml \
  mit_kp_ratio:=1.0 mit_kd_ratio:=1.0 method:=quintic input_rate_hz:=100.0 \
  enable_fix_camera:=true enable_wrist_camera:=false \
  camera_config:="$PWD/src/ada_grasp_ctrl/config/experiments/fixed_camera_driver.yaml" \
  rviz:=true viewer:=true
```

In a separate Bash terminal define the command once, then choose **one** invocation from the examples. Each invocation needs its own output directory and a free 8089. The native checkpoint and training config are those in `dual_grasp_pipeline.yaml`. UOP-Net uses the adjacent `../uop-net/.venv/bin/python` installation. The application uses the existing D415 ROI/cluster capture. The wrist D405 cameras and `--multi-camera` are optional. The launch and calibration details are in [the dual live deployment guide](../../docs/dual-live-grasp-pipeline.md).

```bash
cd /home/hao-fang/hugs-workspace/ada-grasp-ctrl
pick_place() {
  local run_name="$1"
  shift
  .conda/bin/python script/run_dual_grasp_pipeline.py \
    --environment hardware --ros-domain-id 87 --selector hierarchical \
    --grasp-model native_multimode --placement-aware --placement-execute --tactile \
    --output-root "output/hardware/${run_name}_$(date +%Y%m%d_%H%M%S)" "$@"
}
```

| Selection | Command |
| --- | --- |
| Full, guarantee left | `pick_place full_left --arms left` |
| Full, guarantee right | `pick_place full_right --arms right` |
| Full, automatic including paired candidates | `pick_place full_auto --arms auto` |
| Simplified, guarantee paired | `pick_place simplified_both --arms auto --grasp-mode both_only --simplified` |
| Simplified, guarantee left | `pick_place simplified_left --arms left --simplified` |
| Simplified, guarantee right | `pick_place simplified_right --arms right --simplified` |

For **full nominal**, leave **Enable MPC** off. For **full single-arm MPC**, force the desired arm, select **Enable MPC**, and check the displayed side/mode and **Target Normal Force [N]**. The default resolves to `final_sum_force = 15.0` for the whole hand. An edit overrides that same setting for the reviewed execution. Inspect `shared_executor/run_report.json → mpc` for requested/active, side, effective mode, target and runtime status. A paired full selection retains nominal dispatch. Simplified disables the MPC controls and rejects a configured MPC request.

In 8089, select a placement face or original orientation, set destination XY, and confirm. Full review shows hand preshape → Approach → Pregrasp → Grasp → Squeeze → Lift → Reorient (when a direction change is requested) → Transport → Place → Settle → Release 1 → Release 2 → Retreat. Review the trajectory, then use **Execute Grasp-to-Place**. The nominal hardware path checks release geometry before review. Full MPC reuses the worker's measured-feedback release validation and runtime retreat handoff.

For a simplified experiment:

1. Confirm the target. Wait for **Awaiting Manual Positioning**. Playback begins at the selected Pregrasp and shows the planned manipulation. Execute is disabled.
2. Use the established manual operation mode to move the active CRX arm(s) near that Pregrasp. Keep the object and destination fixed. Return to the established automatic-control mode.
3. Choose **Update Robot State & Plan**. The app samples both arms and hands, checks preshape, and checks the connector to the saved active joint targets. If a direct connection fails it searches 6 or 12 arm joints using the existing RRT-Connect and checks the finger transition. If it cannot connect, reposition and refresh again.
4. Review the updated trajectory and use **Execute Grasp-to-Place**. The packet starts at the fresh measurement and contains hand preshape → Short Approach → Pregrasp → Grasp → Squeeze → Lift → Reorient → Transport → Place → Settle → Release 1 → Release 2 → two-second observation. Moving again beyond the existing start tolerances requires another refresh. If the object or target moved, start a fresh capture and selection. Editing XY only reuses the captured object.
5. Keep the controller stack running for final observation. The last reference throughout observation is exactly the Release 2 endpoint. On success the executor closes its own publishing nodes. The CRX interpolator holds its last target. The Sharpa MIT backend's idle handler retains the session, gains and motor enable while issuing no new target. The position backend has a different timeout contract, so use the MIT profile above. There is no automatic homing or next experiment.

## Implementation and limits

- `pipeline/dual_runner.py` extends hardware CLI validation. `pipeline/nominal_placement.py` branches before generating Approach or Retreat, reuses endpoint/carry/release planning and adds the refreshed connector. Orientation-changing full hardware targets now have an explicit checked carry phase at the lifted position. It uses the observed hull to resolve the required clearance at the target orientation. Identity-orientation full plans keep their existing stage sequence.
- `pipeline/hardware_placement_ui.py` owns both reviews, revision cancellation, fresh snapshots and retry. `pipeline/timed_artifacts.py` binds the initial selection, source geometry and saved plan as well as the refreshed measurement to the executable packet. A refresh invalidates the prior approval before starting the snapshot. The selected active endpoint and downstream active waypoints are immutable. If an inactive arm or hand has moved, its new stationary geometry is recorded and the existing phase collision checks run over the retained single-arm path. A collision requires recapture/replanning.
- `pipeline/mpc_handoff.py` shares the retained-path checker. `pipeline/mpc_episode.py` reports the physical side for mirrored native modes and rejects attempts to enable MPC on simplified placement. The editable 15 N default already existed.
- `ros_execution/trajectory.py` accepts the explicitly marked simplified schedule and a stationary two-second terminal observation. It still reconstructs the timed schedule from its source and model limits. The before-execute and executor-side checks both remain. A small difference within the original startup tolerances can use the original collision-checked bounded alignment. Larger drift fails.
- `ros_execution/shared_executor.py`, `ros_execution/start_alignment.py` and `mpc/ipc.py` address a deployment failure reproduced with the configured ROS interpreter. System Python 3.12 lacks MuJoCo. It now runs the existing geometry validation through the existing isolated Python mailbox when the native planning libraries are unavailable. Geometry is prepared before command publishers are created. This worker has no solver, ROS node or motion interface. The standard in-process validator still works where those libraries are installed.
- `tests/test_manual_hardware_placement.py` covers the new workflow, real RRT search and fake publication. `test_dual_mpc_scheduled.py` and `test_timed_trajectory.py` exercise both hands, all six physical single-hand modes and an orientation-changing MPC hardware packet with fake owners. `test_simplified_pipeline.py` and `test_approach_candidate_retry.py` update the old CLI expectation and UI fixture.
- No real robot execution, live camera capture, live tactile stream or force measurement was performed by the agent. Solver equations, gains, thresholds and driver protections were not changed. No new placement-success or force gate was added. No external repository was edited and the deferred Approach/Retreat recovery branch was not integrated.

## Offline verification

Evidence root: `output/hardware/offline_20261203_deployment/`. Logs and replay scripts are local generated artifacts. From the repository root, the evidence runs used the following environment:

```bash
offline=(env -u LD_LIBRARY_PATH PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ROS_DOMAIN_ID=88
  ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ADA_TACTILE_DDS_TEST=0)
out="$PWD/output/hardware/offline_20261203_deployment"
"${offline[@]}" .conda/bin/python -m unittest discover -s tests -v
"${offline[@]}" .conda/bin/python -m unittest test_manual_hardware_placement test_dual_mpc_scheduled \
  test_dual_mpc_integration test_approach_candidate_retry test_hardware_placement_integration \
  test_simplified_pipeline test_timed_trajectory test_unified_publisher test_start_alignment -v
"${offline[@]}" .conda/bin/python "$out/replay.py"
# viewer_replay.py needs a new viewer_replay output directory on each invocation.
"${offline[@]}" .conda/bin/python "$out/viewer_replay.py"
# Use a fresh empty gate root on reruns.
"${offline[@]}" PYTHON_BIN=.conda/bin/python ADA_GRASP_CTRL_RELEASE_GATE_ROOT="$out/quick" bash script/run_release_gate.sh quick
.conda/bin/python -m compileall -q src tests
ruff check src tests script
git diff --check
```

Baseline discovery used the same command with `PYTHONPATH=src`. It ran **1005 tests: 901 passed, 102 skipped, 2 failed** (`baseline.log`). The calibrated synthetic selection test found no winner. The standalone active-launcher fixture returned 2 because a user process owned 8089. That process was preserved. The delivery checkout ran **1009 tests in 110.777 s: 905 passed, 102 skipped, the same 2 failed** (`delivery_suite.log`). Focused suite: **62 passed, 1 skipped** (`focused_delivery.log`). The 8089-specific test skipped for the same port conflict. Ruff lint, formatting of changed Python files, compileall and diff whitespace checks passed.

| Recorded selection | Full timed plan | Simplified timed plan |
| --- | ---: | ---: |
| `approach_retry_20261129_203821`, left-three | 43.46 s | 38.92 s |
| `three_camera_grasp_20261129_175959`, right-full | 66.38 s | 44.77 s |
| `approach_retry_20261129_202413`, both-full | 77.82 s | 47.07 s |

These are schedule durations. Each row reuses the recorded HUGS selection, recompiles the calibrated geometry, replans and retimes. Simplified refresh uses a synthetic offset of 0.001 rad per active arm joint. See `replay_delivery.log` and the six per-case JSON reports. During development the recorded right-full rotation exposed a 99.44 mm hull clearance against the 100 mm requirement. Resolving the rotated endpoint with the existing clearance calculation fixed that case.

`viewer_replay/offline_review.json` records the real Viser run on 8099, using a recorded capture/candidates and mock snapshots. Confirmation selected `both_full:c0440`. Playback showed Pregrasp with no executable packet. Refresh preserved the candidate, produced a new bound packet and enabled Execute only after rendering. Execute was not used to start motion. `ros_geometry.log` records the system-Python-to-Conda startup check on a recorded left packet, checking measured and commanded passive geometry. The recorded single-camera D415 object passed through `read_observation` and `captured_session` with all 3,602 points retained (`d415_session.log`). The real installed ROS tactile message type was also imported on system Python with mocked subscription creation for five topics per hand.

Fake owners exercised release completion, cancellation, start drift, worker deadlines, rejected sensing, failed connectors and a changed passive scene. The quick scientific gate stopped at Shadow's existing golden mismatch (68 success, 4 failure, 21 invalid initialization, 7 solver degraded, 0 execution errors). All **100/100 individual records** match the previous baseline run; see `quick.log` and `quick_comparison.json`. Allegro and LEAP were not reached by that gate. Prior simulation release penetration and arrival-timeout failures remain documented in the [simplified simulation handoff](20261202-simplified-nominal-pipeline-summary.md). Physical grasp, retention, release and final placement remain operator experiments.

For a live run inspect the top-level `run_report.json`, each target's `planning_attempts.json`, `nominal_plan.json` and, for simplified mode, `manual_state_*/targets.json`. `viewer_state.json` identifies the reviewed packet. `mpc_settings.json` binds the frozen force settings. `shared_executor/run_report.json`, `execution_state.json`, timestamped `events.jsonl`, and the isolated worker log record actual execution or the failure that stopped it.
