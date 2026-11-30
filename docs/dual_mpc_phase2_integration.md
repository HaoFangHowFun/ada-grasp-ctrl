# Phase 2: single-arm MPC in the existing execution paths

Base HEAD: `55e157263c95c564d32af044b0c07c849ce99ac5` (Phase 1). Phase 2 is uncommitted.
The two pre-existing untracked task documents were preserved. No robot commands,
ROS launches, calibration/robot asset changes, dependency installations or physical hardware
validation were performed.

## Execution boundary

`pipeline/mpc_episode.py` constructs **isolated** `dual_mpc.Controller` and
`dual_mpc.make_runner` with actual side-specific CRX/Sharpa metadata and reduced
FK/Jacobians. The mathematical core and its configuration are unchanged. Selection,
mode ranking and nominal planning precede controller dispatch.

- Right/left two, three and full use one 28-DoF episode. Mirrored source labels still
  dispatch using the actual selected side. Disabled MPC and bimanual selections
  retain nominal execution; requested/effective state is displayed and recorded.
- Normally start at Grasp after Pregrasp. A nonzero `selected_offset_mm` in existing
  planning reports starts at the Pregrasp connector. References are sampled at
  0.1 s; the Squeeze sample count and native force ramp remain unchanged. No reset
  occurs between Grasp and Squeeze. Native force completion and step budget apply.
- `SimulationExecutor` remains the sole physics/target owner. Real
  `MuJoCoContactAdapter` contacts drive the episode at 10 Hz on simulation time,
  including non-realtime execution. The configured 25 Hz references and 0.004 s
  physics steps remain unchanged. No ROS imports are needed.
- Hardware retains Shared Executor's one combined arm publisher and existing hand
  publishers. `ros_execution/mpc_adapter.py` uses the existing IPC boundary with
  `dual_mpc/worker.py`; model/solver imports and handoff validation run outside the
  100 Hz publisher loop. Native proposals are interpolated over 100 ms and passed
  through existing speed/acceleration/step, joint, tracking and freshness guards.
  Missed/failed solves abort under the existing policy. Carry checking uses existing
  per-edge validation deadlines; cancellation stops the owned worker.
- Hardware sensing reuses LiveFeed and the tactile estimator with explicit side
  names/topics/flange/body frames. Healthy no-contact and unavailable sensing remain
  distinct. Force convention is unchanged: simulation supplies canonical contact
  wrenches; tactile supplies the established point-contact estimates from aggregate
  measured force, with zero assumed local moment. Neither is a display-only signal.

Default `Enable MPC` is OFF; `Target Normal Force [N]` resolves to 15 N from the
isolated config. `mpc.overrides` uses the existing Hydra keys; explicit
`task.control.final_sum_force` wins over the hand default. Config/UI
`target_normal_force` is passed explicitly as that task field. Existing validation
applies, without mode presets or a new force ceiling. Controls freeze at Execute and
unlock on reset. Hardware settings are stored separately with the reviewed packet's
file SHA256; the nominal packet is not rewritten. Hardware grasp-only uses the
8089 Execute button instead of the terminal Enter gate.

## Temporary carry handoff

The final accepted MPC reference and measured joints are recorded. A runtime copy
connects from the last command to the first nominal carry waypoint and retains the
MPC finger target through Lift/Transport/Place/Settle. Release starts from that held
configuration; subsequent release/retreat endpoints remain nominal. Existing timing
helpers extend only changed segments when necessary. Stationary dwell and unchanged
nominal timing are preserved. Nominal arm waypoints and attachment are retained.

`pipeline/mpc_handoff.py` reuses static reference checks for simulation/grasp-only
and existing packet-bound placement geometry/transition policies for hardware
placement. It checks measured and commanded passive geometry, retaining the nominal
attachment and applicable clearance/contact policies. There is no carry search,
attachment update, fallback, return-to-Squeeze or reopen/regrasp step. Failure stops
execution under the existing exception/guard path. Runtime stages/checks are logged;
the nominal preview is explicitly not a certification of MPC-achieved geometry.

**Approved scope limitation:** single-arm MPC with the optional simulation
`--placement-planner rrt_connect` is rejected before execution. That existing
simulation path has only a prefix and requires online carry replanning/attachment
updates. The user approved deferring this combination. Default fully planned
simulation, hardware nominal placement, disabled MPC, and bimanual nominal RRT
remain available.

## Entry commands

From the repository root, using fresh output directories:

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH .conda/bin/python script/run_dual_grasp_pipeline.py \
  --environment simulation --placement-aware --placement-execute \
  --selector hierarchical --arms right --grasp-model native_multimode \
  --output-root output/simulation/phase2_user_run
```

At `http://localhost:8089`: Confirm Scene, run UOP-Net if desired, select and confirm
the placement target, review, enable MPC and choose force, then Execute
Grasp-to-Place. Reset retains the server. For grasp-only omit both placement flags;
use `--arms left` or `--arms auto` as desired. Selection is never forced by MPC.

**User-operated hardware only; these commands were not run:**

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH ROS_DOMAIN_ID=87 \
  .conda/bin/python script/run_dual_grasp_pipeline.py \
  --environment hardware --ros-domain-id 87 \
  --selector hierarchical --grasp-model native_multimode \
  --placement-aware --placement-execute \
  --output-root output/hardware/phase2_user_run
```

Use the operator's existing camera/network/config options where needed. The existing
hardware 8089 target review/Execute workflow applies. Omit placement flags for
hardware grasp-only. No hardware success, latency guarantee or physical clearance
certification is claimed.

## Actual physical MuJoCo evidence

Fresh run: `output/simulation/phase2_mpc_20261130_b/`. The temporary driver
`/tmp/phase2_physics_smoke.py` reused `script/smoke_placement_aware.py`'s actual CLI and
Viser WebSocket flow, chose right arm/P00, set destination X +0.02 m, enabled MPC at
15 N, executed and reset. A bootstrap rejected `rclpy`/`rospy` imports. Actual HUGS,
UOP-Net, MuJoCo dynamics and contact forces were used. Reproduce the interactive
procedure with the command above; automated invocation was:

```bash
PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl .conda/bin/python \
  /tmp/phase2_physics_smoke.py --placement-execute \
  --output-root output/simulation/phase2_mpc_20261130_b
```

Choose a new directory for reruns. Evidence: `smoke_report.json`, `invocation.json`,
`cli.log`, and `session/attempt_0001/placement/target_0002/` containing
`simulation_plan.json`, `mpc_episode.json`, `physics.jsonl`, `execution_report.json`.
The smoke report captured completion before Reset; resetting intentionally updates
the executor's final status to canceled without erasing completed stage events.

- Selected `right_full`, candidate `right:right_full:c0275`; native MPC starts after
  Pregrasp at 14.04 s and completes at 19.24 s. 52 commands plus the completion
  observation; path length 44, native budget 88. Completion force 15.0962 N,
  9 genuine contacts, no solver degradation. Maximum solve-time spacing error
  from 0.1 s was below `3.4e-14` s on the physics clock.
- Completed Lift, Reorient, Transport, Place, Settle, Release 1/2, Retreat Lift and
  Retreat; final scheduled stage ended at 42.96 s. Nine runtime stage checks passed.
- Object peak lift approximately 0.1421 m. Contact retained throughout
  Lift/Reorient/Transport/Place/Settle. Object returned to the support surface during
  Place; Release 2 removed grasp contact and Retreat completed. Final object speed
  approximately 0.00111 m/s. No MuJoCo numerical warning or executor abort.
- Placement was approximate: source mesh-origin XY about `(0.450, -0.450)` m;
  final about `(0.4526, -0.4571)` m despite the requested +0.02 m target translation.
  Some post-release incidental contact occurred in Retreat (about 19% of recorded
  samples). No contact/accuracy gate was relaxed. Existing 0.15 m lift/preplace
  settings, contact profile and gravity were unchanged.
- Earlier run `phase2_mpc_20261130_a` also completed, but used the initial overlong
  carry/dwell timing; it is not the final timing evidence. Only the right full mode
  had full physical execution; the other five modes have interface/core coverage.

## Verification

Verification results are recorded below after the final checks. Commands use
`PYTHONPATH=src` (or `src:tests`) and `MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl` with
`.conda/bin/python`. Ruff is the installed executable at
`/home/hao-fang/.cache/uv/archive-v0/ybMZaBS9Gm8eIiW3/bin/ruff`.

- Broad affected tests: **72 tests; 67 passed / 5 skipped**. Command:
  `.conda/bin/python -m unittest test_dual_mpc_integration test_dual_mpc_core_isolation
  test_mpc_native_integration test_mpc_linear_stream test_mpc_tactile_compatibility
  test_unified_publisher test_dual_tactile_execution test_dual_mujoco_simulation -v`
  with `PYTHONPATH=src:tests`. Log: `/tmp/phase2_final_affected.log`. Includes real
  left/right worker initialization and missing-sensing rejection, six real-model
  episode mappings, unchanged Squeeze references, zero/offset dispatch, force
  precedence/freeze/reset, continuous carry/release, publisher ownership/cadence,
  failures/deadlines and the approved RRT limit. Fixtures are explicitly synthetic.
  The final publisher test was also rerun with a nonzero left offset and zero right
  offset: both completed; the left connector was not followed by duplicate nominal
  Grasp/Squeeze playback.
- Final handoff/timing/publisher checks after preserving whole-path Retreat
  separation: **25 passed** (`test_dual_mpc_integration test_timed_trajectory
  test_unified_publisher`). Log: `/tmp/phase2_handoff_final.log`. The added regression
  accepts monotonically separating contact across the first waypoint and rejects
  later recontact; carry contact allowances remain fixed.
- Full suite before that final Retreat-only regression: **858 tests; 766 passed,
  90 skipped, 2 failed**, from
  `PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl .conda/bin/python -m unittest discover -s tests -v`.
  Log: `/tmp/phase2_full_final.log`. Both failures were already reported in Phase 1:
  `test_hardware_placement_integration.HardwarePlacementIntegrationTests.test_one_viewer_target_planning_packet_preview_and_readonly_execution_gate`
  (NO_FEASIBLE_GRASP instead of PREVIEW_READY), and
  `test_nominal_hardware_placement.CompiledNominalTests.test_real_calibrated_model_selection_and_complete_plan_without_physics`
  (selected candidate is None). They were not changed or bypassed.
- Canonical `ruff check src tests script` and `python -m compileall -q src tests` pass.
  Formatting check retains eight pre-existing unrelated format failures; changed
  Python files are formatted. `git diff --check` passes.
- Required quick gate was attempted with a unique empty output root:
  `PYTHONPATH=src PYTHON_BIN=.conda/bin/python
  ADA_GRASP_CTRL_RELEASE_GATE_ROOT=/tmp/ada-grasp-phase2-release-20261130
  bash script/run_release_gate.sh quick`. Fixture audit passed. Shadow produced all
  100 records, zero execution errors, but **failed** expected classification matching:
  68 success / 4 failure / 21 invalid / 7 degraded versus expected
  66 / 4 / 21 / 9. Three identities differ: `core_mug_73b8…` failure→success,
  `ddg_gd_tape_poisson_000` degraded→success, `sem_Pizza_99dad…` degraded→failure.
  Full paths are in `/tmp/phase2_quick_difference.json`; log is
  `/tmp/phase2_release_gate.log`. Allegro/LEAP were not reached. No golden was changed;
  the classification drift remains unresolved. Original scientific core/config files
  have no Phase 2 changes, but this is not evidence of a passing release gate.

## Changed source ownership and remaining work

New: `pipeline/{mpc_episode,mpc_handoff,mpc_ui}.py`, `dual_mpc/worker.py`,
`ros_execution/mpc_adapter.py`, `tests/test_dual_mpc_integration.py`, this handoff.
Modified: `pipeline/{simulation_executor,simulation_ui,hardware_placement_ui,
dual_viewer,dual_runner}.py`; `ros_execution/{shared_executor,shared_stream,
start_alignment}.py`; `contact/compatibility.py`; `mpc/{ipc,live_execution}.py`;
`tests/{dual_selector_fixtures,test_unified_publisher}.py`.

The original research controller/optimizer/config and Phase 1 mathematical core are
unchanged. Legacy IPC/LiveFeed defaults remain right-side compatible. Future work is
physical user validation, broader physical mode coverage, the deferred online-RRT
simulation combination, and later placement/coupled-bimanual MPC. None is implemented
or claimed here. The temporary nominal carry geometry mismatch remains explicit.
