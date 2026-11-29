# Nominal hardware placement: offline implementation and transport blocker

Date: 2026-11-27. Baseline: `cfd43f0`.

Historical offline implementation report. For the subsequent unified timed executor,
connected hardware placement workflow and current live blockers, see
[hardware_placement_integration.md](hardware_placement_integration.md). The CLI blocker
described below applies to the historical baseline, not the integrated schema-2 route.

This is a **partial implementation**, not an enabled hardware grasp-to-place pipeline.
The offline geometry, endpoint-selection adapters, complete nominal planner, trajectory
sampling, and dual tactile display conversion are implemented. Hardware capture/UI
orchestration, execution packet export, and live 8089 integration remain unconnected.
The existing hardware placement CLI rejects the request before capture or ROS startup
with the specific transport blocker below. Legacy grasp-only, placement-only and
stage-wise simulation routes retain their policies.

## Verified execution-interface blocker

The shared executor uses one 100 Hz loop and timestamp for combined 12-joint arm commands
and the active 22-joint hand messages. It retains driver preflight, feedback freshness,
fault propagation, start checks and reviewed packet/source identity checks. This does
not imply physical synchronization.

However, `ros_execution/shared_stream.py` changes the nominal path:

1. `_begin` replaces reviewed stage starts with current feedback, ignoring hand arrival
   error after the first stage, and may extend the common duration.
2. `tick` obtains the reviewed linear reference, then each side's existing
   `BaselineStream` independently bounds joint speed, acceleration and step size.
   The published `commands` can differ from `reference`, even with ideal synthetic
   feedback. The new offline regression demonstrates this at the first numeric tick.
3. `shared_packet.py` accepts only legacy grasp phase sequences and 2–10 Lift waypoints.
   `shared_hardware.py` additionally requires the legacy paired full cycle.
4. Stage completion requires feedback arrival and the global settle dwell. It does not
   represent the placement schedule's explicit Settle and two fixed-duration Release
   phases without changing the execution contract. Dense paired carry segments are also
   subject to the existing per-segment duration validation.

The legacy single-side sender/bridge likewise refreshes measured starts; linear mode
passes through the existing bounded stream. Relabeling placement stages as legacy
goals, flattening checked RRT paths into endpoints, or disabling these protections
would not satisfy the requested reviewed-path identity and paired attachment constraints.

No controller, publisher, threshold, guard or lower-level ROS repository was changed.
Completing execution requires a compatible trajectory contract that preserves existing
protections and makes the resulting command path reviewable and collision-checkable.
The offline artifacts intentionally have a different kind from hardware packets and
`execution_ready=False`; they must not be passed to either hardware executor.

## Implemented boundaries

| Files | Responsibility |
|---|---|
| `placement/observation.py` | Own immutable world/metre points; build one outward-wound local convex hull; install it with existing robot collision assets and finite tabletop, using FK only. |
| `placement/target.py` | Add `TargetGeometry.from_observation`; retain existing simulation constructor, rotation, plane support height, footprint and contact-patch semantics. |
| `pipeline/hardware_placement.py` | Use the established table bounds in `simulation_objects.yaml` (or the existing table override), calibrate no additional offsets, adapt source/target collision buffers to the unchanged hierarchical selector and placement gate. |
| `pipeline/nominal_placement.py` | Winner-only strict Approach, Pregrasp, Grasp, Squeeze, Lift, Transport, Place, Settle, Release 1/2, Retreat; reuse RRT/shortcutting, transition policies, IK and shared timing. Reject invalid paths, with no fallback or retry. |
| `pipeline/dual_runner.py` | Explain the verified hardware transport blocker before any capture/execution setup. |
| `tactile_preview/{adapter,data,kinematics,ros_reader}.py` | Add a default-right side argument; preserve side identity through normalized frames/cache; load each official side URDF and subscribe to its existing namespace. |
| `tactile_preview/world_forces.py`, `contact/force_display.py` | Convert both hands into ten existing `FingerForce` rows using measured calibrated wrist FK; distinguish hardware receipt-monotonic timestamps from simulation time. |

Paths in the table are relative to `src/ada_grasp_ctrl`. New focused tests are
`tests/test_nominal_hardware_placement.py` and `tests/test_dual_tactile_adapter.py`.

The observation centroid frame has identity rotation. Attachments are computed once
from planned Squeeze wrist FK as `T_object_hand`, converted explicitly where the
single-hand collision checker expects `T_hand_object`. The same Squeeze finger commands
are retained through carry. Paired segments use shared object translation/SLERP and
existing independent 6-DoF IK, then validate the actual linear joint connectors,
merged collision scene and wrist residuals. Retreat treats the placed object as static
and returns active arms to their captured initial configurations.

`plan_nominal` returns finite JSON-compatible data with a digest over target identity,
all stages and reports. `preview_nominal` verifies that digest and samples the full
schedule using the existing shared linear interpolator. Its object pose is explicitly
nominal/predicted. These are proposed paths before the incompatible ROS stream modifies
them, not hardware-executable trajectories.

For offline integration, use `prepare_geometry(robot, state, points, plane, config)`
with a robot loaded from the run's `calibrated_snapshot`. Bind the returned geometry
to the existing `PlacementSession`/`PlacementTargetPanel` API; resolve a confirmed target,
call `select_endpoints`, then call `plan_nominal(PlanningScene(scene, active_arms),
selection['selected'], target, observation.source_pose, initial, config)`. Preserve the
same captured cloud and calibration/table files for every step. The tests contain an
end-to-end offline example and reject an observation/target mismatch.

The authoritative calibration calls the frame `leftbase` and defines it as the left
CRX base; existing artifact labels remain `world`. Its deployment note still requires
checking the URDF/ROS alias. No additional base or hand-mount offset is applied here.

## Tactile contract and remaining integration

Official sources inspected read-only: the installed and source
`dual_sharpa_wave_ros2/urdf/{left,right}_sharpa_wave_with_flange.urdf`,
`dual_sharpa_wave/hand_node.py`, and `dual_sharpa_wave/tactile_contract.py`.
Existing topics are `/sharpa/{side}_hand/tactile/{finger}/frame` and
`/sharpa/{side}_hand/joint_states`. The reader remains subscriptions-only; no SDK
device owner or motion publisher is introduced. Actual left and right elastomer FK
come from their respective assets, not a reflected force vector.

The adapter retains the existing provisional object-on-finger convention. World
display reverses the resultant for the existing object-directed arrow; contact
positions receive translation and rotation, while force and normal receive rotation
only. The geometry catalog is supplied separately to each adapter. Synthetic maps
and the official FK were checked offline; actual left sensor-map alignment and force
sign remain pending user validation, as labeled in left observation provenance.

F6 is an aggregate resultant and the existing contact parser retains only contact
row zero. These cannot recover the sum of original per-contact compressive loads.
Consequently, valid contact arrows have `normal_load=None`, and the existing HUD
reports normal totals unavailable. Fresh explicit empty contact blocks can report
`NO_CONTACT`/zero; missing, invalid, skewed or stale samples clear the display and
never become fabricated zero loads. The existing right-hand defaults and consumers
remain supported. Live reader ownership, feedback updates and these rows have not
been wired into the hardware 8089 workflow.

## Commands and verification scope

The user's normal hardware ROS domain remains **87**, unchanged. Offline test commands
set domain 88 and localhost discovery defensively; no ROS node was initialized by the
new tests. No hardware commands below were executed.

The requested future command is still blocked and is shown to make the interface
status explicit, not as a working hardware validation command:

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH \
  .conda/bin/python script/run_dual_grasp_pipeline.py \
  --environment hardware --ros-domain-id 87 \
  --placement-aware --placement-execute --placement-planner rrt_connect \
  --selector hierarchical --arms auto --grasp-model native_multimode \
  --output-root output/hardware/placement_REPLACE_WITH_FRESH_RUN_ID
```

Parser-verified variants are `--multi-camera` for the optional stationary cameras,
`--arms left` or `--arms right` for a single arm, and `--arms auto --grasp-mode both_only`
for paired mode. All hardware placement variants still fail preflight with the
transport blocker. `--export-only`, `--preview-only` and `--placement-aware` remain in
the legacy mutually exclusive group: a combined hardware placement export/preview
command is **not implemented**. Legacy `--export-only` alone is grasp-only and must not
be described as a placement export. Multi-camera placement-only remains unsupported.

The new focused offline check is runnable without ROS, sensors, inference or motion:

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH \
  PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl \
  ROS_DOMAIN_ID=88 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
  .conda/bin/python -m unittest \
  test_nominal_hardware_placement test_dual_tactile_adapter -v
```

Observed verification:

- Broad targeted regression: **195 tests, 190 passed, 5 skipped**, 112.340 s.
  Modules: `test_nominal_hardware_placement`, `test_dual_tactile_adapter`,
  `test_placement_aware`, `test_placement_face_coverage`, `test_placement_selection`,
  `test_rrt_connect`, `test_rrt_placement`, `test_bimanual_placement`,
  `test_multi_camera`, `test_placement_aware_web`, `test_fingertip_forces`,
  `test_tactile_adapter`, `test_tactile_preview`, `test_tactile_contact_geometry`,
  `test_shared_executor`, `test_native_paired`, `test_mpc_tactile_compatibility`,
  `test_tactile_compact_recording`. Invocation used the same environment as above,
  with `ADA_TACTILE_DDS_TEST=0` and all listed modules after `-m unittest`.
- After final observation/source identity checks: **27 tests passed**, 2.176 s,
  covering the two new modules plus placement-aware and face-coverage regressions.
- Real local calibrated robot assets, existing IK, hull/table collisions, endpoint
  selection and complete 11-stage single/paired planning were exercised without
  `mj_step`. The feasible fixture deliberately places the synthetic hull away from
  the hands; it proves kinematic architecture and collision checking, not grasp
  acquisition. Selector winner and original effort match the same-input baseline.
- Official left/right URDFs, synthetic tactile geometry, side mismatch rejection,
  full SE(3) position vs rotation-only vector conversion, stale/missing clearing and
  unavailable normal totals were exercised offline. Sensor-map geometry was synthetic.
- Skips: two multi-camera image tests require `cv2` in the ROS system-Python
  environment; two MCAP recording tests require sourced Jazzy/message dependencies;
  the synthetic DDS integration was explicitly disabled. No DDS validation was run.
- No failures in these final runs. Existing Viser teardown emitted a pending asyncio
  task warning during the passing web tests. No legacy simulation, hardware grasp-only
  numeric packet/stream, right tactile or MPC tactile contract regression was observed
  in this targeted scope. Full release/golden suites and full inference were not run.
- `python -m compileall -q src tests`, `ruff check src tests script`, and
  `git diff --check` passed. All 13 changed/new Python files pass `ruff format --check`.
  Whole-tree format checking reports eight pre-existing untouched files:
  `script/run_crx_sharpa_phase{1,2}.py`,
  `src/ada_grasp_ctrl/crx_sharpa_{adaptive,demo}.py`,
  `src/ada_grasp_ctrl/utils/viewer_session.py`, and
  `tests/test_{crx_sharpa_demo,crx_sharpa_preview,dummy_arm_ik}.py`.
  Ruff was already installed in the local uv cache; no dependencies were installed.

Local logs: `/tmp/ada_hardware_placement_regression.log` and
`/tmp/ada_hardware_placement_final.log`. Initial new-test fixture mistakes were fixed
before the final runs; no production collision tolerance was relaxed.

## Physical limitations

The partial-cloud hull does not enclose unseen object geometry. The fixed nominal
attachment assumes negligible grasp/carry slip. Height and table calibration errors
can produce a gap or unintended contact. Nominal completion does not classify object
placement or stability. Paired physical synchronization and left tactile sign are not
established by offline tests. No new calibration values or height corrections were
introduced.

**No real-hardware testing, live sensor validation or motion commands were performed.
No lower-level ROS repository was changed. Physical calibration, tracking, grasp
retention, placement accuracy and the existing ROS protections must be validated by
the user under normal lab procedures; this work is not a contact-safety guarantee.**
