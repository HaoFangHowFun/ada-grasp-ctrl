# Unified hardware execution and grasp-to-place integration

Implementation date: 2026-11-29. Starting commit: `73e0674`.

The software path is connected for single-left, single-right and paired hardware
Grasp-only and Grasp-to-Place. Offline and fake-publisher verification is described
below. **The hardware dual snapshot now passes using project-authoritative geometry.
Raw depth/point clouds were received, but a later camera stream restart stalled;
the camera process must be restarted before claiming current sensor availability.
Compact tactile availability remains unvalidated. No hardware motion commands were issued.** No drives, homing, resets, stops, hand poses, hold-position commands or motion goals were sent.
No lower-level ROS repository, driver, calibration value or physical limit was changed.

## Implementation

- `ros_execution/trajectory.py`: schema-2 common numeric trajectory timing and sampled
  limit checks, using the actual canonical URDF limits and existing receiver defaults.
- `pipeline/timed_artifacts.py`: reuse existing single/paired grasp endpoints and
  existing nominal placement schedules; export all waypoints, both captured 28-joint
  states, candidate provenance, calibration/model sources and the confirmed target.
- `shared_packet.py`, `shared_hardware.py`: preserve schema-1 readers; validate schema-2
  timing by rebuilding it from the original path. Hardware source references, canonical
  source digest, candidate identity and explicit packet review remain required.
- `shared_stream.py`, `mpc/baseline_stream.py`: the existing stream and numerical guard
  now also support exact reviewed samples. Ownership, feedback freshness, model limits,
  fault/cancel handling, passive-arm checks and arrival semantics remain enforced.
  The legacy clipping path remains available for old packets and standalone references.
- `shared_executor.py`: retain one ROS owner, one combined 12-joint arm publisher and
  only active 22-joint hand publishers. All messages in a prepared frame share one stamp.
  A small atomic `execution_state.json` exposes progress and measured feedback to the viewer.
- `dual_runner.py`: all normal **hardware** grasp selections use timed shared export
  and the Shared Executor. Hardware placement enters the integrated workflow after
  capture. Existing mock/standalone sender references and simulation execution remain.
- `hardware_placement_ui.py`: reuse immutable observations, `PlacementSession`, the
  existing face/original-pose and Destination XY controls, `select_endpoints`,
  `plan_nominal`, and one Viser server on 8089. Only the selected winner is planned.
  Editing a target invalidates its preview; there is no automatic retry or fallback.
  UOP/HUGS consume the original cloud. MuJoCo is used for FK/contact queries only.
- `placement/target_ui.py`: optional supplied geometry/process owner lets hardware reuse
  the existing controls; default simulation construction and execution are unchanged.
- `dual_viewer.py`, `contact/force_display.py`: handle single-sided shared preview,
  remove the hardware tactile diagnostics panel/readout, retain controls and 3D arrows,
  and show **Estimated Normal Force (N)** in the existing upper-left HUD. This is a sum
  of compressive normal projections of per-finger resultants, not recovered per-contact
  normal loads. Missing/stale/invalid fingers withhold the relevant total. The existing
  normal/sign convention remains provisional for physical sensors, particularly left.

The only added speed setting is `speed_scale: 1.0` in
`src/ada_grasp_ctrl/config/experiments/dual_grasp_pipeline.yaml`. It accepts `0 < scale <= 1`.
It changes moving-segment time before export/preview; stationary holds, Settle and dwell
are unchanged. Moving Release phases may stretch for feasibility or requested speed.
No speed CLI or per-stage tuning knobs were introduced.

## Timing and completion

Every segment retains `q = q_start + u * (q_end - q_start)`, with **one scalar `u` for
all active arm/hand joints**. The scalar time law uses the existing quintic smoothstep,
with zero endpoint velocity/acceleration, stopping at original vertices instead of
rounding corners. Original waypoints are on common integer 100 Hz ticks. A terminal
stationary tick makes stop-boundary finite differences explicit. Stage duration policies
are retained; no two-second minimum is applied independently to dense placement samples.
The existing 300-second stage bound remains.

Limits are unchanged: arm/hand speed 0.15/0.4 rad/s, acceleration 0.3/0.8 rad/s²,
maximum step 0.01/0.02 rad, with speed additionally capped by the model. Export checks
all sampled commands, including vertex, start/stop and stage transitions. The runtime
checks the same samples against actual elapsed time and never clips individual joints.
A late callback advances at most one sample; it cannot skip corners or issue a catch-up
burst. If jitter makes the next exact command infeasible, the existing fault path latches
silence. This does not promise arbitrary timer jitter can be tolerated without a fault.

Captured/reviewed stage starts and all endpoints remain fixed. Feedback continues to
check freshness, initial compatibility and arrival, but does not rewrite finger starts
or the path. Initial compatibility alone does not authorize an out-of-limit first step:
if the measured-to-reviewed starting command cannot satisfy existing numerical bounds,
execution faults rather than constructing an unreviewed connecting path.

Placement Lift → Transport → Place uses shared timed progression with no feedback waits
or global dwell between Lift and Transport/Place. Place retains arm-arrival handling,
then explicit Settle (default 0.5 s), Release 1, Release 2 and Retreat follow. Finger
arrival is nonblocking; planned Squeeze fingers remain commanded during Carry. There is
no duplicate placement global dwell. Grasp-only retains its arrival/dwell policy.

The nominal plan remains `execution_ready=False`. The final packet is a separate,
source-bound, timed artifact. Hardware packets retain `hardware_ready=False` as a
physical-validation disclaimer and require exact packet review at execution.

## Verification and evidence

All execution/publication tests used in-process fake ROS owners or isolated mock settings.
Domain 87 was used only for subscriptions and the existing read-only snapshot/capture
paths. No motion-enabled CLI was run.

Focused tests cover left/right/paired dense paths, reversals, waypoint preservation,
stationary timing, scaling, jitter, exact commands, blocked finger arrival, passive routing,
all six task/arm publication combinations, matching message stamps, cancellation and
publisher faults. A real calibrated-model integration test runs target confirmation,
selector, full nominal planning, final hardware-format export, source validation and
preview on exactly one real Viser server, using explicitly synthetic observation/candidate
inputs. It proves software integration, not physical grasp feasibility. Preview/export
execution authorization and target-edit invalidation are checked.

Commands (run from the repository):

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH \
  PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl \
  ROS_DOMAIN_ID=88 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ADA_TACTILE_DDS_TEST=0 \
  .conda/bin/python -m unittest \
  test_timed_trajectory test_unified_publisher test_hardware_placement_integration \
  test_dual_tactile_execution test_dual_tactile_pipeline test_multi_camera -v

env -u LD_LIBRARY_PATH -u PYTHONPATH \
  PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl \
  ROS_DOMAIN_ID=88 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ADA_TACTILE_DDS_TEST=0 \
  .conda/bin/python -m unittest discover -s tests -v

.conda/bin/python -m compileall -q src tests
ruff check src tests script
# Format-check only changed/new Python files; unrelated pre-existing formatting is retained.
git diff --check

env -u LD_LIBRARY_PATH -u PYTHONPATH PYTHON_BIN=.conda/bin/python \
  MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl ROS_DOMAIN_ID=88 \
  ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST bash script/run_release_gate.sh quick
```

Initial integration full suite: **796 tests, 706 passed, 90 skipped**, 199.646 s, no failures.
After the final viewer/FK buffer isolation change, both hardware placement integration
tests passed again (1.577 s), including preservation of the captured planning state while
scrubbing at 50%. Ruff over `src tests script`, all 19 changed/new Python files' format
checks, full `compileall` and `git diff --check` passed. Initial failures in old
routing/snapshot/HUD test fixtures were corrected to verify the new unified contract;
production guards were not weakened. Viser can emit its existing pending-asyncio-task
warning on teardown.

Skipped checks (as reported by the suite):
- 10: Set ADA_DUAL_ARM_SNAPSHOT to a real exported snapshot.
- 21: Requires explicit real Phase 1 snapshot.
- 15: Requires sourced ROS Python.
- 4: Requires recorded selection packet.
- 4: Requires sourced ROS and offline recorded-state review.
- 1: Projection runs in system camera Python with OpenCV.
- 1: Projection boundary uses system ROS Python OpenCV.
- 2: Requires saved thin-box and cheese-box runs.
- 5: Requires explicit verified right-full fixture.
- 1: Requires selected real packet fixture.
- 2: Run image tests with ROS system Python.
- 10: Set ADA_DUAL_ARM_SNAPSHOT to real exported assets.
- 1: Set ADA_PLACEMENT_OBJECT_ROOT for local UOP smoke.
- 8: Set ADA_RIGHT_FULL_PREVIEW to a verified frozen preview.
- 2: Requires explicit Phase 1 snapshot.
- 2: Requires sourced ROS Jazzy and dual_sharpa_wave messages.
- 1: Opt-in isolated synthetic ROS DDS integration.


The bundled quick gate **fails the existing Shadow golden inventory**: current results
are 68 success, 4 failure, 21 invalid initialization, 7 solver degraded and 0 execution
errors. Three per-sample classifications differ from the golden inventory. Running the
same 100-record Shadow example from an isolated untouched `73e0674` source tree produces
**exactly the same classifications and digest**:
`9a96b3bb4972b36c71914d49bdabca6167c95459a0d4e95a8ec07fedcdd65dbb`.
This is an existing baseline/golden discrepancy in this environment, not a classification
change introduced here. Golden data and tolerances were not modified. The gate stops at
Shadow; Allegro and LEAP quick evaluations were not run. The fixture audit passed all
300 records, 100 scenes, 89 objects and 2,556 asset files.

Quick artifacts: `/tmp/ada-grasp-release-gate.J5PZ7p/shadow/release-shadow`.
Baseline artifacts: `/tmp/ada_unified_baseline_results/shadow/20261129T205728Z-639551`.
Logs: `/tmp/ada_unified_final_tests.log`, `/tmp/ada_unified_numeric.log`,
`/tmp/ada_unified_ui.log`, `/tmp/ada_unified_routing.log`,
`/tmp/ada_unified_quick_gate.log`, `/tmp/ada_unified_baseline_shadow.log`.

### Initial live ROS 87 observations (before the camera restart and mount-policy update)

Evidence root:
`output/hardware/unified_readonly_20261129_125154/`.

- `sensor_probe.json`, `readonly_report.json`: an 8-second subscription interval received
  4,004 left and 4,003 right CRX state messages; 802 left and 800 right hand state messages;
  237 D415 RGB messages; legacy F6/raw/deformation/force-image tactile messages on both hands.
  Canonical 6+22 names were verified. Last observed joint header ages were below 1 ms;
  last RGB age was about 34 ms. These are actual received messages, not discovery alone.
- The first default-transport probe discovered endpoints but received no messages.
  `FASTDDS_BUILTIN_TRANSPORTS=UDPv4` on the probe process enabled reception. The running
  stack was left untouched; no restart was needed.
- `joint_snapshot/` and `snapshot.log`: existing read-only preflight rejects the running
  ROS model because `left_hand_flange.xyz` is `[0, 0, 0]`, while the calibrated source
  requires `[-0.00149, 0.0016, 0.00239]` m. This was the initial blocker; the
  user-authorized fixed hand-mount exception below now supersedes that comparison.
- `measured_fk.json`: canonical measured joints projected through the calibrated source
  model; explicitly **not** evidence that the running ROS model matches that calibration.
- `camera_capture/` and `camera.log`: audited D415 capture timed out waiting for metadata
  and synchronized messages. No usable depth/point cloud or CameraInfo was obtained.
  Optional D405 streams were unavailable. No fresh cloud, live UOP/HUGS inference,
  live placement selection, live timed packet or live preview was claimed.
- Compact `/sharpa/{side}_hand/tactile/{finger}/frame` topics required by the existing
  dual tactile adapters were unavailable. Legacy F6 traffic does not validate that newer
  interface, sensor contact sign or normal force magnitude. No silent legacy fallback
  or separate device owner was introduced.

`synthetic_offline_fixture/` under the same evidence root preserves the real-model offline
UI test artifacts, including `placement/target_0001/export/targets.json`, its bound motion
plan and the viewer identity. **These use synthetic inputs and are not for physical
execution.** The test opened and closed one 8089 server; no preview server is left running.

## Historical follow-up: hand-mount-only policy and reconnected camera

This intermediate policy was superseded by the broader authorization below.
The user initially authorized using project hand mounts and omitting their ROS
origin comparison. Hardware dual snapshots and schema-2 shared execution then omitted
only XYZ/RPY equality for the fixed `{side}_ee_mount` to `{side}_hand_flange`
transform. Read-only telemetry uses the same policy. Both origin vectors must still
be finite and correctly shaped. Link sets, parent/type, base transforms, joint
origins, axes and limits remain checked. The default contract comparison and legacy
schema-1 execution remain strict. No calibration values were edited.

Fresh read-only evidence:
`output/hardware/project_mount_camera_20261129_131700/`.

- `snapshot.log`: the snapshot passes the original left mount mismatch, then rejects
  `right_base_link.xyz`: project `[0.03340744, -0.99546257, 0.0109306]` m versus
  ROS `[0.03058936, -0.91156264, 0.00873476]` m. The Y difference is about 8.39 cm.
  At that point the separate base check still blocked; no complete live snapshot was accepted.
- `depth_probe.json`: direct subscriptions over 10 seconds received 291 depth images,
  292 RGB images, 292 depth CameraInfo and 293 color CameraInfo messages. Depth topic:
  `/camera/fixed/depth/image_rect_raw`, 640x480, `16UC1`. The last depth image was
  about 17 ms old, with 88.43% nonzero finite pixels and a median valid depth of
  0.808 m. `depth_m.npy` and `depth_message.cdr` preserve the last image. These
  observations supersede the earlier missing-depth/CameraInfo finding.
- `camera_parameters.json`: depth and color enabled, profiles `640x480x30`;
  `pointcloud.enable=false`, `align_depth.enable=false`, `enable_sync=false`.
  The direct probe received no `/camera/fixed/depth/color/points` messages.
  The existing capture requires PointCloud2 as well as RGB and CameraInfo, so it
  still times out (`camera.log`). Camera parameters were read, not changed.
- All ROS 87 operations were subscriptions or read-only parameter requests. No
  robot command was published and no state-changing service was called. UDPv4
  transport was selected only for the probe processes.

Focused mount-policy and transport/publisher/pipeline tests: **20 passed**, 3.046 s.
They cover explicit opt-in, default strictness, preservation of project values and
rejection of other geometry/topology/nonfinite changes. The full regression suite
completed with **798 tests: 708 passed, 90 skipped**, 214.110 s, no failures.
Ruff over `src tests script`, format checks for the five Python files changed in
this follow-up, full `compileall` and `git diff --check` passed.

## Current policy: project model authority and agent-run camera testing

The user clarified that the camera was unplugged/reconnected, without launching
software, and asked the agent to run the ROS camera test. The user explicitly
confirmed removing ROS-versus-project model/calibration equality checks while
retaining joint limits, feedback freshness and driver fault checks.

Hardware dual snapshots and shared hardware execution now validate the ROS named
chains without requiring their geometry to equal the project snapshot. Mock
execution retains equality checking, as do the legacy standalone senders. Project
geometry remains authoritative for planning and telemetry's world/base transform.
ROS model changes during an ongoing observation still invalidate that observation.
Malformed/missing joint data, numerical limits, source-file/packet identity,
operator review, driver/environment identity, command ownership, controller state,
faults and cancellation remain checked. No calibration numbers were changed.

Different limit metadata no longer blocks timed hardware packets merely because
it differs: the packet is validated against its project limits, and the complete
sampled trajectory must additionally satisfy the observed model's limits. Snapshot
positions must satisfy both models. No limit or timing tolerance was loosened.

Evidence root: `output/hardware/project_authority_camera_20261129_132757/`.

- `joint_snapshot/robot_state.json`: successful live read-only capture of all 56
  named joints. `kinematic_authority.ros_geometry_compared=false`; both project
  and observed joint-limit checks passed. The original base/mount discrepancies
  therefore no longer block this path.
- `camera_setup.json`: the existing `/camera/fixed` driver was already running.
  The agent enabled `pointcloud.enable` and `enable_sync`, and read back both as
  true. Depth/color remained enabled. No duplicate camera driver was started.
  These are live parameter changes; the ADA fixed-camera launch profile already
  specifies both flags as true. The existing external launch was not restarted.
- `depth_probe.json`: a ten-second direct subscription received 273 point clouds,
  83 depth images, 7 RGB images, and 281 messages for each CameraInfo topic.
  The received depth image has 88.51% valid pixels and median valid depth 0.809 m.
  The first capture attempts failed freshness/synchronization checks amid RGB
  frame loss. The corresponding per-attempt reports preserve those failures.
- No arm/hand commands, hold-position messages, motion goals or robot state-changing
  service calls were issued. Camera parameter changes were explicitly authorized.

Focused project-model, publisher, dashboard and tactile-pipeline tests: **21 passed**,
4.612 s. Tests cover hardware geometry differences, strict mock comparisons,
malformed ROS chains, unchanged project display transforms, and position/velocity
limit rejection even when model equality is omitted. Full regression: **799 tests,
709 passed, 90 skipped**, 231.265 s, no failures. Ruff over `src tests script`,
format checks for the seven Python files changed in this follow-up, full
`compileall` and `git diff --check` passed.

## User commands

These commands require a fresh output directory and compatible live sources. Current
live blockers above must be resolved before they can succeed. No robot/camera/driver
launch is performed by these commands; use the normal lab stack.

Read-only placement preview (D415; no motion permission):

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH \
  .conda/bin/python script/run_dual_grasp_pipeline.py \
  --environment hardware --ros-domain-id 87 \
  --placement-aware --preview-only --placement-planner rrt_connect \
  --selector hierarchical --arms auto --grasp-model native_multimode \
  --output-root "output/hardware/placement_preview_$(date +%Y%m%d_%H%M%S)"
```

Use `--export-only` instead of `--preview-only` to exit after confirming the placement
target, planning, exporting and displaying the final packet once. Neither can be combined
with `--placement-execute`. Without that explicit execution flag, placement is non-motion
even if neither preview/export flag is supplied. Add `--multi-camera` only with all three
calibrated camera streams; add `--tactile` when the existing compact-frame topics exist.

**Motion-enabled command, USER ONLY; not executed by the agent:**

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH \
  .conda/bin/python script/run_dual_grasp_pipeline.py \
  --environment hardware --ros-domain-id 87 \
  --placement-aware --placement-execute --placement-planner rrt_connect \
  --selector hierarchical --arms auto --grasp-model native_multimode \
  --multi-camera --tactile \
  --output-root "output/hardware/placement_$(date +%Y%m%d_%H%M%S)"
```

The existing placement UI's Execute button authorizes the exact displayed final packet;
there is no additional terminal Enter gate. For both preview and execution variants:

| Mode | Replace/add |
|---|---|
| Left | `--arms left` |
| Right | `--arms right` |
| Paired only | `--arms auto --grasp-mode both_only` |
| Auto | `--arms auto` |

Grasp-only preview uses the same entry point without placement flags:

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH \
  .conda/bin/python script/run_dual_grasp_pipeline.py \
  --environment hardware --ros-domain-id 87 \
  --selector hierarchical --arms auto --grasp-model native_multimode \
  --preview-only \
  --output-root "output/hardware/grasp_preview_$(date +%Y%m%d_%H%M%S)"
```

For **USER-ONLY grasp execution**, omit `--preview-only`; the incumbent terminal Enter
review remains. Apply the same left/right/both-only mode choices above. The legacy
standalone sender/bridge remains as a regression reference.

Partial clouds omit unseen geometry. Nominal attachments assume no grasp/carry slip.
Calibration/height errors, downstream tracking, physical two-arm synchronization and
sensor sign require user validation. This implementation has no online attachment update,
force-based transition, MPC, replanning or placement success classifier. No claim of
physical grasp, placement, release, force accuracy or hardware safety validation is made.
