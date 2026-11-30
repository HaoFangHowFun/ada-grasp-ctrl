# Hardware approach and candidate retry — 2026-11-29

Implementation based on `bdd33e097cf2700cdbd7ad3097fbb2df2ee44b9c`.
No hardware motion, command publisher, enable/reset action, ROS execution process, recapture,
or model inference was performed. Historical runs and calibration files were preserved.

The hardware prefix checks an active-finger transition to zero/default, retaining the
`hand_preshape` phase name for packet compatibility. Approach searches only the active
6/12 arm joints with those default fingers frozen. The full selected Pregrasp is checked
first and never changed. At the selected wrist position, the planner checks the complete
joint-linear default-to-Pregrasp connector. If that connector or the Approach path fails,
it tries radial wrist offsets of 10, 20, 30, 40 and finally 50 mm away from the immutable
observed point-cloud centroid, preserving wrist orientation. Both wrists retreat by the
same tested distance along their own outward directions, and the full combined state is
checked for inter-arm collisions. Exhausting 50 mm rejects the branch and resumes the
existing candidate retry order. IK uses the existing bounded seeds and continuity checks;
unexpected errors and cancellation propagate.

Pregrasp now synchronously moves arms and fingers to the exact selected endpoint, using
the existing motion timing and dwell. This is joint-space interpolation, not a guaranteed
Cartesian straight wrist path. Approach has no duplicate dwell. Its endpoints, edges,
shortcuts and blends retain the existing hardware Pregrasp contact policy; no collision
tolerance was relaxed. Simulation keeps its original strict Approach policy. The eligible
active-hand/object 10 mm hull tolerance does not establish zero geometric penetration or
collision-free physical execution.

The nominal plan's `default_approach_goal` report records every tested offset, solved
configuration, IK diagnostics, rejection and chosen distance. Exhausted-branch diagnostics
are retained in the candidate retry failure reason. The first-frame feedback mismatch is addressed in the subsequent
[measured-start alignment change](hardware_start_alignment.md). Live endpoint-selection
latency remains explicitly deferred. White-box candidates were not
reevaluated for this follow-up.

The selector exposes its already computed feasible branches only for the hardware motion
gate. Each eligible mode retains its original priority; branches use the original
`(effort, candidate_id, seed_index)` ordering. Each attempt gets a fresh planning scene.
Only explicit candidate-local planning failures permit retry. Cancellation, target identity
errors, unexpected solver/programming errors and export errors stop preparation. The first
complete plan wins; subsequent branches and lower-priority modes are not planned.

Final selection projection and packet export still use the original identity/digest path.
Attempt logs include mode, candidate, seed, effort, failing stage/reason and elapsed time.
Exhausted motion branches have a distinct `NO_MOTION_FEASIBLE_GRASP` result. Target edits
clear the old winner and packet identity; publication occurs under the existing revision lock.

Changed implementation files:

- `grasp_selection/multi_arm.py`, `hierarchical.py`: opt-in branch retention and ordered motion gate.
- `pipeline/dual_selection.py`, `hardware_placement.py`, `hardware_placement_ui.py`: projection,
  cancellation, retries, attempt reports and current-target publication.
- `pipeline/nominal_placement.py`: preshape, exact endpoint, checked transitions and failure attribution.
- `motion_planning/placement_collision.py`: hardware-only Approach policy opt-in.
- `motion_planning/failure.py`, `pipeline/rrt_placement.py`, `bimanual_placement.py`: narrow planning
  failure type; hardware paired carry propagates unexpected solver errors.
- `ros_execution/trajectory.py`: minimal placement phase/timing adaptation; legacy phase sequences
  remain readable. No shared executor or transport redesign.
- `tests/test_approach_candidate_retry.py`, `test_timed_trajectory.py`,
  `test_hardware_placement_integration.py`: focused regressions and new stage compatibility.

No model, availability threshold, mode eligibility, forced-arm policy, calibration, geometry,
clearance, carry attachment, release target, post-release retreat policy, ROS topics, speed limits,
dependencies or third-party repositories changed.

## Default Approach with bounded retreat: current offline replay

Artifacts: [summary](../output/default_retreat_50mm_20261129_221244/summary.json).
This replay reran endpoint IK and production full-motion planning using each saved cloud,
candidate set, calibrated snapshot and confirmed target. Inference was reused. Every
successful plan was exported, loaded through the packet validator and preview-sampled at
every phase's start, midpoint and end. No hardware transport was started.

| Saved run / target | Endpoint selection + all motion attempts | Selected offset | Scheduled motion duration |
| --- | ---: | ---: | ---: |
| three_camera_grasp_20261129_191151 / 0001 | 8.275 s | 0 mm | 94.72 s |
| three_camera_grasp_20261129_191647 / 0001 | 5.443 s | 0 mm | 128.74 s |
| approach_retry_20261129_203457 / 0072 | 4.257 s | 0 mm | 47.91 s |
| approach_retry_20261129_203821 / 0020 | 4.122 s | 0 mm | 43.46 s |

Solve times exclude scene construction and packet export, and are not live-latency
promises. All four cases connected at 0 mm. Synthetic analytic regressions separately
exercise paired connector-interior collisions, a successful 50 mm offset, exhaustion at
50 mm without a 60 mm attempt, IK rejection, search rejection, cancellation and unexpected
solver errors. The first large-object case still tries four c0440 branches rejected during
release_2 before selecting c0413 seed 1; the other cases select their first motion branch.
Four additional earlier real-cloud captures (17:54:47, 17:57:09, 17:59:59 and 18:02:28)
also completed production endpoint selection, full planning and packet validation in
4.161, 4.665, 4.461 and 2.398 s, respectively; all selected a 0 mm offset.
[Earlier-case results](../output/default_retreat_older_clouds_20261129_222051/summary.json).
A single read-only viewer on port 8089 combines all eight cases, with full-path playback,
exact Default/Pregrasp/Grasp endpoints, wrist traces and original camera images. Websocket
checks verified every displayed Pregrasp/Grasp against the selected joint values, default
fingers, playback and phase jumps. Viewer scripts, saved clouds and generated packets remain
local output artifacts and are not repository source.

Current follow-up validation: 32 focused tests passed. The full suite ran 833 tests in
223.777 s: 741 passed, 90 skipped and the same two previously reproduced endpoint-fixture
failures listed below. Ruff, compilation, changed-file formatting and diff checks passed.
The fresh quick gate stopped at Shadow's existing inventory mismatch; all 100 per-sample
classifications exactly match the retained unmodified-HEAD run (68 success, 4 failure,
21 invalid, 7 degraded, no execution errors). Allegro/LEAP were not reached. No baselines
were modified. [Validation evidence](../output/default_retreat_50mm_20261129_221244/validation/validation.json).

## Historical offline replay (before the default-hand follow-up)

Artifacts: [summary](../output/approach_retry_replay_20261129_201721/summary.json).
Replay used each run's `state/robot_state.json`, original point cloud, `robot_snapshot`,
saved calibration/table, `effective_config.yaml`, original candidates and confirmed target.
Saved successful endpoint-attempt records were injected at the selector backend, including
their placement IK results; endpoint IK and inference were not rerun. Full motion planning,
selection projection, timed export, source-file validation and preview sampling used production code.
Times below cover cached selection, motion planning and export, excluding scene construction.

| Run / target | Before | Endpoint branches | New attempts | Final candidate / seed / effort rad² | Elapsed | Packet / preview sampling |
| --- | --- | ---: | ---: | --- | ---: | --- |
| 191151 / 0001 | `both_full:c0440`, seed 0, effort 5.990366; Approach `invalid_goal`, 0 iterations | 24 | 5 | `both_full:c0413` / 1 / 14.527988 | 3.292 s | Valid / passed |
| 191647 / 0001 | `both_full:c0413`, seed 1, effort 17.482424; Approach `invalid_goal`, 0 iterations | 10 | 1 | `both_full:c0413` / 1 / 17.482424 | 3.139 s | Valid / passed |
| 192547 / 0026 | No endpoint-feasible candidate | 0 | 0 | None; unchanged upstream failure | 0.568 s | None |

All replayed modes remained `both_full`. The additional historical 191151 target 0013 was
not replayed. No missing artifacts prevented the three listed replays.

| Original winner's checked state | 191151 forbidden / maximum object penetration | 191647 forbidden / maximum object penetration |
| --- | --- | --- |
| Captured initial | 0 / 0 mm | 0 / 0 mm |
| Old arm-only goal with initial fingers | 32 / 54.249 mm | 26 / 59.110 mm |
| New preshape | 0 / 0 mm | 0 / 0 mm |
| Full Pregrasp under incumbent Pregrasp policy | 0 / 3.286 mm | 0 / 9.941 mm |

191151 tried `c0440` seeds 0, 1, 30, 31 in their exact effort order. Each passed the prefix
and carry but failed the checked `release_2` transition because of left/right hand collision
(including `left_thumb_elastomer` / `right_thumb_DP`), in 0.382, 0.379, 0.379 and 0.377 s.
The next branch, `c0413` seed 1, completed in 0.518 s. 191647 completed its first branch in
2.090 s. Both winners passed every stage: Hand Preshape, Approach, Pregrasp, Grasp, Squeeze,
Lift, Transport, Place, Settle, Release 1, Release 2 and Retreat.

Final packets, validated with the existing loader and reference digests:

- [191151 packet](../output/approach_retry_replay_20261129_201721/191151/export/targets.json):
  88.73 s scheduled duration; packet SHA-256
  `443abad23e4f2bf1e1ba92ab15c295f4626e4fcbc122308a9a20c26c2ef99eeb`.
- [191647 packet](../output/approach_retry_replay_20261129_201721/191647/export/targets.json):
  119.22 s scheduled duration; packet SHA-256
  `efbe9cf18197a44778c53d0e408911f0c573fdc96bb6f0a970b5a99b7e55b028`.

Candidate, mode, seed and effort were compared across `selection.json`,
`hierarchical_selection.json` and the embedded nominal packet. The existing shared preview
and nominal-object adapter were sampled at 0/25/50/75/100%. This verifies preview data;
the historical replay did not open an interactive browser or exercise physical execution.

## Original candidate-retry validation (before the default-hand follow-up)

Environment: repository `.conda/bin/python` (Python 3.10), with inherited ROS Python/library
paths removed, `PYTHONPATH=src` (plus `tests` for named modules),
`MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl`, `MUJOCO_GL=egl`.

- New retry/preshape/policy/lifecycle tests plus timed trajectory tests: **21 passed**.
- Broader focused selector, paired, RRT, simulation, timing/stream and UI run:
  **91 total, 90 passed, 1 pre-existing failure**.
- Final full suite: **828 total, 736 passed, 90 skipped, 2 pre-existing failures**, 185.751 s.
  Command: `python -m unittest discover -s tests -v` with the environment above.
- `python -m compileall -q src tests`, `ruff check src tests script`, changed-file Ruff
  formatting and `git diff --check` passed. Ruff was available from the existing local UV cache.
- Repository-wide `ruff format --check src tests script` identifies eight untouched files;
  unrelated formatting was preserved.
- `PYTHON_BIN=.conda/bin/python bash script/run_release_gate.sh quick` ran against a fresh
  temporary output root. Shadow's 100 classifications differ from the retained inventory,
  so the gate stopped before Allegro/LEAP. A separate unmodified-HEAD run produced exactly
  the same 100 classifications: 68 success, 4 failure, 21 invalid, 7 degraded, 0 execution
  errors. Three per-sample inventory differences exist in both versions; no baseline was changed.

Both observed full-suite failures reproduce on unmodified HEAD:

- `test_nominal_hardware_placement.CompiledNominalTests.test_real_calibrated_model_selection_and_complete_plan_without_physics`:
  the local synthetic fixture yields no endpoint-feasible selection.
- `test_hardware_placement_integration.HardwarePlacementIntegrationTests.test_one_viewer_target_planning_packet_preview_and_readonly_execution_gate`:
  the same endpoint issue leaves the fixture at `NO_FEASIBLE_GRASP` instead of `PREVIEW_READY`.

## Existing user commands

Run from `/home/hao-fang/hugs-workspace/ada-grasp-ctrl`. These are the existing interfaces,
verified by CLI regressions; live recapture/planning commands were not executed in this task.
They require the normal live camera/state sources. Use fresh output directories.

Preview only, including the three-camera setup used by the reported runs:

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH \
  PYTHONPATH=src MUJOCO_GL=egl ROS_DOMAIN_ID=87 \
  FASTDDS_BUILTIN_TRANSPORTS=UDPv4 \
  FASTRTPS_DEFAULT_PROFILES_FILE="$PWD/output/hardware/ego_pick_place_20261129_160456/camera_udp.xml" \
  .conda/bin/python -m ada_grasp_ctrl.pipeline.dual_runner \
  --config output/cube_alignment_20261129_171950/pipeline_config.yaml \
  --output-root "output/hardware/approach_retry_preview_$(date +%Y%m%d_%H%M%S)" \
  --environment hardware --ros-domain-id 87 --multi-camera \
  --selector hierarchical --grasp-model native_multimode \
  --placement-aware --placement-planner rrt_connect --preview-only
```

For export only, replace `--preview-only` with `--export-only`. The existing 8089 target
workflow plans, exports and displays the final packet once before exiting.

**USER ONLY — enables real hardware motion after the existing Execute button; not run:**

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH \
  PYTHONPATH=src MUJOCO_GL=egl ROS_DOMAIN_ID=87 \
  FASTDDS_BUILTIN_TRANSPORTS=UDPv4 \
  FASTRTPS_DEFAULT_PROFILES_FILE="$PWD/output/hardware/ego_pick_place_20261129_160456/camera_udp.xml" \
  .conda/bin/python -m ada_grasp_ctrl.pipeline.dual_runner \
  --config output/cube_alignment_20261129_171950/pipeline_config.yaml \
  --output-root "output/hardware/approach_retry_execution_$(date +%Y%m%d_%H%M%S)" \
  --environment hardware --ros-domain-id 87 --multi-camera \
  --selector hierarchical --grasp-model native_multimode \
  --placement-aware --placement-planner rrt_connect --placement-execute
```

The replay packets bind historical captured states; real tests should use the normal fresh
capture/review workflow above. Physical validation remains for the user.
