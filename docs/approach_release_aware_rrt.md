# Object-aware simulation approach and release-aware runtime tail

Implementation / validation: 2026-11-30. Base: `main`, `43fe00f4bd6009b2cfa42d05896a7982d037574d`.
Commit scope: the implementation, regression tests, replay script and this report. No push, robot motion, or ROS driver launch.

The default single-active-arm simulation placement workflow now reviews a checked approach and nominal carry
through Settle. Release and Retreat are explicitly pending. The same plan supports MPC ON and OFF. This does
not enable MPC with the separate `--placement-planner rrt_connect` online carry workflow.

## Implementation and boundaries

- `pipeline/simulation_placement.py`: prepares one retained endpoint branch. `PlanningScene(sim, side)` copies
  the actual settled robot, passive side, object and table into isolated MuJoCo data. The object stays at its
  captured source pose. `pregrasp_approach=True` retains the existing 10 mm active-hand/object policy, including
  the complete Pregrasp connector. No physics stepping or live-state writes occur during planning.
- The configured hand preshape (zero when `above_object_open_hand` is true) is checked at the initial arm pose.
  Existing `default_approach_path` checks the full arm/finger connector and tries the unoffset endpoint first,
  then its existing 10 mm outward increments through 50 mm. Here its outward origin is the actual simulation
  object body origin. `arm_path` uses checked direct motion first, then existing RRT-Connect and shortcutting.
  There is no unchecked fallback, completion-first policy, mandatory overhead endpoint, or smoothing that
  changes the decoded path. `above_object` remains the compatibility stage label for the checked preshape and
  arm path; it no longer implies an overhead waypoint.
- Existing Lift IK, Reorient/Preplace IK, accepted Place endpoint, and static carry-reference checks remain.
  Waypoint references are checked per segment at the existing arm/hand command-step resolutions. Carry is
  still nominal and checked against the original static robot/table scene; it is **not** claimed to be a new
  object-aware carry certification. Finite approach samples are **not** a continuous collision proof.
- `pipeline/placement_preview.py`: the actual placement-aware hierarchical caller uses `branch_gate` to try
  retained branches in existing mode/effort/candidate/seed order. Only `CandidatePlanningFailure` is retryable.
  Cancellations, invalid state and unexpected solver errors propagate. Legacy single-arm selection uses its
  existing sorted retained branches. Inference and placement endpoint gates are not rerun per branch.
  Rejected plans stay in memory; `planning_attempts.json` records their candidate, seed, mode, stage, reason,
  status and elapsed time. The accepted plan is cached, then bound once to the final selection/endpoint hashes.
- `placement/target_ui.py`: uses that cached accepted plan. No new confirmation, planner flag, force control,
  viewer, or inference after toggling MPC. Existing preview-only behavior remains available.
- `pipeline/simulation_plan.py`: an explicitly scoped `runtime_tail="measured_release_aware"` validator accepts
  exactly the reviewed phases through Settle and exactly three pending segments: Release 1, Release 2, Retreat.
  It verifies timing, continuity, active side, selected endpoints and release target. Legacy full plans and the
  independent online carry planner retain their existing validators/readers. The preview contains no dummy tail.
- `pipeline/release_aware.py`, `pipeline/simulation_executor.py`: after the reviewed prefix completes, the sole
  executor finishes the MPC episode once and clears `mpc_running` before generating commands. Simulation MPC
  is synchronous; there is no second command owner or physics clock. MPC OFF follows the same generator without
  an MPC object. Generated tail stages bypass nominal MPC stage adaptation, and planning wall time does not
  produce a realtime physics catch-up burst.
- `pipeline/mpc_retreat.py`: the opted-in simulation tail uses a fresh actual post-release object pose and measured
  q56. Other simulation/hardware callers retain their documented observation-derived nominal geometry. The
  existing `runtime_retreat` does six-arm-joint direct-first RRT-Connect, reconciliation, separation validation and
  return to the originally captured arm. Passive commands and the default hand target remain frozen.
- `pipeline/placement_execution.py`: preserves the legacy preparation route when no actual simulation is supplied;
  supplied simulation selects the new route. Existing endpoint solver behavior remains the default; new branch
  preparation requests explicit propagation of malformed/solver-contract errors and typed expected IK failures.

The actual runtime paths are saved in `execution_report.json` under `runtime_release` and `runtime_retreat`, and
shown by live simulation. The pre-execution scrub timeline remains the reviewed prefix; no extra post-run tail
scrubber was added. Existing fixed full-plan replay remains supported.

No collision thresholds, meshes, MPC objectives, force references, Soft Deadline, Warm Start policy, solver
parameters, HUGS inference, success definitions, or hardware execution code changed. The 1e-8 commanded-target
and 1e-6 simulation planning-copy numerical policies remain unchanged, including their rejections.

## Release search and command boundary

At Settle, the simulation-only planner records the actual object body pose and treats that object as static,
never welded to a moving hand. It records raw measured q56 and the last accepted command. The existing numerical
planning-copy policy runs first. Measured-to-last-command reconciliation is collision checked with both measured
and commanded passive geometry. Executable active joints start at the last accepted bounded command; there is
no jump to raw feedback or substitution of a raw solver target.

Both original fixed-arm release transitions are checked before execution. If valid, they retain the original
Grasp finger target, zero finger target, 0.5 s / 1.0 s durations, and original Release 2 arrival policy. A geometric
`CandidatePlanningFailure` triggers fallback. Timeout, cancellation, malformed state, or a failed reconciliation
does not trigger fallback.

Fallback is a **forward-only directed RRT in 7D**, not an undirected RRT-Connect:

- State is `[six active arm joints, alpha]`. Passive joints remain fixed.
- Fingers interpolate from the reconciled held configuration to selected Grasp at alpha 0.5, then exactly zero
  at alpha 1. Individual finger joints need not be monotone; alpha must be nondecreasing on every forward edge.
- Goals first try full-open at the current wrist. Further goals use unchanged wrist orientation at 10, 20, 30,
  40, 50 mm along the calibrated table normal, then the wrist-away-from-current-object-body-origin direction
  at each distance. At most 11 geometric goals are considered, using existing bounded IK. Goal IK and collision
  diagnostics are retained; no arbitrary far-away wrist goal or unchecked closed-hand lift is used.
- Each valid nearby full-open goal first gets a checked coordinated direct edge. If these are blocked, a
  forward tree samples arm limits and alpha, with 20% goal bias. Parents have alpha no larger than the target.
  Reconstructed edges and deterministic shortcuts retain forward alpha ordering.
- Nearest-neighbor/extension distance scales alpha by `max(1 rad, max accumulated absolute finger travel)`.
  This is only a search metric. Collision sampling uses actual decoded joint motion, including the exact
  alpha=0.5 breakpoint. The breakpoint is inserted into the executed full-q56 waypoint sequence.
- Search uses existing settings: extension 0.20 rad, resolution 0.02 rad, 5000 iterations, 3 s total fallback
  search budget including goals, 0.05 s maximum shortcut budget within that deadline. Decoded edges use the
  minimum of configured resolution and existing 0.01 / 0.02 rad arm/hand command steps. No new tolerance/config
  family is introduced. IK calls are bounded by the existing solver and checked against the shared deadline
  on return. Final executable connectors are checked separately using the existing transition validator.
- Release retains intended active-hand/object contacts. The separate Retreat retains its directed separation
  policy; the release search does not secretly solve a nominal retreat. Both runtime scenes explicitly record
  actual simulation geometry, without changing observation-only contracts for other callers.
- Decoded paths split into existing `release_1` / `release_2` stages at alpha 0.5. The coordinated path uses
  existing per-edge motion timing, no smoothing of alpha or bypassed breakpoint. Release 2 must satisfy the
  existing full-open arrival check before the generator can invoke Retreat. Failure leaves the existing
  executor failure/hold handling in charge.

## Saved-scene evidence

All new evidence is under `output/simulation/approach_release_validation_20261130/`. `case.json` identifies
source scene, candidate, MPC setting and evidence type. Physical final runs include `physics.jsonl`,
`truth.jsonl` (actual support/contact/tilt samples), and `boundary_<phase>.npz`. `metrics.json` summarizes measured
motion. The source `scene_config.yaml` and original `settled_state.npz` restore initial physics. New planning
uses current actual collision geometry. No source artifacts were overwritten.

| Case / output | Candidate, MPC, force | Approach / Grasp evidence | Release / Retreat | Physical outcome |
| --- | --- | --- | --- | --- |
| Original approach source `manual_20261130_200850/attempt_0013/placement/target_0032` | left `c0298`, ON, 10 N | Old Pregrasp: contact 19.16 s, max 0.577 mm penetration, 6.655 mm displacement / 6.590 degrees rotation. Grasp boundary: 14.004 mm / 14.050 degrees. | Never reached | Historical native termination timeout; independently remeasured from saved physics. |
| `left_approach_plan`, `left_retry` | same scene and force, planning only | Original seed 0 rejected: full Pregrasp connector exceeds 10 mm with actual object solid. All 0–50 mm offset connectors fail. Original retained seed order 0, 5, 1, 4 also fails. | No offline Release/Retreat calls; no physical execution | No accepted branch. Cannot claim reduced pushing or successful new physical grasp for this source. |
| `release_geometry` | left `c0235`, seed 5, reconstructed nominal boundary | Not a physical replay | Original collision reproduced exactly: thumb distal/table 10.604 mm. Checked coordinated 7D direct edge to nearby full-open goal succeeds. | Geometric evidence only. |
| `right_off_final` | right `c0275`, OFF; saved force setting 15 N inactive | No arm-approach object contact; Pregrasp displacement 0.057 mm, rotation 0.029 degrees, max penetration 0.436 mm. Nominal grasp/lift/carry execute. | Fixed-arm direct release, no fallback; direct measured Retreat, arm error 0.005751 rad < 0.01 | Pipeline complete. Object supported, 4 table contacts, 1.000 N support vs 0.981 N weight; support-face tilt 0.00023 degrees. Final target error 18.608 mm / 2.607 degrees. Post-Settle translation 10.399 mm: release is not mechanically motion-free. |
| `right_on_final` | identical reviewed plan, right `c0275`, ON, 15 N | Same Pregrasp; native grasp completes and executes through Settle | Rejected before release: measured `right_middle_DIP=-0.0001238437554 rad`, beyond unchanged 1e-6 planning-copy allowance | Pipeline incomplete; no release/return. At stop target translation error 51.156 mm, support-face tilt 8.865 degrees. |
| `left_release_off_final` | left `c0235`, seed 5, OFF; no force override recorded for old failed preparation | No contact before Squeeze. Squeeze contact occurs, but grasp is lost during Lift; no object contact from Reorient onward | Original 10.604 mm release/table collision triggers checked 7D coordinated path. Full-open goal is 20 mm along table normal; alpha `[0, .5, 1]`. Release 2 arrives; direct measured Retreat, error 0.002316 rad | Pipeline complete, **placement failed**: object remains near source, target error 177.524 mm / 90.193 degrees. Actual object stays supported through Release/Retreat; post-Settle displacement < 1e-9 mm. This does not demonstrate releasing a successfully transported left-hand object. |

MPC ON/OFF right runs use the same saved new plan (`right_on/simulation_plan.json`), not separate inference or
MPC-specific planning. The physical fallback cases found a coordinated direct path in the reduced space;
forward-tree expansion/reconstruction/shortcutting is demonstrated by deterministic obstacle tests, not claimed
as exercised in those physical cases.

Intermediate failures are retained: `left_release_off` timed out at Release 2 in an earlier implementation that
inserted a feedback-return waypoint; the final implementation uses the existing checked measured-to-command
boundary and preserves the last bounded command. `right_on` records the same numerical failure as the final
instrumented run. These are not promoted as passing results.

The primary retry source contains 30 candidate diagnostics: 20 evaluated, 16 grasp-feasible, only one
placement-feasible candidate with four retained IK branches. There was no different placement-feasible candidate
left to execute. A separate real selector run, `right_ranked_plan`, accepts `right:right_full:c0275`, seed 1,
on its first branch, caches it and publishes consistent selection/endpoint/plan identities. Unit tests also cover
rejecting every branch of the first candidate and accepting the next, all-failed status, cancellation and bugs.

## Measured planning times

These are individual invocations on this machine, not a reproducible performance benchmark. Old runs do not
separate endpoint selection/approach/carry completely; unavailable components are not estimated.

| Case | Old preparation / old retreat component | New approach / carry / branch total | Runtime release / retreat total |
| --- | --- | --- | --- |
| Original left `c0298` | 0.699 s / 0.164 s | Four failed branches: 0.114, 0.122, 0.112, 0.109 s. Each checks bounded connectors; no accepted path | Not executed |
| Right `c0275` | 0.347 s / 0.019 s | 0.061 / 0.145 / 0.206 s; one direct arm planning call (0.031 s) | OFF release 0.117 s; retreat recorded in `runtime_retreat.planning.timing_s` |
| Left `c0235` | 0.304 s, failed nominal release | 0.061 / 0.224 / 0.285 s; one direct arm planning call (0.029 s) | Coordinated release 0.162 s; retreat 0.171 s including scene setup |

`right_ranked_plan` additionally measures endpoint selection 1.878 s, branch planning 0.177 s, total 2.055 s.
No nominal release or retreat planning occurs in any new pre-execution branch. New unit tests explicitly reject
any call to the offline retreat preparer. Runtime release/retreat are invoked only once at their boundaries;
actual execution durations are recorded separately in `phase_events`.

The additional changed files are `script/validate_release_aware_simulation.py`,
`tests/test_release_aware.py`, `tests/test_simulation_object_approach.py`,
`tests/test_simulation_placement_retry.py`, `tests/test_placement_aware_web.py` (mock signature only),
and this report. `implementation_manifest.json` records implementation hashes. Both pre-existing untracked
`agents/tasks/` documents were preserved.

![Measured physical replay and reduced release path](../output/simulation/approach_release_validation_20261130/physical_replay_summary.png)

## Reproduction

Run from the repository root, using the maintained interpreter and no ROS Python path:

```bash
export PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl OMP_NUM_THREADS=1
.conda/bin/python script/validate_release_aware_simulation.py \
  output/simulation/manual_20261130_200850/attempt_0013/placement/target_0032 \
  /tmp/ada-left-approach-new --planning-only
.conda/bin/python script/validate_release_aware_simulation.py \
  output/simulation/manual_20261130_200850/attempt_0013/placement/target_0032 \
  /tmp/ada-left-ranked-new --retry --mpc
.conda/bin/python script/validate_release_aware_simulation.py \
  output/simulation/manual_20261130_194052/attempt_0003/placement/target_0015 \
  /tmp/ada-left-release-geometry-new --release-geometry
.conda/bin/python script/validate_release_aware_simulation.py \
  output/simulation/manual_20261130_194052/attempt_0003/placement/target_0015 \
  /tmp/ada-left-release-physics-new
.conda/bin/python script/validate_release_aware_simulation.py \
  output/simulation/transition_placement_20261130_right_on_v1/session/attempt_0001/placement/target_0002 \
  /tmp/ada-right-on-new --mpc --target-force 15
.conda/bin/python script/validate_release_aware_simulation.py \
  output/simulation/transition_placement_20261130_right_on_v1/session/attempt_0001/placement/target_0002 \
  /tmp/ada-right-off-new --target-force 15 --use-plan /tmp/ada-right-on-new/simulation_plan.json
```

Every output directory must be new. These are headless physical simulations (except explicitly labeled planning
and geometric tests); they do not use a viewer port or inference. Physical failure is recorded in the execution
report and printed, so process exit alone is not success evidence. The original failed left release preparation
contains no MPC force record; no invented MPC ON force was used for that fixture.

The existing operator command remains:

```bash
.conda/bin/python script/run_dual_grasp_pipeline.py \
  --environment simulation --selector hierarchical --arms auto \
  --grasp-model native_multimode --placement-aware --placement-execute \
  --output-root "output/simulation/approach_release_rrt_$(date +%Y%m%d_%H%M%S)"
```

The actual viewer is fixed at `http://127.0.0.1:8089`; this CLI has no supported alternate-port argument.
Confirm Scene → Confirm Placement Target → Preview Ready → optional Enable MPC → Execute Grasp-to-Place.
Force override, Reset and contact visualization remain. No user viewer process was running at initial inspection;
the UI tests checked availability, temporarily used 8089 and stopped their own servers. Saved-scene replays are headless.

## Validation status

The broad focused invocation passed **122 tests**, including the new directed release, object-aware approach,
selection retry and pending-tail tests, the updated UI test interface, existing numerical-bound regressions,
MPC/retreat/executor tests and hardware timed-trajectory contracts:

```bash
PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl OMP_NUM_THREADS=1 \
.conda/bin/python -c 'import torch; import unittest; unittest.main(module=None, argv=["unittest", "test_release_aware", "test_simulation_object_approach", "test_simulation_placement_retry", "test_placement_aware_web", "test_simulation_mpc_bounds", "test_simulation_planning_state", "test_dual_mpc_soft_deadline", "test_dual_mpc_scheduled", "test_dual_mpc_integration", "test_shared_executor", "test_mpc_retreat", "test_placement_execution", "test_timed_trajectory", "test_mpc_tactile_compatibility", "test_approach_candidate_retry", "test_default_approach_retreat", "-q"])'
```

A full discovery run completed **918 tests, 90 skipped, 5 failures**. Three UI failures were due to test doubles
using the previous `prepare` signature; the final focused run above passes all those UI tests after the test
interface update. Two remaining hardware fixture failures are documented separately in the baseline logs;
both reproduce on the untouched-HEAD module overlay:
`test_hardware_placement_integration.HardwarePlacementIntegrationTests.test_one_viewer_target_planning_packet_preview_and_readonly_execution_gate`
and `test_nominal_hardware_placement.CompiledNominalTests.test_real_calibrated_model_selection_and_complete_plan_without_physics`.
No fixture, collision rule or hardware planner was changed to make them pass. No second full discovery run was
needed after the focused rerun. A final contract review also verifies frozen approach/carry fingers and the
original return policy; its 26-test release/approach/retry/placement rerun passed (`checks/contract_final.log`). The two additional object-approach tests were added after that discovery began
and are included in the final focused run.

The mandated quick gate was attempted with a fresh absolute output root. Shadow produced all 100 records but
failed the repository's expected classification inventory: 68 success, 4 failure, 21 invalid, 7 degraded,
0 execution errors. The untouched-HEAD overlay repeats this result, with identical per-sample status, details and message for all 100 records (`quick_gate_baseline_comparison.json`). The gate stops at Shadow, so Allegro and
LEAP quick gate runs were not performed. An earlier invocation with a relative gate root produced nested output
paths and failed report lookup; it is retained under `quick_gate` and was superseded by `quick_gate_absolute`.
No expected classifications were changed.

`compileall -q src tests script` and `ruff check src tests script` pass. Changed-file formatting and
`git diff --check` pass. Repository-wide format checking also reports eight unrelated pre-existing files;
those were not reformatted. Exact logs and baseline comparison are saved with the validation artifacts.

## Remaining limitations

- Original left approach regression has no checked connection within the existing preshape/offset settings;
  all eligible branches are rejected. There is no passing physical replacement for that exact scene.
- The working right MPC ON fixture now reaches Settle but hits an unchanged measured-state bounds rejection.
  Its successful historical ON run does not certify the new approach trajectory under MPC.
- Left coordinated release/return was physically exercised, but that run lost the object during Lift and did
  not place it at the target. Contact loss, force prediction, tilt and MPC numerical fixes are out of scope.
- Existing tolerances allow shallow contact and physical motion; the right OFF object moves roughly 10.4 mm
  after Settle. Geometry alone cannot guarantee non-dragging or placement accuracy.
- The known historical 25 N lift handoff collision (`attempt_0005/target_0008`) and 4.305e-8 rad commanded-bound
  failure (`attempt_0011/target_0030`) were not tuned or re-executed; their original artifacts and numerical
  regression policy remain intact.
- This is simulation-only implementation evidence, not hardware readiness or a claim that all acceptance cases pass.
