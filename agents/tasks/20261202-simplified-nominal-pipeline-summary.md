# Simplified nominal simulation pipeline

Baseline: `main` at `819a857eb4d68bf42827f08e0a321427472f490f`. Worktree was clean before implementation.
The recovery branch was not checked out, merged, cherry-picked, deleted, or modified. No hardware/ROS drivers were launched.
Implementation and validation finished across the December 2–3 session; this record retains the requested filename.

## Implementation

- `--simplified` requires simulation, `--placement-aware`, and `--placement-execute`; configured MPC and the opt-in RRT placement planner are rejected. The existing entry point and CLI error handling are retained.
- Both existing placement adapters bypass Preshape and Approach before any trajectory generation. They validate the accepted Pregrasp endpoint using the existing full-scene transition policy, then reuse forward Grasp/Squeeze IK and all existing carry planning.
- `selector_initial_q56` retains the captured original configuration. `initial_q56` is the complete accepted Pregrasp configuration. Effort/ranking code and selector retries are unchanged. The reviewed schedule begins with Grasp at time zero; its first reference is Pregrasp.
- The existing strict pending-plan validator accepts the explicit simplified contract: Grasp through Settle, Release 1/2 pending, no Retreat policy. Default contracts remain intact.
- `DualArmSimulation.initialize_robot()` writes only robot joint positions/velocities, robot actuator targets/cache and robot warm-start accelerations, then calls `mj_forward`. It does not reset the scene, change object state, or step physics. Only `SimulationExecutor.run()` invokes it, once before execution.
- Runtime Release 1/2 still use the existing measured-state release planner. The existing Release 2 hand tolerance is preserved even though Retreat policy is disabled. The runtime generator returns before importing/calling Retreat.
- After Release 2, the executor keeps actuator targets and performs exactly `2 / timestep` normal physics steps, with existing collision/numerical checks, force visualization and physics logging. Observation samples are labeled `post_release_observation`; they introduce no arrival or placement-success condition. Completion returns from the worker and retains the final scene and force sample. Manual Reset remains available.
- The existing UI displays **Simplified — Pregrasp to Release**, disables MPC controls for this mode, and describes the stopped final scene. Preview uses the same schedule and never changes physical state.

Modified implementation files:

- `src/ada_grasp_ctrl/pipeline/dual_runner.py`
- `src/ada_grasp_ctrl/pipeline/simulation_placement.py`
- `src/ada_grasp_ctrl/pipeline/paired_simulation_placement.py`
- `src/ada_grasp_ctrl/pipeline/release_aware.py`
- `src/ada_grasp_ctrl/pipeline/simulation_executor.py`
- `src/ada_grasp_ctrl/pipeline/simulation_ui.py`
- `src/ada_grasp_ctrl/robot_environment/simulation.py`

Tests: new `tests/test_simplified_pipeline.py`; optional fixture arguments in `test_simulation_object_approach.py` and `test_bimanual_placement.py`. The existing `script/validate_release_aware_simulation.py` gained simplified replay and explicit baseline configuration options; no second application entry point was added. No MPC, hardware controller, selector, inference, physics parameter, gain, or manipulation algorithm files were changed.

## Evidence

All generated evidence is under `output/simulation/simplified_20261202_verified/` (not committed).

- New simplified tests: **4 passed**, including actual MuJoCo initialization/object preservation, both active-side choices, bimanual initialization, first reference equality, both measured releases, exact two-second observation, no reset, and forbidden Approach/Retreat calls.
- Focused suite: **53 passed**. Command: `PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .conda/bin/python -m unittest test_simplified_pipeline test_bimanual_placement test_simulation_object_approach test_continuous_branch test_default_approach_retreat test_simulation_placement_retry test_release_aware test_simulation_visuals -v`.
- Full suite: **1005 tests, 102 skipped, 2 failures**, no errors (`unit_suite_final.log`). Command: `PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .conda/bin/python -m unittest discover -s tests -v`.
- Both failures reproduce on baseline: `test_nominal_hardware_placement.CompiledNominalTests.test_real_calibrated_model_selection_and_complete_plan_without_physics` finds no selected candidate; `test_task1_active_pipeline.ActiveLauncherTests.test_explicit_one_command_routes_real_components_without_prompts` returns 2 instead of 0. The exported baseline suite additionally has a fixture-audit path-escape error caused by its symlink to checkout fixtures, plus three extra path-dependent skips; these are export limitations, not implementation regressions.
- Whole-tree Ruff lint and `python -m compileall -q src tests`: passed. All changed files pass format check. Whole-tree format check still reports **8 unchanged pre-existing files**, also reported by baseline.
- Required quick gate: attempted with `PYTHONPATH=src PYTHON_BIN=.conda/bin/python ADA_GRASP_CTRL_RELEASE_GATE_ROOT=<absolute fresh root> bash script/run_release_gate.sh quick`. Shadow produces 100 results: 68 success, 4 failure, 21 invalid initialization, 7 solver degraded, 0 execution errors. Its golden comparison fails on both baseline and current; **all 100 per-sample classifications are identical between them** (`quick_gate_comparison.json`). Golden data was not changed. The gate stops before Allegro/LEAP. Earlier harness attempts exposed a relative-output-root issue and ambient ROS Python 3.12 import contamination; fresh absolute-root/isolated-PYTHONPATH runs resolved those setup issues.

## Simulation batch

`batch_results.json` and `batch_results.csv` record input identity/validity, dimensions, actual selected mode, endpoint/planning/release/completion outcomes, physical diagnostics, timing and failure reason. Each episode also retains its original source hashes, reviewed plan, selection/retry reports, physics/force logs and execution report when execution started.

| Primary cohort | Scenes | Plan accepted | Release 1 completed | Release 2 + observation completed |
| --- | ---: | ---: | ---: | ---: |
| Actual single-arm | 10 | 10 | 10 | 10 |
| Requested bimanual | 10 | 9 | 7 | 6 |

All 20 initial physical scenes passed the incumbent initial collision and settled-table checks; **no invalid scene exclusions** were needed. Objects span approximately 0.074–0.499 m across their dimension components. Single-arm cases used automatic mode selection with both arms enabled. Bimanual cases used the existing `both_only` option and larger objects.

The original auto cohort selected bimanual operation for three bottle scenes (`03_single`, `04_single`, `05_single`). All three completed and remain in the report as supplementary auto-mode results. Three additional independent scenes (`21_single`–`23_single`) filled the actual single-arm cohort. Thus **23 legitimate episodes are retained**, with no planning/execution failure omitted. The primary actual single-arm modes are nine `left_full` and one `left_three`; right-arm initialization/planning is covered by automated tests.

An initial replay-harness attempt incorrectly restricted enabled arms while loading cached candidates for both sides. Ten immediate configuration failures are retained separately; correcting the harness to `auto` with both enabled fixed that input mismatch without changing the selector.

Unresolved primary bimanual failures:

- `11_both`, `12_both`: Release planning rejects actual object/table penetration, approximately 13.4 and 13.8 mm, under the existing policy.
- `14_both`: all 13 attempted branches fail accepted-Pregrasp full-scene validation because of hand/object penetration. No manipulation or release executes.
- `20_both`: Release 1 completes; Release 2 retains the existing `stage_arrival_timeout`. Observation does not run and motion completion is false.

These were not addressed by altering manipulation algorithms, tolerances, gains or physics. Motion completion is separate from physical outcome: for example, completed jar cases `06_single`–`08_single` have peak lifts below 2 mm. Reports retain lift/contact/slip/speed and final position/orientation errors without inventing a physical-success threshold. Primary planning times range from 4.75 to 53.04 s. Execution time is reported in simulation seconds; total wall time includes loading, planning and logging.

Limit: the batch reuses saved settled scenes, point clouds and native HUGS candidates. Selection, endpoint validation, manipulation planning and physical execution were rerun. HUGS/UOP inference was not rerun for this offline batch.

## Default full-pipeline regression

`regression_comparison.json` contains exact comparisons against separately exported baseline source:

- Single-arm fresh selection/planning/execution completes on both. Candidate, complete schedule, endpoints, **entire physics log and final object pose are identical**. Above-object/Approach and runtime Retreat actually execute.
- Bimanual fresh selection/planning fails at Approach on both. Candidate counts, captured selector reference, all **18 attempted candidate/seed/place branches, effort values and retry order match**. Both report `no_motion_feasible_candidate`.
- An independently saved reviewed bimanual full plan replays on both and fails with `live_collision` during Above-object. Schedule, endpoints, candidate, entire recorded physics log and final object pose are identical. The physical paired regression therefore cannot demonstrate reaching Retreat; paired runtime Release/Retreat remains covered by the passing existing tests. This is an unresolved baseline limitation, not a claimed successful full paired episode.

The existing `SimulationApp` was exercised with a real Viser server on temporary port 8099 because an existing user process occupied 8089 and was preserved. `ui_smoke/ui_report.json` confirms HTTP 200, Pregrasp preview without physics mutation, completed physical execution, stopped physics, retained final scene/force sample, manual Reset to EDITING, and MPC remaining disabled after Reset. Interactive browser/video verification remains with the user.

## Run and inspect

From the repository root:

```bash
.conda/bin/python script/run_dual_grasp_pipeline.py \
  --environment simulation --selector hierarchical --arms auto \
  --grasp-model native_multimode --placement-aware --placement-execute \
  --simplified --output-root "output/simulation/simplified_$(date +%Y%m%d_%H%M%S)"
```

Use the existing interface at `http://localhost:8089`. Close the existing viewer normally before starting another instance. Choose/confirm the scene, select placement orientation and XY, confirm the target, review Playback from 0%, then Execute. The initial displayed robot pose is accepted Pregrasp; only Grasp through Settle is previewed and Release 1/2 are pending. Completed physics stops after observation; keep the page open for inspection/recording. Reset Scene starts a new episode normally. For forced bimanual coverage add `--grasp-mode both_only`.

Representative artifacts, relative to the evidence root:

- Successful single-arm: `single_retry/01_single/` (mug, `left_full`).
- Successful bimanual: `18_both/` (large can, `both_full`); also `13_both/` (milk carton).
- Rejected Pregrasp: `14_both/`; failed Release planning: `11_both/`; Release 2 timeout: `20_both/`.
- Motion completed with negligible lift: `single_retry/06_single/`.

To recreate representative scenes in 8089, use these Scene Builder controls (seed 4), then the listed placement candidate/target XY. This reruns inference and selection; it is not a bit-identical saved-plan loader. Exact input provenance and target rotations remain in each episode's `case.json` and `placement_target.json`.

| Example | Object ID | Scene XY (m) | Scale | Yaw | Placement |
| --- | --- | --- | ---: | ---: | --- |
| Single completion | `core_mug_a3cd44bbd3ba5b019a4cbf5d3b79df06` | 0.45, -0.45 | 0.14 | 0° | P01; XY 0.61858034, -0.23480707 |
| Bimanual completion | `ddg_gd_can_poisson_016` | 0.45, -0.45 | 0.28 | 0° | P00; XY 0.68029591, -0.45221381 |
| Release 2 failure | `ddg_gd_can_poisson_016` | 0.45, -0.45 | 0.267 | 0° | P00; XY 0.54993468, -0.46136040 |

For headless replay of an exact accepted simplified plan, the existing validation script accepts `--simplified --use-plan <episode>/simulation_plan.json`; supply the original target from `case.json`, a fresh output directory, and that case's `*_preflight/pipeline.yaml` via `--config`. This is a validation utility, not a second interactive pipeline.
