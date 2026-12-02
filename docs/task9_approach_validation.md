# Task 9: Cartesian-first simulation approach

Task 9 starts from the completed MPC implementation on top of
`374529620aee2e8ae77c72715286d1fd9f3f3112`, not from a reset checkout. That state is frozen at
`/tmp/ada-stability-complete/src` and as `output/simulation/mpc_stability_20261201_agent/task1.patch` plus its
new regression test. Final state is an uncommitted working tree. No commit/push, hardware execution,
third-party change or concurrent agent edits were performed.

## Changes and scope

- New `pipeline/cartesian_approach.py` first uses the existing Cartesian continuation: linear translation,
  shortest-arc SLERP, 5 mm / 0.03 rad pose resolution, previous-solution IK seeds, existing alternative seeds,
  0.5 rad continuity criterion, exact retained joint branch, and existing soft elbow preference. Motion cost
  stays primary; elbow-down remains feasible. It never snaps to a disconnected endpoint.
- An optional edge callback in `cartesian_carry.continuations` lets this approach check every joint-space edge
  through the existing **full robot/object/table** `EdgePolicy`, at the existing arm-step resolution. Existing
  carry callers and their mathematics/policy are unchanged. Simulation same-hand filtering comes from Task 1;
  hand/object, hand/table, own-arm/hand and opposite-arm checks remain active.
- `simulation_placement.py` calls this helper for the default single-arm `above_object` approach segment. It
  retains `default_approach_path`, its exact selected pregrasp and 0–50 mm existing outward-offset attempts,
  the original finger/pregrasp connector, grasp endpoints, candidate/branch retry and downstream preparation.
  Failed Cartesian continuation uses existing checked RRT-Connect/shortcutting with the **same original
  deadline**, no unchecked fallback or extra retry budget. Planner/IK bugs and cancellation propagate.
- Dense approach timing reuses `planned_stage` accumulated-travel timing. The additive internal
  `continuous_motion_start=1` marker retains the original first hand-preshape edge duration exactly, applying
  dense timing only to the subsequent arm path. The existing validator reconstructs that same timing.
  Finger closing, phase labels, dwell, passive targets and downstream clocks retain their policies.
- This minimal change targets the default single-arm grasp-to-place approach that produced the reported
  regression. The separate online `placement_planner=rrt_connect` workflow, grasp-only endpoint schedule,
  bimanual synchronization and hardware planning remain on their existing routes. No independent bimanual
  Cartesian planner was introduced. MPC Stage 1/2, Extended Stage 2 and Stage 4 code is unchanged by Task 9.

Task 9 source delta is limited to the new helper and `cartesian_carry.py`, `simulation_placement.py`,
`placement_schedule.py`. Tests: new `test_cartesian_approach.py` and the intended method expectation in
`test_simulation_object_approach.py`.

## Frozen-input comparisons

Evidence: `output/simulation/task9_20261201_agent/`, especially `approach_metrics.json`, each `case.json`,
plan, selection report, planning attempts, physics/force/truth logs and execution report. Each before/after
pair retains its candidate, grasp seed, placement target, object pose, initial configuration and planner
settings. Mug and Bottle downstream preparation remains feasible. No inference was rerun.

| Case (grasp branch) | Method before → after | Wrist path m before → after | Endpoint distance m | Path ratio before → after | Largest waypoint joint increment rad before → after | Approach planning seconds before → after |
| --- | --- | --- | ---: | --- | --- | --- |
| Right Mug `right:right_full:c0275`, seed 1 | direct → Cartesian | 0.401449 → 0.393645 | 0.393644 | 1.019826 → 1.000003 | 0.630210 → 0.008377 | 0.0250 → 0.2731 |
| Left Bottle `left:right_three:c0169`, seed 0 | direct → Cartesian | 0.328585 → 0.322189 | 0.322188 | 1.019855 → 1.000004 | 0.640248 → 0.011529 | 0.0192 → 0.2199 |
| Long left Jar `left:right_full:c0233`, seed 1 | RRT → RRT | 3.499372 → 3.499372 | 0.327283 | 10.692191 → 10.692191 | 0.172605 → 0.172605 | 0.9468 → 1.2311 |

These are nominal **reference** samples, including waypoints; waypoint increments are not 25 Hz command
increments. Retained pregrasp endpoint IK position errors are respectively 1.25e-13, 1.36e-15 and 1.20e-15 m;
orientation errors are 5.71e-13, 5.36e-15 and 7.18e-15 rad. Endpoints/branches are not substituted.

Total absolute joint travel J1–J6 (rad) is separately recorded; straighter Cartesian motion is not claimed to
minimize total joint travel:

| Case | Before | After |
| --- | --- | --- |
| Mug | 0.630210, 0.178751, 0.159075, 0.181886, 0.226290, 0.317034 | 0.630210, 0.180945, 0.226459, 0.181886, 0.226290, 0.317034 |
| Bottle | 0.640248, 0.022096, 0.222761, 0.367282, 0.085260, 0.024570 | 0.640248, 0.078172, 0.227025, 0.367282, 0.085260, 0.035885 |
| Jar | 2.223928, 1.476293, 4.138818, 0.917572, 2.040559, 2.986403 | unchanged |

The Jar straight continuation reaches the correct Cartesian pose on a **different** IK branch. It rejects
that disconnected endpoint, retains the original branch and falls back to the original 34-waypoint RRT
schedule. Before/after schedules are exactly equal, including the 75.077271 s Approach. This large excursion
remains unresolved; a straight visual path would not justify changing the selected branch alone.

The former `approach_regression` (`left:right_full:c0298`) remains a **failed plan**, before and after.
All six retained grasp/place branch attempts fail the existing pregrasp finger connector. The first branch's
0–50 mm offset attempts encounter left thumb PP/object penetration of 10.3927–11.0503 mm, exceeding the
unchanged 10 mm pregrasp allowance. This happens before approach search. No physical execution was launched
from this rejected plan, and no changed tolerance or object-specific waypoint was used.

## Physical outcomes

- MPC OFF Mug and Bottle complete the full pipeline before and after. Measured Approach wrist lengths change
  0.406100 → 0.397676 m and 0.331581 → 0.324844 m. These measured values are distinct from the nominal table.
  Changed-plan final object/table support is approximately 0.9998 / 1.0228 N, with target position errors
  16.177 / 18.418 mm. These are measurements, not newly defined success thresholds.
- Jar MPC OFF retains the same physical failure: `live_collision` during Approach, after 2.866728 m measured
  wrist travel. The original long route is not repaired by hiding its collision.
- Changed Mug MPC ON stops during Lift at the existing actual joint-limit overshoot (0.0100616 rad).
- Changed Bottle MPC ON reports **pipeline completed**, but **placement fails physically**. Carry and Stage 4
  retain contacts with no rejected control solves; Place/Settle end without table support, at about 19° object
  tilt. Release 2 ends around 100.79° tilt. During Retreat the object falls off the finite table, reaching
  world Z approximately −494.097 m, with zero table contact. The recorded final target error is 494.068 m.
  No new stop/success gate was added. Pipeline completion is not a successful placement claim.

## Checks and reproduction

The 29-test focused approach/retry/carry run passed (`/tmp/ada_task9_regressions.log`), including sequential
seeding, exact endpoints, intermediate-edge collision rejection, disconnected branches, checked RRT fallback,
soft elbow-down feasibility, cancellation/error propagation and unchanged hand-preshape timing.

From the repository root, use fresh output paths and the maintained environment:

```bash
export PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.conda/bin/python -m unittest discover -s tests -p 'test_cartesian_*.py' -v
.conda/bin/python script/validate_release_aware_simulation.py TARGET FRESH_PLAN --planning-only
.conda/bin/python script/validate_release_aware_simulation.py TARGET FRESH_OFF --use-plan FRESH_PLAN/simulation_plan.json
.conda/bin/python script/validate_release_aware_simulation.py TARGET FRESH_ON \
  --use-plan FRESH_PLAN/simulation_plan.json --mpc --target-force 15
```

Targets (under `output/simulation/`):

- Mug: `transition_placement_20261130_right_on_v1/session/attempt_0001/placement/target_0002`.
- Bottle: `cartesian_validation_20261201/bottle_verified_plan` (retained c0169, not the older c0127).
- Jar: `squeeze_cases_20261201_171750/attempt_0011/placement/target_0002`.
- Rejected regression: `manual_20261130_200850/attempt_0013/placement/target_0032`; use `--retry --planning-only`
  to exercise its existing bounded branch retry rather than substituting a candidate.

For the baseline comparisons, the exact same commands use `PYTHONPATH=/tmp/ada-stability-complete/src` and
explicit `ADA_GRASP_CTRL_DATA_ROOT`, `ADA_GRASP_CTRL_ASSET_ROOT`, `ADA_GRASP_CTRL_OUTPUT_ROOT` pointing to the
current repository/data/assets/output. Planning was run serially for the Mug/Bottle comparisons. These are
single-run timings, not a performance guarantee. `approach_metrics.json` uses the existing
`script/analyze_cartesian_carry.py` analyzer with its phase list set to `above_object, pregrasp`.

## Final repository verification

The final full suite ran **952 tests: 859 passed, 90 skipped, 3 failed, zero errors**. All three failures also
occur on untouched HEAD: obsolete fingertip-HUD wording in `test_dual_mujoco_web`, and no feasible candidate
in the two nominal hardware placement fixtures. Full test identities and baseline reproduction evidence are
listed in [the MPC validation report](mpc_native_stability_carry_validation.md#final-verification-and-retained-artifacts).
The focused Task 9 run passed all 29 tests; the focused MPC run passed all 113 tests.

Ruff lint, `python -m compileall -q src tests` and `git diff --check` pass. Full Ruff format checking reports
eight unchanged pre-existing files; all task Python files pass formatting. The required bundled quick gate
fails the existing Shadow classification inventory (68 success, 4 failure, 21 invalid, 7 degraded, no execution
errors) and stops before Allegro/LEAP. No baseline, classification expectation or tolerance was changed.

Logs are retained in `output/simulation/mpc_stability_20261201_agent/verification/`. Both evidence roots
include `verification_manifest.json` with final source hashes and artifact hashes; this task also retains
its planning, physics and metrics harnesses. Final state remains uncommitted at HEAD
`374529620aee2e8ae77c72715286d1fd9f3f3112`. No hardware execution or remote push was performed.

The nominal Mug/Bottle paths improve, but the long Jar route and rejected saved regression remain unresolved.
The MPC ON physical failures above are retained as failures, including the Bottle whose pipeline completes
while the object falls. Task 9 does not establish stable MPC placement.
