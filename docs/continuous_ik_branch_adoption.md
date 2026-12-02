# Simulation: adopt forward Cartesian IK endpoints

The default single-arm simulation grasp-to-place planner now adopts a connected forward IK solution when
it reaches the required Cartesian pose, even if its joint angles differ from the previously selected
Pregrasp or Place branch. Subsequent endpoints are rebuilt from the adopted configuration. This supersedes
the fixed-endpoint-branch restriction described in the earlier Task 9 report.

Implemented on the existing uncommitted MPC/Task 9 tree at HEAD
`374529620aee2e8ae77c72715286d1fd9f3f3112`; the pre-change source is retained at
`/tmp/ada-continuous-branch-baseline/src`. No commit, push, hardware motion, dependency or submodule change.
The two unrelated untracked task notes and the existing Jar A/B preview are preserved.

## Behavior and source scope

- `cartesian_approach.py`: continuation targets the required hand pose without requiring equality to the
  old endpoint joint vector. Previous-solution seeds, branch-step checks, soft posture preference,
  full-scene edge validation and the existing checked RRT fallback remain.
- `nominal_placement.py`: an optional simulation-only callback adopts the actual Approach endpoint **before**
  checking its Pregrasp connector. Existing 0–50 mm outward offsets remain. Callers without the callback,
  including hardware and the separate RRT workflow, retain the original behavior.
- New `continuous_branch.py`: continue from the adopted approach to the original accepted Pregrasp, Grasp
  and Squeeze hand poses; preserve the selected finger endpoints. Both the continuous arm connection and
  the actual commanded joint-linear finger/arm connector are checked. These short grasp phases retain
  their existing joint-linear timing policy, rather than introducing a new finger-motion schedule.
- `simulation_placement.py`: Lift and Reorient start from the resolved Squeeze. Transport then continues
  forward to the requested Preplace pose, and Place continues forward from there to its requested hand pose.
  Neither step must match the old Place joint branch. The attached object and existing full-scene policy
  validate these new paths. A failed forward route can use the existing backward-Place/checked-RRT route;
  its actual Transport/Place edges are checked under the same attachment policy, so it cannot bypass a
  forward collision rejection. No collision threshold, geometry, force target or solver objective was changed.
- `placement_preview.py` and `bind_plan()`: publish resolved stages, held state, Place, effort and posture
  consistently in the selection report, endpoint preview and execution plan; file hashes are computed after
  publication. Standalone saved-branch replays also refresh the nested hierarchical selection. Original seed
  indices remain provenance; `resolved_branch.endpoint_resolution` records the original endpoints and effort.
  Actual final joints are authoritative in `stages`, `placement`, `nominal_endpoints` and the schedule.

Scope remains the default single-arm simulation grasp-to-place route. The separate `rrt_connect` workflow,
bimanual and hardware planning remain on their existing paths. Native MPC, Extended Stage 2, Stage 4,
command clocks, friction, contact physics, release/retreat checks and success definitions are unchanged.
Old plans are not silently regenerated when loaded for execution; newly prepared plans use the new policy.

## Jar: why the old selection flipped

The saved selector had already found the nearby branch: seeds 0 and 5 produced the same Pregrasp as the
forward Cartesian solution, to about `4e-14` rad. Its grasp effort was `0.351273 rad²`. Four subsequent
Carry attempts failed to connect to retained Place branches within their search budgets, with cross-arm
and object collision diagnostics among the attempts. Selection then accepted seed 1, with grasp effort
`34.774097 rad²`, producing the long flipped approach. Thus changing only the initial IK seed or distance
weight would not address this case.

With forward endpoint adoption, a fresh complete selection replay selects the same Jar candidate
`left:right_full:c0233`, seed 5, on its **first** full-motion attempt. Approach, Transport and Place all use
Cartesian continuation. The selection, hierarchical report, endpoint preview and execution plan contain
identical resolved Place joints. The fixed-old-seed replay also succeeds by replacing that branch with the
same nearby solution; this distinguishes actual adoption from merely selecting a different input candidate.

## Frozen-input comparisons

Evidence root: `output/simulation/continuous_branch_20261201_agent/`.
`comparison_metrics.json` uses the maintained `script/analyze_cartesian_carry.py` analyzer and separates
nominal reference samples from measured MuJoCo poses. Baselines are the preceding Task 9 artifacts, with
the same candidate, object state and requested placement. The saved plans retain explicit ratio-2 squeeze
references. These results do not validate the automatic ratio-1 default or retune it.

| Approach measurement | Jar before | Jar after |
| --- | ---: | ---: |
| Nominal hand path length | 3.499372 m | 0.327284 m |
| Straight-line endpoint distance | 0.327283 m | 0.327283 m |
| Nominal path / endpoint distance | 10.692191 | 1.000003 |
| Approach duration, excluding final dwell | 75.077271 s | 8.888825 s |
| Largest adjacent arm waypoint increment | 0.172605 rad | 0.008919 rad |
| Measured path length | 2.866728 m, then collision stop | 0.330681 m, Approach completes |

The geometry-only continuation report measures `0.327283 m`; the table samples the actual timed reference,
including 25 Hz ticks and exact waypoints, hence the small numerical difference.

Jar's new endpoint residuals relative to the preserved accepted grasp poses and requested Place pose are
at most `4.59e-14 m` and `3.07e-13 rad`. Transport has a nominal path ratio `1.000003` and no fallback is used.
The final full-selection plan's maximum waypoint difference from the fixed-seed replay is `2.38e-11 rad`.
This is numerical branch equivalence, not a claim of byte-identical trajectories across different seeds.

Mug and Bottle retain their already-short approaches: nominal lengths `0.393645 m` and `0.322189 m`, with
measured lengths `0.397676 m` and `0.324844 m`. Their downstream planning remains feasible and MPC OFF
execution completes. Final target position errors are `16.635 mm` and `17.860 mm`; final orientation errors
are `3.046°` and `0.133°`. These are measurements, not new success thresholds.

The original rejected `c0298` regression still fails its Pregrasp finger connector at all six existing
outward offsets: thumb/object penetration remains approximately `10.393–11.050 mm`, above the unchanged
10 mm allowance. No plan from that rejected case was executed.

## Physical limitations remain

- Jar MPC OFF completes Approach and proceeds through Release 2, then the existing Retreat separation check
  rejects increased penetration/recontact. The object is not correctly placed: final position error is
  `53.948 mm`, orientation error `102.584°`, and maximum object-origin vertical rise is only `1.032 mm`.
- Jar MPC ON at 15 N also reaches Release 2, then Retreat search times out with retained hand/object contacts.
  There are 667 recorded MPC steps, one rejected control solve under the unchanged policy, and a peak measured
  hand normal force of `101.537 N`. Final position error is `54.605 mm`, orientation error `91.177°`, and maximum
  object-origin vertical rise is `19.336 mm`. This is not a successful grasp-and-place result.
- Correction to the interim verbal description of Jar "tipping later": its initial bottom-normal tilt is
  already `98.295°`. The MPC OFF final tilt is `98.321°`; these data show failure to lift/reorient/place the
  initially sideways object, not evidence that it newly tipped during this run. Target-relative orientation
  error and measured vertical rise are recorded in each `placement_outcome_detail.json`.

The branch/approach problem is improved; grasp retention and final physical placement are not established.
No release checks or acceptance criteria were weakened to turn these outcomes into successes.

## Checks and reproduction

The pre-change 18-test approach/carry/retry suite passes. The final focused suite passes all 24 tests,
including adoption without endpoint snapping, continuous publication through Pregrasp/Grasp/Place,
full-scene rejection on forward and fallback paths, cancellation, unchanged frozen joints and
artifact-hash consistency. A broader 48-test run has only the previously reproduced hardware
selection fixture failure; MPC stage mapping and numerical tests in that run pass.

From the repository root, with the maintained Python 3.10 environment:

```bash
export PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.conda/bin/python -m unittest test_continuous_branch test_cartesian_approach test_cartesian_carry \
  test_simulation_object_approach test_simulation_placement_retry -v
PYTHONPATH=src .conda/bin/python -m unittest discover -s tests -v
.conda/bin/python -m compileall -q src tests
/home/hao-fang/.cache/uv/archive-v0/ybMZaBS9Gm8eIiW3/bin/ruff check src tests script
PYTHON_BIN="$PWD/.conda/bin/python" \
  ADA_GRASP_CTRL_RELEASE_GATE_ROOT=FRESH_GATE_ROOT bash script/run_release_gate.sh quick

PYTHONPATH=src .conda/bin/python script/validate_release_aware_simulation.py TARGET FRESH_PLAN --planning-only
PYTHONPATH=src .conda/bin/python script/validate_release_aware_simulation.py TARGET FRESH_SELECTION --retry --planning-only
PYTHONPATH=src .conda/bin/python script/validate_release_aware_simulation.py TARGET FRESH_OFF \
  --use-plan FRESH_PLAN/simulation_plan.json
PYTHONPATH=src .conda/bin/python script/validate_release_aware_simulation.py TARGET FRESH_ON \
  --use-plan FRESH_PLAN/simulation_plan.json --mpc --target-force 15
```

Targets are recorded in each `case.json`; Jar is
`output/simulation/squeeze_cases_20261201_171750/attempt_0011/placement/target_0002`.
The physical runs use `jar_v1`, `mug_plan`, `bottle_plan`; final live selection is `jar_selection`.
The later fallback guard does not affect these runs: all use successful forward continuation. The final
selection/hash regression covers the subsequent metadata publication cleanup. Exact source and evidence
hashes are retained in `verification_manifest.json`, with reproduction scripts and validation logs.

Final full-suite result: **958 tests, 865 passed, 90 skipped, three pre-existing failures, zero errors**.
The failures are the same independently reproduced baseline failures documented in
[the MPC validation report](mpc_native_stability_carry_validation.md#final-verification-and-retained-artifacts):

- `test_dual_mujoco_web.SimulationWebTests.test_preview_execute_hold_reset_same_server_and_passive_editor`
  expects obsolete fingertip-HUD text.
- `test_hardware_placement_integration.HardwarePlacementIntegrationTests.test_one_viewer_target_planning_packet_preview_and_readonly_execution_gate`
  has no feasible selection in its baseline fixture.
- `test_nominal_hardware_placement.CompiledNominalTests.test_real_calibrated_model_selection_and_complete_plan_without_physics`
  has no selected candidate in its baseline fixture.

Ruff lint, compileall, formatting of all nine changed/new Python files, and `git diff --check` pass. Full
repository formatting still reports eight unchanged pre-existing files. The fresh quick gate at
`/tmp/ada-continuous-branch-quick-20261201` again fails Shadow's retained expected-classification inventory:
68 success, 4 failure, 21 invalid initialization, 7 degraded, zero execution errors. It stops before Allegro
and LEAP. No baseline or tolerance was changed; this is not a passed release gate.

All final logs are copied into the evidence root's `verification/` directory. `followup.patch` is relative
to the preceding dirty implementation, not to clean HEAD. Source hashes confirm that MPC controller and
simulation executor files are byte-identical to this follow-up's starting state.
