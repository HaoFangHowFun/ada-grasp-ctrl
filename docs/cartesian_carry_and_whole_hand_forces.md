# Continuous Cartesian carry and whole-hand simulation forces

Implementation and validation: 2026-12-01, based on `34a3a7b363e5321939a8c0a35e80dd47abd72a47`.
No commit/push, ROS launch, hardware motion, viewer takeover, physics tuning or tolerance changes.
The two pre-existing untracked task documents were preserved.

The default single-arm simulation now plans sampled Cartesian Lift/Reorient/Transport/Place, retains
alternative Place branches, prefers elbow-up alternatives within a candidate, and displays actual whole-hand,
object/table and robot/table contacts. The right mug **MPC OFF completes placement and retreat**. The bottle
requires a different retained candidate. Its new nominal path is nearly straight, but **the bottle MPC ON
episode tips after release**, and three instrumented ON/OFF episodes encounter the unchanged measured-state
planning bounds before Retreat. This is not a claim of successful MPC ON grasp-to-place or a dynamics fix.

## Implementation

- `pipeline/cartesian_carry.py`, `pipeline/simulation_placement.py`: reuse shortest-arc SLERP from the existing
  paired helper, 5 mm / 0.03 rad pose spacing, the 0.5 rad adjacent-joint continuity criterion, and bounded
  `solve_arm_ik`. Lift preserves the configured world-Z height and optional inward-offset target. Reorient
  targets the nominal lift translation. Place continues backward from the authoritative accepted Place
  configuration and reverses that path for execution. Settle retains exact Place.
- Continuation starts with the previous solution, tests existing seeds at the first sample and when a lane
  fails, and retains distinct viable lanes (at most the existing six seed alternatives). Duplicate solutions
  use absolute 1e-5 rad numerical equivalence, without angle wrapping. Transport must reach the retained
  Preplace solution under that same equivalence; its exact stored q56 replaces only the final sample, and
  the actual resulting edge is checked. No Cartesian-pose-only branch connection is accepted.
- Every Cartesian joint edge is sampled with the existing 0.01 rad arm command step and static robot/table
  carry policy. The complete scheduled reference is checked again through the existing validator. FK error
  metrics are diagnostic only. This is finite sampling, not proof of exact continuous Cartesian motion or
  object-aware collision certification for Cartesian carry.
- Only Transport can fall back to existing checked direct/RRT-Connect/shortcut arm planning. Its isolated
  `PlanningScene` includes the nominal attachment `inverse(T_world_wrist_squeeze) @ T_world_object_source`,
  actual object/table geometry, intended Squeeze contact pairs and the existing support/contact policy.
  Static robot/table checks are also retained. RRT and shortcuts use the same policy and the existing 3 s
  budget, 5000 iterations, 0.20 rad extension and 0.05 s shortcut budget; sampling is bounded by the existing
  command step. There is no unchecked fallback. All accepted saved-scene cases below use Cartesian Transport;
  the fallback contract is covered by tests, not claimed as exercised physically.
- `placement/feasibility.py`, `grasp_selection/hierarchical.py`, `grasp_selection/multi_arm.py`,
  `pipeline/placement_preview.py`: the opt-in simulation endpoint gate retains distinct feasible Place
  solutions. Candidate order is still mode priority, then each candidate's original minimum grasp effort;
  posture changes only its internal branch order. Repeated grasp branches are deduplicated only when their
  stage endpoints and all Place alternatives agree. The first feasible branch wins and is cached. The selected
  placement metadata and published endpoint hashes name that branch. No inference is rerun. Unexpected solver
  errors and cancellation propagate; expected motion infeasibility uses `CandidatePlanningFailure`.
- `robot_environment/posture.py`: the exported URDF **J2, J3, J5 joint origins** are shoulder, elbow and wrist.
  Pinocchio world positions agree with MuJoCo joint anchors on both mounted arms in a real-model test. The
  preference is squared joint displacement plus **4 rad²/m² × max(0, −h)²**. A 0.25 m low elbow adds 0.25 rad²;
  an otherwise equal elbow-up branch has no penalty. Coincident shoulder/wrist uses the shoulder projection,
  without rejection. Continuation motion cost remains primary. Elbow-down remains feasible.
- `pipeline/placement_schedule.py`: an opt-in `continuous_motion` marker reuses the paired accumulated-travel
  timing policy once per stage; dense samples do not each incur the 2.2 s minimum. Existing default callers and
  legacy saved plans retain their timing. The pending-tail validator reconstructs the same timing. Both MPC
  modes use the same nominal waypoints. The existing `runtime_stage`, `reference` → `stage_reference`,
  `Episode.step` → scheduled controller chain was verified: Stage 4 receives the sampled multi-waypoint
  reference, whose FK defines its pose target. It does not recreate an endpoint-only Place shortcut.
  All 51 actual bottle Place MPC samples exactly equal the recorded 31-waypoint runtime reference
  (`stage4_reference_comparison.json`, maximum joint difference zero).
- `contact/mujoco_adapter.py`, `contact/simulation_forces.py`, `pipeline/simulation_executor.py`,
  `pipeline/simulation_ui.py`: MPC and display share the authoritative body-membership helper. A separate
  simulation snapshot retains every compressive contact position and world resultant. Blue is hand-on-object,
  green table-on-object, red table-on-robot. Scalar normal sums remain distinct from resultant norms. All
  classes have one physics timestamp. OFF sampling does not depend on `begin_mpc`. Sampling never advances
  physics. Invalid data produces UNAVAILABLE, not zero.
- The existing viewer cadence/master control remains; three class toggles default ON. Pooled marker/arrow
  handles clear disappeared contacts and reset/error state. Hiding arrows does not change the four live HUD
  totals. MPC target/OFF is explicit. Hardware `ForceSnapshot`, ten fingertip groups, tactile interpretation
  and renderers are unchanged. Table loads are display-only and never enter control or completion logic.
- `script/validate_release_aware_simulation.py` now saves simultaneous class totals, same-time MPC-equivalent
  observations, actual 10 Hz MPC records, sensing-surface totals, contact vectors and optional exact joint-bound
  failure diagnostics. `script/analyze_cartesian_carry.py` measures saved reference and actual motion. Tests
  added: `test_cartesian_carry.py`, `test_simulation_forces.py`; existing approach, retry and simulation physics
  fixtures were updated only for the new FK/snapshot interfaces.

Hardware planning, bimanual planning/control, the separate `rrt_connect` route, controller formulation,
10 Hz cadence, warm start, soft deadline, stages 1–4, approach search, release policy and adaptive retreat
algorithm remain unchanged. No new CLI flag or dependency is needed.

## Saved-scene evidence

All current evidence is under `output/simulation/cartesian_validation_20261201/`. Original artifacts were not
edited. `case.json`, `simulation_plan.json`, `physics.jsonl`, `truth.jsonl`, `force_evidence.jsonl`, boundary NPZs
and execution reports identify each replay. `metrics_final.json`/`metrics_paired_final.json` contain per-phase
nominal and measured displacement, length, ratio, lateral/orientation errors, six-joint travel, adjacent steps,
elbow scores and force statistics. The latter uses the final ON/OFF pair. These are independent replays, not
the original interactive measurements.

Original bottle: `squeeze_cases_20261201_130047/attempt_0003/placement/target_0017`, `left:right_three:c0127`.
The original accepted endpoint and all distinct retained alternatives fail backward Place continuation at
approximately 9.7–10% of its upward path. This bounded solver result does not establish global infeasibility.
Final retry order (`bottle_verified_plan/planning_attempts.json`):

| Candidate | Grasp seed | Place seed | Result |
| --- | ---: | ---: | --- |
| c0127 | 0 | 0 | Place continuation rejected |
| c0127 | 0 | 1 | Place continuation rejected |
| c0127 | 0 | 4 | Place continuation rejected |
| c0127 | 4 | 1 | Place continuation rejected |
| c0127 | 4 | 5 | Place continuation rejected |
| c0127 | 4 | 4 | Place continuation rejected |
| c0169 | 0 | 5 | Accepted through Settle; Cartesian Transport |

The retained original candidates were reused. The final invocation spent 4.675 s in endpoint selection,
3.275 s in seven branch attempts, 7.950 s total; the accepted branch took 0.581 s preparation. The historical
plan records 0.333 s preparation, without comparable full selection timing. Initial validation before
deduplication tried 13 combinations; its final schedule and exact endpoints equal the seven-attempt result.
`bottle_verified_plan` also reproduces that identical schedule after final branch-equivalence checks.

Nominal bottle comparison (reference ticks plus every stored waypoint; endpoint/FK numerical residuals can
cause tiny differences from the earlier diagnosis's sampling):

| Phase | Old → new duration s | Old → new FK length m | Old → new length/displacement | Old → new maximum line deviation mm | Old → new orientation error rad |
| --- | --- | --- | --- | --- | --- |
| Lift | 4.659 → 5.078 | 0.150936 → 0.150001 | 1.00624 → 1.000007 | 7.263 → 0.008 | 0.01645 → 0.000030 |
| Reorient | 13.572 → 2.200 | 0.057746 → 0 | undefined | 27.868 → 0 | 0.08165 → 0 |
| Transport | 46.270 → 13.440 | 0.776392 → 0.246631 | 3.14808 → 1.000029 | 281.032 → 0.022 | 0.33173 → 0.000094 |
| Place | 40.752 → 5.063 | 0.627013 → 0.150001 | 4.18009 → 1.000009 | 294.832 → 0.023 | 0.72062 → 0.000107 |

Requested translation is 0.15 m Lift, zero Reorient, 0.246624 m Transport, 0.15 m Place. Candidate changed, so
these improvements are not attributed solely to changing interpolation on c0127. New approach/pregrasp/grasp/
squeeze durations are 10.703/5.011/2.2/2.2 s; Settle remains 0.5 s. No dense-edge dwell multiplication occurred.

| Phase | Old → new J2 total travel deg | Old → new J3 total travel deg | Old → new largest waypoint step rad |
| --- | --- | --- | --- |
| Lift | 18.444 → 21.733 | 1.713 → 1.562 | 0.3473 → 0.01431 |
| Reorient | 0.111 → 0 | 16.531 → 0 | 1.0264 → 0 |
| Transport | 119.010 → 15.160 | 201.552 → 36.380 | 3.5177 → 0.03307 |
| Place | 88.337 → 16.514 | 177.462 → 5.916 | 3.0973 → 0.02646 |

Largest adjacent **25 Hz reference samples** are separately recorded; they are about 0.003 rad, unlike
stored waypoint steps. Old Transport elbow height crosses from +0.298 to −0.296 m; new Transport remains
+0.304 to +0.378 m. New nominal carry has zero negative-height penalty. This is descriptive, not a new gate.

| Physical replay | Measured carry and force | Final outcome |
| --- | --- | --- |
| `bottle_baseline`, original plan, ON 15 N | Native completion 15.001838 N at 22.860 s; Transport mean 14.9753 N. Wrist Transport 0.776765 m, max lateral error 277.787 mm. | Existing Place failure `live_joint_limit_overshoot=0.012440520301069395`; descent incomplete. |
| `bottle_on_final`, new plan, ON 15 N | Native completion 15.122438 N at 22.580 s; Transport mean 14.9929 N. Measured Transport 0.247279 m / 7.797 mm lateral error; Place 0.117388 m / 14.975 mm, orientation error 0.21317 rad. Hand contacts persist through carry. | Reaches Settle/Release 2, then Retreat planning rejects `left_pinky_CMC=-2.136748134574636e-6` rad. Object tips after release: support-face tilt 103.473°, target error 56.176 mm. **Placement failed.** |
| `bottle_off_final`, same new plan, OFF | Transport mean 16.6136 N; wrist Transport 0.247285 m / 7.780 mm lateral error; Place 0.146049 m / 4.103 mm. | Reaches Release 2, then Retreat planning rejects `left_pinky_CMC=-1.0049945185460713e-6` rad. Final support 1.013 N, tilt 0.225°, target error 18.522 mm. **Pipeline incomplete.** |
| `mug_on`, right c0275 seed 1, ON 15 N | Native completion 15.060505 N; Cartesian Transport, airborne table total zero. | Reaches Release 2; Retreat rejects `right_pinky_CMC=-1.8022619457016872e-6` rad. Final supported upright, target error 53.037 mm. **Pipeline incomplete.** |
| `mug_off`, byte-identical mug plan, OFF | Cartesian carry, retained contacts; final Retreat has zero hand load and 0.9998 N table support. | **Completed**, including release/return. Final support-face tilt 0.000262°, target error 16.991 mm. |

The three Retreat failures exceed the unchanged **1e-6 rad planning-copy allowance**, distinct from the
baseline's **0.01 rad live measured-physics allowance**. Joint/call-stack evidence is in
`joint_validation_failures.jsonl`. No threshold was widened. Actual MPC Place is shorter and deviates from
nominal; a straight planned reference does not guarantee straight measured motion or stable placement.

Bottle final ON/OFF use the identical plan SHA-256
`d6632064ec93a9d6268ed0477aa96d5e5ff556c6f3c4eeb09b07d96f231bce0c`; baseline is
`be53b240b78eb3fe8345d01a9eeebf24ad11faaee8e5476a3f7e07b67f50ca9f`.
Mug ON/OFF share `44750b4d4a6b35443a4fac13e3365511227359aed4b4fa73a5629f9a6fee5a40`.

The former left approach regression was retried from its saved candidates in `approach_regression` and still
has no checked approach; no physical run was authorized from that rejected plan. Existing release tests pass.

## Contact evidence

At new bottle native completion, the actual left thumb DP contributes **2.330304 N**, thumb elastomer
4.680150 N, index elastomer 2.954842 N and middle elastomer 5.157143 N. Whole-hand total is **15.122438 N**;
the old sensing-surface total is **12.792134 N**. Simultaneous table load is 0.898627 N and robot/table load
zero. Table loads are not added to the hand force target. The baseline replay's 15.001838 N is its own
measurement; original interactive native completion remains the separately documented 15.014292 N.

Across saved force samples, display hand totals equal same-time MPC-equivalent observations within
3.56e-15 N; actual 10 Hz MPC samples agree to the same floating-point scale. No sampling failures occurred.
Table load is zero during bottle/mug Transport, and becomes nonzero on actual support. Bottle ON has zero
table force at Settle, consistent with its incomplete measured descent, then contacts the table during release.
No real robot/table collision was induced; red vectors, arm/hand classification, tangential components and
reversed geom order are tested synthetically. Real MuJoCo contact fixtures also cover both geom orders and
non-sensing palm/distal loads. Viewer pooling, disappearance, class/master toggles and reset are tested with
a mocked server; no interactive screenshot or live 8089 smoke test was performed.

![Nominal and measured wrist paths and simultaneous live force totals](../output/simulation/cartesian_validation_20261201/path_force_evidence.png)

![Actual native-completion contact positions and force vectors](../output/simulation/cartesian_validation_20261201/native_contact_evidence.png)

## Checks

- Focused regression: **98 tests, 4 skipped, no failures**. Final **15-test** continuation/contact/approach/retry
  subset also passes, including an identical-FK/wrong-joint-branch rejection. Logs are under `checks/`.
- Full discovery: **930 tests, 101 skipped, 2 failures**. Both remaining failures reproduce on a read-only
  untouched-HEAD module overlay: `test_nominal_hardware_placement.CompiledNominalTests.test_real_calibrated_model_selection_and_complete_plan_without_physics`
  and `test_task1_active_pipeline.ActiveLauncherTests.test_explicit_one_command_routes_real_components_without_prompts`.
  Earlier discovery exposed old fingertip snapshot assertions; those tests now use the new simulation contract.
- `compileall -q src tests script`, `ruff check src tests script`, changed-file `ruff format --check`, and
  `git diff --check` pass. Repository-wide formatting still reports eight pre-existing unrelated files.
- Maintained quick gate was run with a fresh absolute root. The first attempt inherited ROS Python 3.12
  `pinocchio` in the Python 3.10 environment and failed all samples; this was corrected by explicit `PYTHONPATH=src`.
  Final Shadow runs produce 68 success, 4 failure, 21 invalid initialization, 7 degraded, zero execution errors,
  but fail the repository's expected classification inventory. Untouched-HEAD overlay produces identical
  status/details/message for all 100 inputs (`quick_gate_baseline_comparison.json`). The gate stops at Shadow;
  Allegro and LEAP gate runs were not executed. No baseline or tolerance was changed.

Exact test invocations (maintained interpreter; the existing environment requires Torch before Pinocchio):

```bash
export PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.conda/bin/python -c 'import torch; import unittest; unittest.main(module=None, argv=["unittest", "test_cartesian_carry", "test_simulation_forces", "test_simulation_object_approach", "test_simulation_placement_retry", "test_fingertip_forces", "test_dual_mujoco_simulation", "test_placement_aware_web", "test_dual_mpc_scheduled", "test_dual_mpc_soft_deadline", "test_bimanual_placement", "test_release_aware", "-q"])'
.conda/bin/python -c 'import torch; import unittest; unittest.main(module=None, argv=["unittest", "discover", "-s", "tests", "-v"])'
.conda/bin/python -m compileall -q src tests script
ruff check src tests script
ruff format --check src tests script
PYTHONPATH=src PYTHON_BIN="$PWD/.conda/bin/python" \
  ADA_GRASP_CTRL_RELEASE_GATE_ROOT="$(mktemp -d /tmp/ada-cartesian-gate.XXXXXX)" \
  bash script/run_release_gate.sh quick
```

`ruff` was resolved to `/home/hao-fang/.cache/uv/archive-v0/ybMZaBS9Gm8eIiW3/bin/ruff` in this environment.

## Reproduction

From the repository root, choose fresh output directories; the harness refuses reuse. The first command
replans using saved candidates, not the old plan. Subsequent commands execute the identical newly reviewed plan.

```bash
export PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case_root=output/simulation/squeeze_cases_20261201_130047/attempt_0003/placement/target_0017
run_root="output/simulation/cartesian_replay_$(date +%Y%m%d_%H%M%S)"
.conda/bin/python script/validate_release_aware_simulation.py "$case_root" "$run_root/plan" --retry --planning-only
.conda/bin/python script/validate_release_aware_simulation.py "$case_root" "$run_root/on" \
  --mpc --target-force 15 --use-plan "$run_root/plan/simulation_plan.json"
.conda/bin/python script/validate_release_aware_simulation.py "$case_root" "$run_root/off" \
  --target-force 15 --use-plan "$run_root/plan/simulation_plan.json"
.conda/bin/python script/analyze_cartesian_carry.py "$run_root/metrics.json" "$run_root/on" "$run_root/off"
```

For the original-plan baseline, use `--use-plan "$case_root/simulation_plan.json"` and another fresh output.
The mug source is
`output/simulation/transition_placement_20261130_right_on_v1/session/attempt_0001/placement/target_0002`.
The previous approach source is
`output/simulation/manual_20261130_200850/attempt_0013/placement/target_0032` (`--retry --planning-only`).
All physical outcomes must be read from `execution_report.json`; a harness process exit alone is not success.

After the user restarts their own interactive process, the unchanged command is:

```bash
.conda/bin/python script/run_dual_grasp_pipeline.py \
  --environment simulation --selector hierarchical --arms auto \
  --grasp-model native_multimode --placement-aware --placement-execute \
  --output-root "output/simulation/cartesian_carry_$(date +%Y%m%d_%H%M%S)"
```

The existing target-force setting and interaction flow remain. Hardware deployment, both-hand MPC and measured
joint-limit/contact dynamics remain separate work.

## Viewer freeze correction (2026-12-01)

The first interactive run exposed a display regression missed by the mocked viewer checks above.
`SimulationForceOverlay` assigned a tuple to `ArrowsHandle.colors`; the installed Viser setter requires a NumPy
array and raised `AttributeError: 'tuple' object has no attribute 'dtype'`. Its atomic context did not unwind on
that exception, leaving the outgoing message buffer's atomic counter at one. Physics continued while robot
transforms and status messages remained frozen. Repeated Execute clicks therefore appeared ineffective.

The overlay now assigns `np.uint8` colors and contains rendering exceptions inside the atomic context so it exits
normally before forwarding the failure to the existing application display-error boundary. Failed overlays are
hidden. No controller, stage, physics, or third-party dependency was changed for this correction.

A regression using a real Viser server on an OS-assigned port checks color changes, pooled-contact reuse, atomic
counter recovery after an injected rendering exception, and subsequent successful rendering. The focused
`test_simulation_forces` and `test_fingertip_forces` run passed **21 tests**. This tests actual server handles and
buffer state, not browser rendering or WebSocket reception. The completed log is retained as
`checks/viewer_freeze_fix_tests.log` under the validation evidence root. Ruff, formatting, syntax compilation,
and whitespace checks were repeated for the correction.

The user's `squeeze_cases_20261201_143220/attempt_0001/placement/target_0015` run actually moved through carry and
placement, then ended in `stage_arrival_timeout` during Release 2 while waiting for arrival. That execution
failure is separate from the frozen display; this correction does not claim to resolve it. Restart the Python
viewer process once to load the fix and clear its old atomic state, then reload the browser. Browser refresh or
Execute alone cannot clear an already stuck server.

## Force HUD layout and thumb/table diagnosis (2026-12-01)

The replacement simulation HUD had incorrectly moved the original upper-left panel to the lower right and made
all totals white. It now restores the upper-left location and matches the three arrow class colors: blue for
both whole-hand totals, green for object/table, and red for robot/table. An isolated Chrome/Viser smoke with
synthetic contacts visibly renders all three arrows and the colored panel without JavaScript exceptions.
The real-Viser regression also verifies the WebSocket payload received after a render failure: visible arrows,
updated nonzero geometry, and the HUD. The focused contact suites still pass 21 tests; changed-file Ruff and
formatting, compileall, and whitespace checks pass.

Arrow visibility must be distinguished from force availability. The application intentionally clears the
overlay in error/canceled/editing states. Per-contact arrows are smaller than the old per-finger aggregates
(default scale 0.01 m/N), and inward arrows can be occluded by opaque object/robot geometry. The isolated browser
smoke does not prove visibility at every camera pose in the user's physical scene. No force direction or
position was changed to make an occluded arrow appear elsewhere.

The newer run `squeeze_cases_20261201_144151/attempt_0001/placement/target_0011` stopped in Release 2, before
Retreat started. Its fixed-arm full-open goal had 18.762 mm thumb/table penetration. The existing coordinated
release fallback accepted a 10 mm upward wrist displacement because the inherited hand/table collision rule
allows up to 10 mm penetration, leaving approximately 8.762 mm nominal overlap. Actual physics first recorded
left thumb DP/table contact at simulation time 79.160 s, with maximum recorded penetration 0.507 mm. The physical
table resists the commanded overlap; geometric acceptance does not mean a contact-free release.

Correction to the earlier diagnosis: the final arrival failure was not the finger threshold. The last hand
error was 0.126691 rad, within the existing Release 2 allowance of 0.15 rad; arm error was 0.015321 rad, above
0.01 rad. The preceding `143220/.../target_0015` run likewise had 0.016411 rad arm error and 0.125644 rad hand
error with the same thresholds. The HUD correction does not resolve this motion failure. No collision
tolerance, arrival threshold, release semantics, or physical parameter was changed in this follow-up.

The subsequently approved stricter simulation Release/Retreat table policy and lower-bound planning-copy
accommodation are documented separately in [simulation_tail_table_policy.md](simulation_tail_table_policy.md),
including successful return-to-initial replays and residual physical contact.
