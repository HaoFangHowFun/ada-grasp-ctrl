# Simulation grasp posture maintenance

Starting HEAD: `7cacd8db17f8d5eb68f9c5d9063bd92a924b20dd`.
The starting working tree already contained mode-aware native completion / timeout-to-Lift
and the preview JSON normalization fix. Both are preserved. No hardware, inference,
commit, push, default squeeze-ratio change, weight tuning or viewer change was performed.
The user additionally authorized suitable Squeeze Ratio changes during acceptance;
all comparisons below keep the ratio identical within each before/after pair.

## Implementation

- `pipeline/mpc_episode.py`: capture an owned, read-only hand-joint vector at the existing
  native termination branch, for full-placement simulation only. Both `native_complete`
  and `native_timeout_lift` use this branch. Timeout remains a timeout, not successful grasp.
- `dual_mpc/controller.py` and `dual_mpc/policy.py`: pass an optional separate reference,
  leaving the scheduled full-joint target and its diagnostics intact. Defaults retain old
  behavior. The reference is only supplied by simulated carry/placement episodes.
- `dual_mpc/grasp_controller.py`: bypass both the contact position mask and Extended Stage 2
  position-weight zeroing when that reference is supplied. Reuse the native position cost
  and gradient. Add the same hand-only cost/gradient to Stage 4 and its reported terms.
- `tests/test_mpc_posture_maintenance.py`: six focused cost, gradient, gating and lifecycle tests,
  including every one of the actual Sharpa model's 22 hand joints and six excluded arm joints.
  Three existing synthetic fixtures in `test_mpc_contact_completion.py`,
  `test_simulation_mpc_stability.py`, and `test_dual_mpc_warm_start.py` now initialize the
  new state / correct actuator mapping dimensions when bypassing the real constructor.

The executor calls `Episode.step(..., commanded=self.sim.targets[active_block], ...)` in
`SimulationExecutor.mpc_solve`. Capture occurs after native termination is decided and
before returning `command=None`, using that last **applied** actuator target. Neither
`self.last` / an undelivered proposal nor measured positions nor the nominal squeeze target
is used. The existing 50 Hz interpolation has delivered the native endpoint before the
next 10 Hz observation; no command delivery, clock, delay or handoff hold was added.

With `H = S_h @ D`, the captured target and cost are:

```text
q_hold = H @ q_applied_at_native_exit
error = H @ (q_applied + delta_q) - q_hold
J_posture = w_q * error.T @ error
grad_delta_q = 2 * w_q * H.T @ error
grad_contact_forces = 0
```

`w_q` is the resolved original `objective_weights.hand_joint_position` (1.0 in these runs).
This remains a soft cost. Active commands and measured geometry can deviate from the
reference. Contact-related and previously contacting joints retain the full position weight;
contact velocity multipliers are unchanged. The mapping is tested beyond identity too.

The same reference object survives Lift, Reorient, Transport, Preplace, Place and Settle.
`finish_placement` clears it at the existing episode-ending boundary before Release; a new
Episode starts with `None`. It is not stored in solver warm-start state or shared globally.
Existing Stage 4 entry/exit warm-start behavior and previous-applied-command history remain.
Arm references, FK/contact geometry, native Stage 1/2 masks/numerics/completion, hardware
Stage 3/4, MPC OFF, passive arms, unsupported bimanual dispatch, legacy Stage 3, constraints,
force objectives, zero-contact equality omission, regularization and solver policy remain.

## Matched physical evidence

Fresh root: `output/simulation/posture_maintenance_20261201_agent/`.
`baseline_source/` freezes the actual starting dirty source/tests/script, not clean HEAD.
`starting_worktree.patch`, `starting_status.txt`, `task_only.patch`, and
`verification_manifest.json` retain provenance, input/source hashes and exact replay commands.
The unrelated preview fix and its tests are hash-identical to their starting versions.

All pairs use 15 N, unchanged solver/configuration, the same scene, calibration, geometry,
scale, object pose, settled physics snapshot, initial configuration, nominal plan and planner
seed settings. There is no stochastic inference or candidate reselection. Jar uses
`left:right_full:c0233`, effective `left_full`, saved IK seed index 5:

- Ratio 1: `contact_completion_20261201_agent/ratio_1_0/plan/simulation_plan.json`.
- Ratio 2: `contact_completion_20261201_agent/ratio_2_0/plan/simulation_plan.json`.
- Bottle ratio 2: `continuous_branch_20261201_agent/bottle_plan/simulation_plan.json`,
  `left:right_three:c0169`, seed index 0. This is a separate regression fixture, not a Jar substitute.

For each pair, saved plans are exactly equal. Every native action's proposed command,
applied command, measured configuration and measured normal force is exactly equal:
88 actions / 89 terminal-inclusive samples for each Jar pair, 55 / 56 for Bottle.
`*_parity.json` records these assertions. There is no numerical tolerance relaxation.

Jar exits at 24.08 s with `native_timeout_lift` in both ratios; Full's required five-digit
condition is false. Ratio 1 has no contacts and 0 N at exit. Ratio 2 has thumb/ring only,
7.423 / 7.862 N, total 15.285 N. Bottle exits normally at 22.38 s; Three's thumb/index/middle
requirement is met, with 7.036 / 2.898 / 5.236 N, total 15.170 N.

Heights are relative to the existing pre-Lift object pose. Peaks use the recorded higher-rate
whole-hand force evidence; all normal loads exclude self/table contacts. Final pose errors
are measured target errors, not a success classifier.

| Case | Max / end Lift before → after (mm) | Peak force before → after (N) | Rejected control solves before → after | Final position / angle error before → after |
| --- | --- | --- | --- | --- |
| Jar ratio 1 | 0 / 0 → 0 / 0 | 3.249 → 9.758 | 0 → 0 | 496.158 mm / 156.856° → 107.518 mm / 157.472° |
| Jar ratio 2 | 14.599 / 0.156 → 7.908 / 0.036 | 204.681 → 221.186 | 3 → 1 | 53.208 mm / 104.357° → 65.023 mm / 101.141° |
| Bottle ratio 2 | 153.064 / 152.952 → 153.328 / 153.214 | 15.231 → 15.231 | 0 → 0 | 106.821 mm / 97.451° → 60.040 mm / 100.588° |

**Jar contact retention did not improve.** Ratio 1 never lifts a held object. Before, its
schedule completes; after, Release fails the retained object/table collision/separation check
(distance −24.60 mm). Ratio 2 drops back to the table in both versions: carry contact loss
occurs at 26.16 s and 26.76 s before (with intervening recontact), and 26.00 s after.
Before completes under the degraded-solver policy; after fails Retreat's retained
hand/object penetration/recontact check. Fewer rejected solves do not establish physical success.

Bottle retains hand/object contact through carry in both versions. End-carry height is
141.461 → 142.595 mm; both schedules complete. Final table support is about 0.999 → 0.980 N
with one table contact, but large final orientation errors remain. Neither schedule completion
nor normal native completion proves correct placement; no new placement-success criterion was added.

The posture cost changes commanded posture as intended, without guaranteeing geometry/contact:

| Case / phase | Peak applied hand RMS deviation before → after (rad) | Peak measured hand RMS deviation before → after (rad) |
| --- | --- | --- |
| Jar ratio 2 / Lift | 0.53029 → 0.10965 | 0.52471 → 0.15910 |
| Jar ratio 2 / Transport | 0.53181 → 0.000030 | 0.52671 → 0.11818 |
| Jar ratio 2 / Settle | 0.53437 → 0.000146 | 0.53004 → 0.11819 |
| Bottle ratio 2 / Lift | 0.04688 → 0.04397 | 0.06922 → 0.06794 |
| Bottle ratio 2 / Transport | 0.11054 → 0.09565 | 0.11235 → 0.10146 |
| Bottle ratio 2 / Settle | 0.14597 → 0.12795 | 0.13327 → 0.11807 |

These values show competing posture/force demands rather than pinned fingers: Bottle's
posture cost reaches 0.36663 in Settle while predicted force averages 14.987 N (measured
14.414 N). Jar ratio 2 returns commanded posture close to the reference after contact loss,
but measured RMS remains ~0.118 rad and force is zero during Transport. This does not prove
which mechanism caused the drop, and no optimizer redesign or weight adjustment was made.

For all three changed cases, every scheduled solve has the exact captured reference through
Settle. Release timestamps are 83.92 s (Jar 1), 84.44 s (Jar 2), and 50.68 s (Bottle).
Final table support/contact evidence for Jar before → after is 1.002 N / 5 → 0.935 N / 4
(ratio 1) and 1.002 N / 5 → 1.073 N / 3 (ratio 2).

Each replay preserves `physics.jsonl`, `truth.jsonl`, `force_evidence.jsonl`, `mpc_episode.json`,
execution/outcome reports and plan, sufficient for existing replay tools without viewer changes.
`posture_per_solve.jsonl` adds fixed reference/source/time, applied/measured positions,
RMS/max error, posture cost, per-digit counts/loads, distinct fingers, measured/predicted force
and errors, wrench norms and full solver diagnostics. Contact samples align exactly with all
MPC timestamps (zero offset). `finger_contact_events.json` records loss/recontact per digit.
`comparison.json` summarizes each phase, including force peaks, errors, wrench norms and
rejected solves. Baseline posture references are explicitly posthoc comparisons and their
active posture cost is zero. `analyze.py` regenerates these derived artifacts.
`posture_comparison.png` plots ratio-2 posture, force and height; force traces are 10 Hz solve
samples, so their visual peaks may differ from the higher-rate peak values in the table.

## Validation and reproduction

Maintained `.conda/bin/python`, Python 3.10. Set `PYTHONPATH` explicitly to avoid inheriting
ROS Python 3.12 packages. No dependency installation or environment modification was needed.

```bash
export PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.conda/bin/python -m unittest test_mpc_posture_maintenance test_mpc_contact_completion \
  test_simulation_mpc_stability test_dual_mpc_core_isolation test_dual_mpc_scheduled \
  test_dual_mpc_warm_start test_dual_mpc_soft_deadline test_dual_mpc_integration \
  test_simulation_mpc_bounds test_simulation_tail_collision test_simulation_planning_state \
  test_simulation_object_approach test_simulation_placement_retry test_cartesian_carry \
  test_rrt_placement test_release_aware test_simulation_forces test_contact_frame \
  test_fingertip_forces test_mpc_retreat -v
.conda/bin/python -m unittest discover -s tests -v
.conda/bin/python -m compileall -q src tests
/home/hao-fang/.cache/uv/archive-v0/ybMZaBS9Gm8eIiW3/bin/ruff check src tests script
/home/hao-fang/.cache/uv/archive-v0/ybMZaBS9Gm8eIiW3/bin/ruff format --check src tests script
git diff --check
```

Focused final result: **162 passed** (`focused_final_retry.log`). Native numerical parity,
completion, hard force equality, zero-contact behavior, contact velocity penalties, unchanged
constraints, independent Stage 4 gradient with nonzero orientation/contacts, force-variable
zero direct posture derivative, all 22 actual joints, immutable capture, both exit reasons,
new-episode isolation, hardware defaults, passive/nominal paths and warm starts are covered.
Intermediate fixture-only failures are retained in logs; no production fallback was added.

Full-suite final result: **975 tests, 872 passed, 101 skipped, two failures, no errors**
(`full_tests_final.log`). Both failures independently reproduce against
`baseline_source` (`baseline_failures.log`):

- `test_nominal_hardware_placement.CompiledNominalTests.test_real_calibrated_model_selection_and_complete_plan_without_physics`: existing fixture returns no selected candidate.
- `test_task1_active_pipeline.ActiveLauncherTests.test_explicit_one_command_routes_real_components_without_prompts`: existing process occupies port 8089. That process was left running.

Lint, compilation and changed-file formatting pass. Full format check still reports eight
unchanged pre-existing files (`format_full.log`); they were not reformatted.

Fresh quick gate command:

```bash
PYTHONPATH=src PYTHON_BIN="$PWD/.conda/bin/python" \
  ADA_GRASP_CTRL_RELEASE_GATE_ROOT=FRESH_EMPTY_GATE_ROOT \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 bash script/run_release_gate.sh quick
```

The initial `quick_gate/` run failed from inherited ROS Python 3.12 Pinocchio imports.
The corrected fresh `quick_gate_clean/` run produces all 100 Shadow results: 68 success,
4 failure, 21 invalid initialization, 7 degraded, 0 execution errors. It fails the retained
classification inventory, matching the previously documented baseline limitation; Allegro
and LEAP are not reached. No golden, status definition or tolerance changed. This is not a
passed release gate.

For replay, select the saved plan directory above as `TARGET`, the preserved starting source
as `PYTHONPATH` for before, and `src` for after. Always use a new output directory:

```bash
PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .conda/bin/python \
  script/validate_release_aware_simulation.py TARGET FRESH_OUTPUT \
  --mpc --target-force 15 --use-plan TARGET/simulation_plan.json
```

Exact expanded commands and hashed inputs for all six executed replays are in the manifest.
Saved local scenes/fixtures are required; the generated evidence is not committed source.
Acceptance of the posture implementation is supported by tests and reference/command logs.
Improved Jar contact retention and physically correct placement remain unachieved.
