# Strict simulation release/retreat table policy

The user's bottle run at
`output/simulation/squeeze_cases_20261201_144151/attempt_0001/placement/target_0011`
stopped during Release 2. The legacy 10 mm hand/table penetration gate accepted a release goal with 8.762 mm
thumb/table overlap after a 10 mm wrist lift. The resulting physical resistance prevented arm arrival.

The user approved a stricter single-arm simulation Release/Retreat policy on 2026-12-01, then explicitly
approved slightly more accommodation for measured lower-joint-limit excursions.

## Implementation

- `motion_planning/simulation_tail_collision.py` adds `SimulationTailScene`, used only by the default
  single-arm simulation runtime release and retreat. New active-hand/table penetration above `1e-5 m`
  is rejected. Arms retain their existing strict gate; passive geometry, hand/object, self-collision,
  object/table support, hardware and legacy nominal-tail policies retain their existing behavior.
- Actual initial active-hand/table geom pairs are captured once at the planning boundary. Edges may
  separate those pairs with nonincreasing penetration; new pairs, deeper penetration and recontact after
  separation are rejected. Even an initial contact deeper than the old 10 mm gate may separate under this
  directed exception. Final goals cannot retain the exception. Sampling remains finite, not continuous
  collision certification.
- `placement_collision.py` exposes a per-edge observation check, whose default behavior is unchanged.
  Release uses the existing fixed-arm attempt and bounded coordinated fallback. Retreat retains its
  existing measured-state RRT and executed-path validation. Policy details are saved in the runtime reports.
- `simulation_planning_state.py` permits measured **lower-bound** excursions up to `1e-5 rad` instead of
  `1e-6 rad`, only on the isolated planning copy. The copy is projected to the original legal lower bound;
  original measurements, actuator commands, source model limits and hardware validation are unchanged.
  Upper-bound accommodation remains `1e-6 rad`. Every adjustment records its tolerance and raw value.

The stricter `1e-5 m` rule is a **planning rule**. It does not replace the live executor's inherited collision
gate or change control gains, timing, contact physics or arrival tolerances. Actual tracking deviations may
still produce physical contact and must be evaluated separately.

## Saved-scene verification

Evidence root: `output/simulation/strict_tail_validation_20261201_154123/`.
Saved nominal plans were reused unchanged; Release/Retreat were newly planned at the measured boundaries.
The bottle's references and commands through Settle are identical to the user's run. Measured prefix differences
are at most `2.104e-11 rad` in joints and `2.148e-12` in object-transform entries, within the existing tolerances.
The replay is not claimed bitwise identical to the interactive run.

| Run | Outcome | Actual hand/table contact in tail |
| --- | --- | --- |
| Original bottle, MPC OFF | Release 2 arrival timeout; no Retreat | Maximum Release 2 penetration 0.507 mm |
| `bottle_off` (strict policy, old boundary allowance) | Release 2 arrived; Retreat setup rejected left pinky CMC at −1.5665e-6 rad | Maximum Release 2 penetration 0.361 mm |
| `bottle_final_off` (strict policy and approved lower allowance) | Pipeline and return to initial arm position completed | Maximum Release 2 penetration 0.361 mm; Retreat initial contact up to 0.334 mm, subsequently separated |
| `mug_final_off` | Pipeline and return completed | No recorded tail hand/table contact |
| `mug_final_on` | Pipeline and return completed | No recorded tail hand/table contact |
| `bottle_on` (same nominal bottle plan, MPC 15 N) | `live_collision` during Place, before runtime release policy was invoked | Does not validate the new tail with MPC ON for this bottle |

For the bottle, the new planner explicitly rejects the 10 mm wrist-lift goal (8.762 mm remaining overlap)
and accepts a 20 mm wrist lift. Release 2 arm error falls below the unchanged arrival threshold. The lower
planning-copy allowance then permits Retreat to be planned. Residual physical thumb/table contact during
opening and early Retreat remains: this change fixes the permissive nominal path and the demonstrated stop,
but does **not** establish contact-free physical execution. No extra positive clearance margin was introduced.

The successful mug fixture uses the previously reviewed Cartesian plan at
`output/simulation/cartesian_validation_20261201/mug_off/simulation_plan.json`, with source scene
`output/simulation/transition_placement_20261130_right_on_v1/session/attempt_0001/placement/target_0002`.
An additional `mug_off` run used the original legacy nominal tail and completed; it is retained as compatibility
evidence, not evidence for the new runtime policy. Intermediate runs are kept under separate directories.

## Checks

- Focused separation, goal rejection, both-side coordinated fallback, lower/upper boundary, existing RRT,
  release, retreat and bimanual contracts: **63 tests passed** (`checks/focused_tests_final.log`).
- Full unit discovery: **937 tests, 102 skipped, 2 failures**, recorded in `checks/full_tests_final.log`.
  Both failures were previously reproduced on untouched HEAD: the calibrated nominal hardware placement
  selection test and the active launcher one-command integration test (see the earlier Cartesian report).
  Fixed-port browser integration classes were explicitly skipped to avoid claiming the user's port 8089;
  all other discovery was retained. There are no new failing tests.
- Repository Ruff, compileall, changed-file formatting and `git diff --check` pass.
- Required quick gate stops at the existing Shadow classification mismatch: 68 success, 4 failure,
  21 invalid initialization, 7 degraded, zero execution errors. All 100 per-input status/details/message
  records match the previously verified untouched-HEAD baseline exactly
  (`quick_gate_baseline_comparison.json`). Allegro/LEAP stages are not reached; no baseline was promoted.

Focused invocation:

```bash
PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .conda/bin/python -c 'import torch; import unittest; unittest.main(module=None, argv=["unittest", "test_simulation_tail_collision", "test_simulation_planning_state", "test_release_aware", "test_rrt_placement", "test_mpc_retreat", "test_default_approach_retreat", "test_bimanual_placement", "-q"])'
```

To reproduce the bottle, use a fresh output directory:

```bash
case_root=output/simulation/squeeze_cases_20261201_144151/attempt_0001/placement/target_0011
PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .conda/bin/python script/validate_release_aware_simulation.py "$case_root" \
  "output/simulation/strict_tail_replay_$(date +%Y%m%d_%H%M%S)" \
  --target-force 15 --use-plan "$case_root/simulation_plan.json"
```

Read `execution_report.json` and measured contacts; the harness exit code alone is not physical success.
Restart the user's interactive Python process once to load the changes, then reload its browser. The user's
process was not stopped or restarted, no hardware was launched, and no changes were committed or pushed.
