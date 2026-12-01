# Stage 4 warm-start evaluation — 2026-11-30

Stage 4 warm start reduces right-fixture latency, but remains **disabled by default**.
The left physical warm replay introduces one rejected solve, and right deadline misses
remain. No objectives, weights, constraints, solver settings, deadlines, rejection
policies, or release/retreat behavior were changed. No hardware or ROS drivers ran.

Baseline: `d3d0ab3b76005cb43085ab11f230c0d770139417` (continuous MPC engineering fixes).
The operator subsequently requested a commit; no push was requested. Unrelated
untracked task documents are preserved. Artifacts
below are relative to `output/simulation/stage4_warm_start_20261130/` (`E`).

## Implementation

- `dual_mpc/config/base.yaml`: adds only
  `task.control.scheduled_weights.placement_warm_start: false`.
- `dual_mpc/grasp_controller.py`: copies accepted finite Stage 4 joint increments,
  forces, ordered identities and numeric frames. The existing palm-error cache stays
  intact. The single existing SLSQP call receives either the original cold guess or
  the eligible, box-projected seed. Diagnostics add `warm_start.enabled/used/reason`.
- `dual_mpc/controller.py`: clears the seed at reset and outside Stage 4.
- `pipeline/mpc_episode.py`: one clear at the existing `finish_placement` boundary,
  necessary because Release does not call the optimizer. No lifecycle change.
- `tests/test_dual_mpc_warm_start.py`: ten focused tests, including all failure policies,
  degraded preparation, next-step recovery, no retry, and fixed-vector callback parity.

First Stage 4 solve is cold. Reuse requires the immediately preceding Stage 4 step to
have accepted command and preparation diagnostics, finite values, unchanged owning
robot/adaptor/model/base, and exactly matching ordered, unique contact identities.
MuJoCo identity uses side, source, body names and the unordered geometry-ID pair;
contact-array index is ignored. Tactile replay identity uses side, source, body names,
session and finger, and requires exactly one contact for that observation. Duplicate,
missing, mixed-side, added, removed or reordered identities start cold. No geometric
tracking is introduced. Zero contacts clear the cache and preserve the cold path.

World contact bases must be finite, right-handed and orthonormal under the existing
1e-7 frame tolerance. If bases change, retained world forces are expressed in the new
local bases. Only the initial guess is projected into current decision-variable box
bounds; this does not establish nonlinear feasibility. Invalid seed dimensions/values
start cold. State is consumed before preparation, preventing reuse after exceptions,
and is never retained after a rejected/degraded step. The existing apply/hold/abort
policy still decides the command. No extra solve, retry or deadline extension occurs.
Stages 1/2/3 retain their original numerical path.

## Fixed-input ordered replay

Trusted `mpc_engineering_20261130/{right,left}_baseline/solver_inputs.pkl` captures
contain every consecutive scheduled solve, not the old spread-snapshot subset.
The harness checks stages, actuator inputs and references against `mpc_episode.json`
and verifies consecutive timestamps at 0.1 s (tolerance 1e-8). Each fresh controller
replays all Stage 3 then Stage 4 inputs; state resets per side/mode/repetition.
Right has 102 Stage 3 + 54 Stage 4 inputs; left has 121 + 68. Right contact counts
are 3–9. Left includes 38 zero-contact Stage 4 inputs and is contact-loss-confounded.
No identities were fabricated in benchmark inputs.

Serial runs use Python 3.10.20, NumPy 1.26.4, SciPy 1.15.3, AMD Ryzen 7 9800X3D,
`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS` unset. Each batch has three repetitions,
alternating cold/warm order, with no concurrent regressions. `ordered_final.json`
and `ordered_audit.json` contain two final-code batches; the latter also records every
preparation diagnostic. The earlier `ordered.json` predates the degradation fix and
is excluded below. Full per-step commands, objective values, residuals, evaluation
counts, timing and environment/build details are retained in JSON.

Stage 4 final audit, milliseconds; n is per mode:

| Fixture | n | Total p50 cold → warm | Total p95 | Total max | >100 ms cold → warm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Right | 162 | 53.86 → 51.20 | 97.11 → 77.74 | 124.67 → 115.77 | 7 (4.3%) → 3 (1.9%) |
| Left, contact loss | 204 | 6.23 → 5.56 | 32.24 → 18.20 | 50.19 → 49.53 | 0 → 0 |

The other final-code batch gives right p95 97.94 → 76.62 ms, misses 8 → 3.
Across both batches, right misses are 15/324 → 6/324 (4.6% → 1.9%). This is
repeated timing of fixed inputs, not six independent physical trajectories.

| Fixture | SLSQP p50/p95/max ms cold → warm | Iterations p50/p95/max | Function evaluations p50/p95/max |
| --- | --- | --- | --- |
| Right | 52.04/95.22/122.31 → 49.32/75.43/113.25 | 76/136.7/149 → 68/106.2/138 | 195/387.35/410 → 191/262.25/388 |
| Left | 5.59/31.11/49.08 → 4.96/16.95/48.24 | 9.5/60/86 → 9.5/27/86 | 25/128/208 → 25/74/208 |

Total measures `ctrl_opt`; SLSQP timing excludes preparation and acceptance checks.
Mean non-SLSQP cost is right 1.91 → 2.01 ms, left 0.76 → 0.80 ms. A separate JSON
input/result conversion/serialization/deserialization proxy has right p50/p95/max
2.19/3.32/3.72 → 2.25/3.31/3.77 ms, left 0.23/0.90/0.92 → 0.22/0.90/1.12 ms.
Actual worker IPC and hardware end-to-end latency were not measured.

Right warm hits: 114/162 (70.4%); cold reasons: stage exit/first entry 3, changed
contacts 45. Left hits: 84/204 (41.2%); cold reasons: no contacts 117, changed contacts
3. The no-contact reason includes the first contact-bearing step after contact loss.
Disabled mode records 162/204 `disabled` reasons respectively.

All 162 right and 204 left command solves per mode are accepted, with zero rejected
or degraded preparation steps. Bounds violations are zero. Maximum equality residual
and minimum inequality slack, cold → warm:

| Fixture | Maximum equality residual | Minimum inequality slack |
| --- | ---: | ---: |
| Right | 2.73e-10 → 4.69e-11 | −9.31e-7 → −8.79e-7 |
| Left | 3.51e-8 → 3.56e-10 | −5.88e-7 → −1.87e-7 |

Stage 3 commands and objective values match exactly. Right Stage 4 maximum paired
command difference is 5.84e-5 rad; objective delta ranges −7.80e-6 to +1.51e-5.
Right objective means are 4.52662628 → 4.52662694, ranges 3.63857–6.44604/6.44605.
Left maximum command difference is 4.00e-5 rad; objective delta ranges −2.70e-5 to
+0.04553, means 2105.55813 → 2105.55880 (ranges approximately 1895.59–2250.04).
These are different SLSQP solutions, not a bitwise-equivalence claim. Independent
scheduled-objective gradient tests and fixed-vector objective/gradient/constraint
parity tests pass.

## Physical MuJoCo pairs

All eight runs use MPC ON; cold/warm refers only to the new flag. Identical saved
plans, candidates, initial states, seed 4, object scale 0.14 and thread settings are
used within each pair. Right candidate is `right:right_full:c0275`, left
`left:right_full:c0237`. Physics is 250 Hz, reference 25 Hz, MPC 10 Hz. Fixtures are
flat, +5 mm table, and 5-degree tilted table. Instrumentation is identical in both
modes and does not change optimizer inputs. See `commands.json`, per-case manifests,
`comparison.json`, `metrics.json`, and original physics/solver/episode records.

Stage 4 total timing, cold → warm:

| Fixture | n | p50/p95/max ms | >100 ms | Warm hits | Rejected/degraded solves |
| --- | ---: | --- | ---: | ---: | ---: |
| Right flat | 54 | 56.72/131.53/137.44 → 53.56/95.77/135.44 | 5 → 3 | 36 (66.7%) | 0 → 0 |
| Right +5 mm | 54 | 58.74/131.63/139.07 → 50.86/94.66/140.12 | 7 → 3 | 35 (64.8%) | 0 → 0 |
| Right 5° | 54 | 58.82/132.18/140.01 → 57.78/116.71/134.38 | 6 → 4 | 24 (44.4%) | 0 → 0 |
| Left flat, contact loss | 68 | 5.77/34.02/64.29 → 5.55/16.62/42.93 | 0 → 0 | 27 (39.7%) | 0 → 1 |

Right warm cold reasons are one first-entry plus 17/18/29 contact changes. Left:
39 no-contact reasons, one contact change, one previous rejection. Physical contact
adaptation p95 is 0.84–0.87 ms right, 0.60–0.62 ms left. Solver-only durations,
iterations/evaluations, objective distributions and feasibility extrema are in
`comparison.json`. All right physical solves remain accepted; minimum inequality
slack is no worse than −3.74e-6 cold / −3.19e-6 warm, and bound violations are zero.

250 Hz Stage 4 normal-force metrics, cold → warm (N):

| Fixture | Mean | RMS | Min / max | RMS error from 15 N |
| --- | ---: | ---: | --- | ---: |
| Right flat | 15.260 → 15.266 | 15.262 → 15.269 | 14.302/15.886 → 14.302/15.886 | 0.380 → 0.387 |
| Right +5 mm | 15.256 → 15.263 | 15.258 → 15.265 | 14.302/15.886 → 14.302/15.886 | 0.378 → 0.385 |
| Right 5° | 15.210 → 15.220 | 15.213 → 15.223 | 14.302/15.981 → 14.302/16.013 | 0.371 → 0.379 |
| Left, contact loss | 1.027 → 1.036 | 1.581 → 1.591 | 0/4.414 → 0/3.863 | 14.024 → 14.016 |

Settle metrics expose sustained table loading separately from the airborne part of Place:

| Fixture | Mean downward hand force N | Peak table force N | Final table support N | Final tilt degrees |
| --- | ---: | ---: | ---: | ---: |
| Right flat | 1.674 → 1.677 | 2.893 → 2.893 | 2.863 → 2.863 | 8.267 → 8.263 |
| Right +5 mm | 2.170 → 2.215 | 3.485 → 3.607 | 3.152 → 3.226 | 7.954 → 7.970 |
| Right 5° | 5.448 → 5.490 | 6.880 → 6.844 | 6.505 → 6.538 | 11.128 → 11.220 |
| Left, contact loss | 3.154 → 3.304 | 5.929 → 5.534 | 2.814 → 4.706 | 0.066 → 0.154 |

Across all Place/Settle, peak table force is 3.803 → 3.861 N flat, 4.308 → 3.997 N
raised, and 6.880 → 6.844 N tilted. Right retains contacts throughout Stage 4 in
both modes. Both left runs already lose contact in Stage 3; Stage 4 contact fraction
is 44.18%, so subsequent return is cleanup, not successful placement.

All six right runs finish checked Release/Retreat and measured arrival. Maximum
returned arm error, cold → warm: flat 0.006049 → 0.006048 rad, raised 0.006104 →
0.006099, tilted 0.005946 → 0.005930, within unchanged 0.01 rad tolerance. No new
collision or right contact loss appears. Both left cleanup returns arrive (0.003944
→ 0.003829 rad). Tilted placement still has substantial residual tilt: after Retreat,
12.119 → 12.069 degrees, with final instantaneous support 0.611 → 1.412 N. Completion
is not evidence of precise placement or settled support.

The left warm run reports `solver_degraded`. At episode step 207, Place time
40.18 s, one contact, SLSQP returns status 8, “Positive directional derivative for
linesearch,” after 26 iterations. Objective is 1923.3213; minimum inequality slack
is −1.06309e-5, equality residual 7.22e-16, zero bound violation. Existing
`apply_candidate` applies the finite candidate while preserving rejection/degradation.
The next solve records `rejected_or_failed` and starts cold; no retry occurs.
The previously documented original-thread left Release 1 self-collision remains
outside scope and was not rerun or relaxed here.

The right timing gains are useful, but force RMS error slightly increases, tilted
latency still misses the deadline, and the left closed-loop rejection is new. These
mixed results do not support default enablement. No acceptance threshold or tuning
change was introduced to justify a different conclusion.

## Checks and reproduction

Initial baseline focused suite: 15 passed. New focused suite: 25 passed. Relevant
regression suite: 54 passed, including independent gradients, isolation, integration,
placement lifecycle and Retreat. Full suite: 892 tests in 231.765 s, 799 passed,
90 skipped, three failures. Two are the previously documented calibrated nominal
selection and hardware-viewer `NO_FEASIBLE_GRASP` failures. The additional
`test_rrt_pending_review_actual_state_failure_and_reset_during_planning` timed out
waiting for a UI button before execution; its isolated rerun passes (17.123 s).
The full-suite failure is retained in the log, not counted as a clean suite.

Compileall, Ruff lint and `git diff --check` pass. Changed-file formatting passes;
global formatting reports the same eight unrelated pre-existing files. Fresh quick
gate root: `/tmp/ada_stage4_warm_start_quick_20261130/`. Shadow has 100 complete
outputs, 68 success / 4 failure / 21 invalid / 7 degraded, zero execution errors.
The gate fails on exactly the same three per-sample classification differences as
the engineering report; `quick_gate_difference.json` checks their exact identities
and records `same_as_previous: true`. Allegro and LEAP are not reached. No baseline
or tolerance is changed. Exact check exit codes remain in `checks.json`.

```bash
export PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl
E=output/simulation/stage4_warm_start_20261130
OMP_NUM_THREADS=1 .conda/bin/python "$E/ordered_replay.py" --label ordered_NEW
R=output/simulation/transition_placement_20261130_right_on_v1/session/attempt_0001/placement/target_0002/simulation_plan.json
L=output/simulation/transition_placement_20261130_left_on_v1/session/attempt_0001/placement/target_0003/simulation_plan.json
# Use fresh nonexistent output directories; repeat with true for warm.
OMP_NUM_THREADS=1 .conda/bin/python "$E/capture.py" "$R" "$E/right_flat_NEW" --mpc --override task.control.scheduled_weights.placement_warm_start=false
# Add --height 0.005 or --tilt 5 for right perturbations; use "$L" for left.
# Exact eight executed command arrays are saved in E/commands.json.
OMP_NUM_THREADS=1 .conda/bin/python "$E/summarize.py" right_flat_cold right_flat_warm right_raised_cold right_raised_warm right_tilted_cold right_tilted_warm left_flat_cold left_flat_warm
OMP_NUM_THREADS=1 .conda/bin/python "$E/compare.py"
.conda/bin/python -m unittest test_dual_mpc_warm_start test_dual_mpc_core_isolation test_dual_mpc_scheduled test_dual_mpc_integration test_mpc_retreat test_placement_execution -v
.conda/bin/python -m unittest discover -s tests -v
.conda/bin/python -m unittest test_placement_aware_web.PlacementAwareWebTests.test_rrt_pending_review_actual_state_failure_and_reset_during_planning -v
.conda/bin/python -m compileall -q src tests
/home/hao-fang/.cache/uv/archive-v0/ybMZaBS9Gm8eIiW3/bin/ruff check src tests script
/home/hao-fang/.cache/uv/archive-v0/ybMZaBS9Gm8eIiW3/bin/ruff format --check src tests script
git diff --check
PYTHON_BIN=.conda/bin/python ADA_GRASP_CTRL_RELEASE_GATE_ROOT=/tmp/ada_stage4_warm_start_quick_NEW bash script/run_release_gate.sh quick
```

The harnesses are local generated artifacts, not runtime dependencies or committed
benchmarks. No golden data were promoted. Remaining blockers are the new optional-mode
left rejection, pre-existing left contact loss/collision, right deadline misses and
unmeasured real worker/hardware latency. These offline results do not certify hardware
readiness.
