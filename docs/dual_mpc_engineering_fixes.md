# Continuous MPC engineering fixes — 2026-11-30

The three right MPC ON physical fixtures now finish Release and checked return to
captured initial arm joints. The saved left Release 1 collision is reproduced and
remains rejected. Stage 4 callback caching improves measured latency without changing
paired commands, diagnostics, constraints, or solver settings. Deadline misses remain;
this is not hardware readiness evidence. No physical robot motion, ROS driver launch,
or actuator test was performed.

**Baseline and scope.** Worktree: `/home/hao-fang/hugs-workspace/ada-grasp-ctrl`, HEAD
`7fe478a8d596706ab264f35a64423710c4976b83`, with the preceding uncommitted Stage 3/4
implementation retained. The initial diff is saved as
`output/simulation/mpc_engineering_20261130/preexisting.patch`; the original controller
is `baseline_grasp_controller.py` there. The preceding implementation report is
[dual_mpc_transition_placement.md](dual_mpc_transition_placement.md). The operator
subsequently requested a commit; no push is authorized or performed. The task commit
includes that related Stage 3/4 implementation and these fixes. The two unrelated
untracked `agents/tasks/` documents are excluded.

No new changes to scheduled weights, gains, friction, stiffness, objectives, force
target, tolerances outside the specified simulation boundary, solve deadlines, control
rates, selector, perception, carry/placement planning, model assets, or golden data.
The default 15 N target remains fixed. MPC OFF, bimanual nominal execution, grasp-only,
and the existing unsupported online simulation placement boundary remain unchanged.

**Changes beyond the preceding implementation.**

| File group | Engineering change |
| --- | --- |
| `pipeline/simulation_planning_state.py`, `pipeline/mpc_handoff.py` | Simulation-only measured planning copy and diagnostic violations; separate release checks from obsolete nominal Retreat |
| `pipeline/mpc_retreat.py`, `pipeline/simulation_executor.py` | Actual post-release six-joint planning, checked command reconciliation, runtime stage export, no physics catch-up |
| `dual_mpc/worker.py`, `ros_execution/mpc_adapter.py`, `ros_execution/shared_stream.py` | Worker-only Retreat request, bounded Release hold, operation/episode response ownership, unchanged solve deadline |
| `ros_execution/trajectory.py` | Extract existing stage retiming for reuse; full packet phase validation remains in its original entry point |
| `motion_planning/rrt_connect.py` | Add search/shortcut/final-validation timing fields; unchanged search and collision decisions |
| `dual_mpc/grasp_controller.py` | Per-solve numeric palm-error cache in Stage 4 only; no Stage 1/2 optimization changes |
| Focused tests | Numerical boundaries, Direct/RRT/timeout/rejection, exact goal/passive joints, immutable packet, delayed worker hold, cancellation, response ownership, independent gradients/cache invalidation |

The older Phase 2 publication mock terminates at grasp completion and now uses a
grasp-only fixture. The persistent scheduled mock covers full placement on both sides,
including a 250 ms planning response, unchanged 100 Hz cadence, an exactly held pending
command, and actual 100 ms MPC solve rejection. Existing six-mode and MPC OFF/bimanual
tests remain in the focused suite.

**Task 1: measured numerical boundary.** Raw MuJoCo `configuration()` entered
`simulation_stage -> collision_scene -> DualArmModel.configuration` at the Retreat
boundary. The exact model validator rejected negative finger positions caused by soft
physical limits. Replaying the saved final right flat/height/tilt boundary vectors
reproduces that rejection and resolves it with 10/10/3 narrowly projected joints.
Flat right's largest excursion is `right_pinky_CMC` (canonical index 51),
`-7.438302950734019e-8 rad`, below its zero lower limit.

Only the planning/checking copy projects an out-of-bound value when its distance to
the exact bound is at most `1e-6 rad`. Values in bounds remain bitwise unchanged.
Raw physics and diagnostics remain unchanged; malformed/nonfinite/order errors and
larger excursions still fail. Every excursion records name, index, raw value, bound,
signed violation, phase, caller and projection decision. Hardware never imports this
helper; its shared exact validator still rejects the same raw feedback.
Release 2's simulation 0.15 rad hand tolerance, 0.01 rad arm tolerance and 8 s timeout
are unchanged. The left OFF `0.10105291845407582 rad` live overshoot still rejects.

See `boundary_diagnosis.json` and each run's `planning_state_adjustments`. The early
`right_boundary_only` experiment encountered a diagnostic JSON scalar serialization
error, which was fixed; it is not counted as a successful run. Final runs below
exercise the corrected boundary through actual physics and checked return.

**Task 2: Release diagnosis and Retreat.** Reconstructing the saved left boundary
finds `release_1`, alpha 0, first static sample: forbidden non-neighboring within-hand
pair `left_middle_DP_collision_0` / `left_ring_DP_collision_0`, bodies
`left_middle_DP` / `left_ring_DP`, signed distance `-0.010021493948880375 m`.
The adaptive bounded command produces this self-collision; the measured hand does
not contain this pair. The nominal release start also lacks this pair. The nominal
and adaptive wrist poses, full commanded/measured arm/hand vectors, runtime stage
and all static contacts are retained in `boundary_diagnosis.json`.

This rejection precedes object attachment/Retreat checking. It is a genuine commanded
finger self-collision, not a stale nominal Place arm or object-frame inconsistency.
Release copies already hold the final adaptive arm. The fresh
`left_original_threads` replay reproduces the same release rejection. No withdrawal,
new hand opening path, clipping of the adaptive command, or collision relaxation was
introduced. Operator options are to retain the rejection and investigate admissible
adaptive hand targets, or separately authorize a revised release/control policy;
neither change is silently enabled here.

After Release 2 arrival/settling, the runtime planner uses measured arm joints, the
existing default release hand command and captured initial six-joint arm goal. The
measured-to-held-hand difference is checked under the existing release policy. The
command trajectory starts from its last bounded command and includes the measured
arm start through checked connection mechanisms. Both measured and commanded passive
geometry are checked. The passive command remains unchanged.

The nominal observation's placed-object transform is static, never attached during
Retreat. Actual released pose uncertainty remains; simulation truth is used only for
experiment metrics. The same `plan_retreat -> checked_arm_path -> arm_path ->
RRT-Connect` path performs Direct-first checking, search, shortcutting and validation.
There is no duplicate preliminary direct test or unchecked fallback. Planner defaults
remain extension 0.20, resolution 0.02, 5000 iterations, timeout 3 s and shortcut 0.05 s,
with existing resolved overrides honored. The cooperative planner budget is not an
end-to-end wall-clock ceiling. Existing checked corner smoothing and timing helpers
are reused; simulation retains its polyline timing and hardware its checked rounded
path timing. Nominal packet/plan/digest are immutable.

Hardware planning stays inside the existing process worker. The shared publisher
holds Release while polling; planner requests are not given the MPC solve deadline.
Actual MPC solves retain both IPC and solve-duration deadline rejection. Each request
is tagged by episode and sequence plus operation. Cancellation closes the owned
worker; planning errors remain errors. Release/Retreat do not run Stage 4 MPC.

All physical return paths below were Direct. Timing in milliseconds:

| Fixture | Scene setup | Search | Final planner validation | Retiming | Executed path checks | Total boundary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Right flat | 72.87 | 13.83 | 13.35 | 0.095 | 28.36 | 133.31 |
| Right +5 mm | 72.27 | 10.32 | 10.51 | 0.076 | 22.31 | 119.32 |
| Right 5 degrees | 74.91 | 10.83 | 9.64 | 0.079 | 20.81 | 120.24 |

Measured-hand reconciliation adds 3–4 ms; Direct shortcut/smoothing are below 0.01 ms.
The left single-thread cleanup return took 145.34 ms total. A synthetic six-joint
obstacle fixture exercises the actual RRT-Connect and EdgePolicy: blocked-direct RRT
planning took 4.0–5.1 ms with its cheap analytic collision queries. These numbers are
not physical-scene RRT estimates. Impossible collision, barrier timeout and cancellation
produce no executable stage. See `synthetic_planner_cases.json` and focused tests.

**Physical results.** Saved candidate and accepted plan were reused: right
`right:right_full:c0275`, left `left:right_full:c0237`, scale 0.14, seed 4, same nominal
target/perturbation definitions. Physical dt 0.004 s, reference 25 Hz, MPC 10 Hz.
The benchmark/final batch uses `OMP_NUM_THREADS=1`; the extra left reconstruction uses
the original unset environment. All completed returns have exactly zero commanded
initial-arm goal error. Measured tolerance remains 0.01 rad.

| Fresh run | Release / return | Measured arm error rad | Outcome |
| --- | --- | ---: | --- |
| `right_final` ON | complete / Direct, arrived | 0.006049 | Checked grasp-to-place pipeline completed |
| `height_final` ON | complete / Direct, arrived | 0.006104 | Checked pipeline completed, +5 mm physical table |
| `tilt_final` ON | complete / Direct, arrived | 0.005946 | Checked pipeline completed, 5-degree physical table |
| `left_original_threads` ON | Release 1 rejected / not attempted | 1.107001 | Original commanded self-collision reproduced |
| `left_final` ON, one thread | complete / Direct, arrived | 0.003944 | Return completed after contact loss; not successful grasp-to-place |
| `right_off` | complete / original nominal path, arrived | 0.005764 | Existing OFF pipeline completed |
| `left_off` | Release 2 live overshoot / not attempted | 0.572423 | Existing 0.10105 rad overshoot rejection retained |

The one-thread left baseline already loses contact: 76/121 Stage 3 solves and 38/68
Stage 4 solves have zero contacts. Its before/after command sequences are identical.
The thread-environment sensitivity is observed, not treated as a successful fix or a
basis for choosing a preferred candidate. Right before/after command sequences are
also identical. No candidate ranking was changed.
The final passive-coordinate export correction was rechecked in `right_verified`:
all MPC commands and physics targets match `right_final`, measured return error is
still 0.006049 rad, and exported passive coordinates equal the held commands exactly.
Its total boundary latency was 116.02 ms; see `final_verification.json`.

Preserved Settle metrics (250 Hz physics):

| Run | Mean grasp force N | Mean downward hand force N | Peak table force N | Final tilt degrees |
| --- | ---: | ---: | ---: | ---: |
| Right OFF | 22.877 | 4.580 | 6.138 | 4.111 |
| Right ON | 15.052 | 1.674 | 2.893 | 8.267 |
| Height ON | 15.044 | 2.170 | 3.485 | 7.954 |
| Tilt ON | 15.037 | 5.448 | 6.880 | 11.128 |

Right Stage 3 control force mean/RMS error: 14.8916/0.1613 N; Stage 4:
15.2047/0.3367 N, unchanged before/after. Residual tilt, model error and imperfect
placement quality remain. Complete phase, contact/retention, force, pose, arrival and
latency records are in `metrics.json`, `physics.jsonl`, `truth.jsonl` and execution
reports; a reported arm return does not by itself establish object-placement success.

**Task 3: reproducible performance.** CPU: AMD Ryzen 7 9800X3D, Linux x86-64,
maintained Python 3.10 environment. Library/build/thread configuration is in replay
JSON `environment`. Baseline uses the saved pre-task controller file. Capture runs
and benchmarks ran serially without regression suites. Each side contributes 24
spread snapshots per stage plus a zero-contact case per stage; two batches of three
repeats give 600 paired solves. Contact counts vary across recorded snapshots.
The prior artifacts did not retain complete solver contact inputs; fresh captures
replayed their immutable plans and saved those inputs before contact-model mutation.

Combined real-contact snapshot distributions, milliseconds, baseline -> cached:

| Side/stage | n per version | p50 | p95 | max | >100 ms |
| --- | ---: | --- | --- | --- | --- |
| Right 3 | 144 | 19.64 -> 19.99 | 32.17 -> 32.87 | 34.71 -> 39.32 | 0 -> 0 |
| Right 4 | 144 | 60.55 -> 54.86 | 110.93 -> 101.28 | 132.07 -> 124.03 | 17 (11.8%) -> 8 (5.6%) |
| Left 3 | 144 | 1.06 -> 1.10 | 26.44 -> 26.19 | 38.57 -> 39.44 | 0 -> 0 |
| Left 4 | 144 | 6.34 -> 6.15 | 43.16 -> 39.54 | 52.71 -> 51.00 | 0 -> 0 |

The left timings include its contact-loss state and are not a successful-grasp
performance comparison. Zero-contact cases and all individual results remain in JSON.
All 600 paired result arrays and solver diagnostic dictionaries match exactly; finite
difference gradients still pass. The first experimental cache variant changed a
rotation-array representation and produced a 4.4e-5 rad difference in one snapshot;
it was corrected before acceptance. The retained implementation keeps the original
representation. No warm start was attempted or enabled.

The cache holds numeric position/rotation errors, never mutable Pinocchio views. It
is created anew for every problem, so stage, contacts, reference and model context
cannot leak between solves. Identical joint inputs reuse the error; changed joints
recompute FK. Gradient evaluation still computes Jacobians from its own joint input,
even if another consumer changed kinematic state between callbacks. Stage 1/2 paths
and shared research/model utilities are unchanged.

Instrumented inclusive mean costs over 100 snapshots (profiling overhead included):
stiffness/model preparation 1.32 ms, callback construction 0.75 ms, objective 12.33 ms,
gradient 7.07 -> 4.11 ms, constraint functions/Jacobians 2.53/1.75 ms, acceptance
validation 0.10 ms. FK and frame lookup timings overlap those callbacks and are
separately recorded in `components` and `.prof` files. Frame-pose lookup falls from
5.85 to 4.42 ms; the unchanged SLSQP/native numerical work remains the main cost.
Iterations p50/p95/max are 41/83.15/138; evaluations 108/225.15/388, identical after
caching. Physical contact-adaptation p50/p95/max is 0.169/0.828/1.479 ms right and
0.162/0.598/1.510 ms left.

JSON conversion/serialization/deserialization of the saved input/result proxy has
p50/p95/max 1.95/3.29/3.93 ms baseline and 1.92/3.25/3.88 ms after caching. This is not
a real tactile-worker end-to-end latency measurement. No valid recorded hardware
tactile sequence was available; hardware sensing, scheduling and actual IPC overhead
remain uncharacterized beyond the mock worker/stream tests.

Separate physical solve timings confirm the limitation: right flat Stage 4
p50/p95/max 61.99/146.66/162.62 -> 55.74/136.56/146.55 ms, deadline misses 7/54 -> 5/54.
Final raised and tilted cases each miss 6/54 solves. Do not suppress these misses or
infer 10 Hz hardware capability from the median.

**Validation.** Initial focused baseline: 69/69 passed. Final focused suite: 90/90
passed. Final full suite: 882 tests, 790 passed, 90 skipped, 2 failed (201.060 s). The two
failures are the reported calibrated nominal selection test and hardware viewer
`NO_FEASIBLE_GRASP`; no expected values were changed. Compileall, Ruff lint and diff
whitespace checks pass. Global formatting retains the same eight unrelated files;
changed files are formatted. A final separate Retreat test run passes 6/6, including
an impossible barrier exhausting a test-specific cooperative budget.

The two broad-suite failures also reproduce using the retained untouched HEAD source
under `/tmp/ada_transition_20261130/baseline_checkout/src` with current tests (2/2 fail,
1.892 s); see `baseline_failure_recheck.log`. The fresh quick gate fails at Shadow:
68 success / 4 failure / 21 invalid / 7 degraded, 100 complete outputs, zero execution
errors. Its three exact per-sample classification differences match the prior report;
see `quick_gate_difference.json`. Allegro and LEAP were not reached. No golden or
tolerance was changed. Gate artifacts are `/tmp/ada_mpc_engineering_quick_20261130/`.

**Artifacts and exact reproduction.** All new artifacts are under
`output/simulation/mpc_engineering_20261130/` (abbreviated `E` below). Saved source
fixtures remain under `output/simulation/transition_placement_validation_20261130/`.

```bash
export PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl
E=output/simulation/mpc_engineering_20261130
R=output/simulation/transition_placement_20261130_right_on_v1/session/attempt_0001/placement/target_0002/simulation_plan.json
L=output/simulation/transition_placement_20261130_left_on_v1/session/attempt_0001/placement/target_0003/simulation_plan.json

.conda/bin/python "$E/diagnose_boundaries.py"
# Use a new, nonexistent output directory for each invocation.
OMP_NUM_THREADS=1 .conda/bin/python "$E/capture.py" "$R" "$E/right_NEW" --mpc
OMP_NUM_THREADS=1 .conda/bin/python "$E/capture.py" "$L" "$E/left_NEW" --mpc
OMP_NUM_THREADS=1 .conda/bin/python output/simulation/transition_placement_validation_20261130/replay.py "$R" "$E/height_NEW" --mpc --height 0.005
OMP_NUM_THREADS=1 .conda/bin/python output/simulation/transition_placement_validation_20261130/replay.py "$R" "$E/tilt_NEW" --mpc --tilt 5
# Omit --mpc for the paired OFF fixtures.
env -u OMP_NUM_THREADS .conda/bin/python output/simulation/transition_placement_validation_20261130/replay.py "$L" "$E/left_original_threads_NEW" --mpc

# Replay the immutable captures already saved as right_baseline/left_baseline.
OMP_NUM_THREADS=1 .conda/bin/python "$E/profile_replay.py" baseline_NEW --baseline
OMP_NUM_THREADS=1 .conda/bin/python "$E/profile_replay.py" cached_NEW

.conda/bin/python -m unittest test_mpc_retreat test_simulation_planning_state test_dual_mpc_scheduled test_dual_mpc_integration test_placement_execution test_shared_executor test_rrt_connect test_rrt_placement test_timed_trajectory -v
.conda/bin/python -m unittest discover -s tests -v
.conda/bin/python -m compileall -q src tests
ruff check src tests script
ruff format --check src tests script
git diff --check
PYTHON_BIN=.conda/bin/python ADA_GRASP_CTRL_RELEASE_GATE_ROOT=/tmp/ada_mpc_engineering_quick_NEW bash script/run_release_gate.sh quick

PYTHONPATH=/tmp/ada_transition_20261130/baseline_checkout/src:tests .conda/bin/python -m unittest test_nominal_hardware_placement.CompiledNominalTests.test_real_calibrated_model_selection_and_complete_plan_without_physics test_hardware_placement_integration.HardwarePlacementIntegrationTests.test_one_viewer_target_planning_packet_preview_and_readonly_execution_gate -v
```

Replays use locally generated trusted pickle snapshots, not arbitrary external
pickle input. The installed Ruff used here is
`/home/hao-fang/.cache/uv/archive-v0/ybMZaBS9Gm8eIiW3/bin/ruff`.

Unresolved operator decisions: the genuine left commanded release collision, contact
loss/sensitivity in the left fixture, remaining >100 ms solves, and actual released
object-pose uncertainty. Fixes requiring different objectives, release policy,
collision tolerance, deadlines or guards were not introduced.
