# Continuous transition and placement MPC

Implementation date: 2026-11-30. Starting and final HEAD:
`7fe478a8d596706ab264f35a64423710c4976b83`. Changes remain uncommitted; no push was made.
The two pre-existing untracked documents in `agents/tasks/` are untouched.

The isolated controller now continues from native grasp through scheduled carry,
Place and Settle, in MuJoCo and the existing hardware IPC/stream interface.
**Implementation and offline integration are complete; physical validation is not
complete. No MPC ON case completed the checked return.** Actual experiments expose
placement error, contact-model error and hardware deadline misses. No real robot
motion, ROS driver launch or robot-side repository modification was performed.

## Implementation and scope

| Files under `src/ada_grasp_ctrl/` | Change |
| --- | --- |
| `dual_mpc/grasp_controller.py`, `config/base.yaml` | Stage 3/4 costs, independent gradients, existing constraints/solver, isolated weights |
| `dual_mpc/policy.py`, `controller.py` | Scheduled continuation with fixed target; native policy remains unchanged |
| `pipeline/mpc_episode.py` | Separate grasp and episode completion; executor-supplied phase, reference and elapsed time |
| `pipeline/simulation_executor.py` | Native-rate arm composition, continuous solver clock, timed Place/Settle and actual release boundary |
| `pipeline/mpc_handoff.py` | Runtime release copies and retained collision/separation checks from adaptive posture |
| `dual_mpc/worker.py`, `ros_execution/mpc_adapter.py`, `shared_stream.py` | Persistent worker, compatible JSON fields, 100 Hz composition, asynchronous checked handoff |

Tests: `test_dual_mpc_core_isolation.py`, `test_dual_mpc_integration.py`, and new
`test_dual_mpc_scheduled.py`. The configuration parity test excludes only the new
`scheduled_weights` section; all legacy resolved values and numerical parity
assertions remain. This report is the only documentation addition.

No changes to the original research controller/optimizer/policies, contact adapters,
robot assets, calibration, selector, inference, nominal planner, RRT implementation,
ROS publishers, dependencies, UI controls or CLI arguments. The preferred unchanged
shared utilities remain unchanged. MPC OFF, bimanual nominal dispatch, grasp-only
completion and the online simulation RRT unsupported boundary are retained.

## Mathematics and weights

For canonical contact forces **on the object by the hand**, with compression positive:

```
F = sum(f[::3]); w = G @ f
J3 = 10 (F - F_des)^2 + w.T diag(1,1,0,1,1,1) w
     + J_velocity + J_acceleration + J_contact_model
J4 = J3 + 100 min(0, w[2])^2 + e_p.T Wp e_p + e_R.T WR e_R
```

`F_des` is frozen at the existing run setting, default 15 N. Force uses N;
`G` retains the contact centroid and lever arms multiplied by 100, so torque uses
N cm. No COM, local contact moments or normalized wrench enters these costs.
World +Z is up; neither the palm local Z nor a negated tactile Fz is used.

Stage 3 fixes arm increments and uses the existing hand-only stiffness convention.
The executor independently evaluates the nominal timed arm at 25 Hz in the tested
simulation, or 100 Hz on the hardware stream. Measured joints drive contact FK.
Stage 4 restores full arm/hand stiffness and permits all six arm joints to realize
Cartesian corrections. Both stages remove the hard total-force equality, finger
guide and equal-joint-force objective; retain joint/velocity bounds, normal-force
contact consistency, friction cone, per-contact force bounds and the original
SLSQP rejection policy. Soft tangential consistency remains at its existing 0.1
weight whenever tangential consistency is not a hard constraint.

Final `task.control.scheduled_weights` in `dual_mpc/config/base.yaml`:

| Parameter | Initial trial | Final |
| --- | --- | --- |
| `force`, `down` | 10, 100 | 10, 100 |
| `wrench` | [1,1,0,1,1,1] | unchanged |
| `velocity_scale`, `acceleration_scale` (Stage 3) | 1, 1 | 10, 10 |
| `placement_velocity_scale`, `placement_acceleration_scale` (Stage 4) | 1 and 3 tested separately | 10, 10 |
| `palm` XYZ weights | [100000,100000,1000] | [10000,10000,5000] |
| `palm` world rotation weights | [100,100,10000] | [100,100,1000] |

Velocity/acceleration scales multiply the existing 0.01/0.001 regularizers;
contacting-joint weighting remains applicable. X/Y/yaw have stronger soft tracking,
not exact equality. Initial low regularization caused physical joint-limit
overshoot during Reorient. Stage 4 scale 1 also caused overshoot; scale 3 improved
flat-case tilt but still released without support and had more deadline misses.
At Z weight 1000 the flat right case ended Settle about 27 mm above the nominal
palm and released an unsupported object. Z weight 5000 established table contact
before release, at the cost of additional pressure and worse flat-case alignment.
These are measured compromises, not universal tuning or a guaranteed placement policy.

The Stage 4 orientation gradient uses the inverse SO(3) left Jacobian for
`Log(R R_nom.T)` and the actual LOCAL_WORLD_ALIGNED geometric Jacobian. It is checked
against independent finite differences at nonzero rotations with unequal weights,
including actual left/right CRX models. Jacobian evaluation recomputes errors from
its own input. The unilateral derivative is zero for Fz >= 0 and
`2 * down * Fz * G[2,:]` otherwise. Stage 1/2 gradients are unchanged.

A real trial exposed an accepted SLSQP command 3e-13 rad below a source joint limit.
For new stages with the active identity DoA/DoF mapping, the **same existing joint
limits** are additionally represented in solver box bounds, intersected with the
existing velocity bounds; representable endpoints stay inside those limits.
No tolerance, workspace clamp, force ceiling or measured-state clipping was added.

## Lifecycle and release

Native Pregrasp/Grasp/Squeeze still uses its original 0.1 s references, force ramp,
force completion and twice-path-length budget. Nonzero outward offset still starts
MPC at Pregrasp. Native completion skips obsolete native playback, then changes
`grasp_complete`, not `completed`, for full placement plans.

Lift/Reorient/Transport/Preplace map to Stage 3, Place/Settle to Stage 4. Later
references are supplied by the executor clock, never clamped to the grasp array.
One controller and worker persist; applied-command history crosses boundaries.
Stage 3 arm proposals cannot leak into Stage 4 as stale targets. Scheduled phases
retain their geometry and dwell; adaptive feedback does not redefine the next
nominal palm reference. There is no force stop or exact nominal Place-arrival gate.
The tested right Place and Settle durations remain 4.84 and 0.52 seconds.

The final bounded placement command defines release. Runtime copies hold its arm
pose through Release 1/2, use the existing release/default-hand targets and retain
the captured initial arm return target. Retiming and collision checking remain
outside the hardware publisher clock. Placement ends by time; asynchronous retained
connection checks can hold the boundary, without an added post-Place timer or
nominal-pose wait. Release uses the existing bounded command mechanism to preserve
acceleration continuity. Nominal packets and digests remain immutable.

Simulation retains static reference checks and reuses the observation-based nominal
object scene, transition checks and `check_retreat` separation policy for the adaptive
release/return connection. Hardware reuses `CarryChecks`. Simulation truth never
changes the control input or attachment. These static checks do not certify every
adaptive intermediate state. Release 2's existing 0.15 rad simulation hand tolerance,
0.01 rad arm tolerance and 8 s arrival timeout are unchanged.

## Actual MuJoCo experiments

Artifacts and reproduction drivers are under
[`output/simulation/transition_placement_validation_20261130/`](../output/simulation/transition_placement_validation_20261130/).
See `metrics.json` for per-phase timestamps, force RMS/mean/extrema and below/above
fractions, contact counts, raw measured/predicted wrench, objective terms, solve
latencies, palm/joint deviations, lift/retention, table force, intended-bottom-plane
tilt, first contact, final support, post-release motion and return error.
Each case retains `physics.jsonl`, `truth.jsonl`, `mpc_episode.json` when enabled,
`execution_report.json`, `case.json` and the unchanged input plan digest.

The real CLI/UI selected `right:right_full:c0275` and left mirrored
`left:right_full:c0237`; no selector modification or forced candidate ranking.
Object: `core_mug_a3cd44bbd3ba5b019a4cbf5d3b79df06`, scale 0.14, seed 4, P00 target.
The right target translated X by 20 mm. Both modes are **full**; all six mode
interfaces are tested, but physical two-/three-finger success is not claimed.
Paired replay uses the same saved scene, initial state, selected grasp and plan.
CLI drivers use isolated port 8091 and reject ROS imports.

Height mismatch raises only the fixture's physical table by 5 mm once the object
is in Transport. Tilt mismatch rotates that table 5 degrees about the intended
support point. Calibration, accepted plan, planning checks and controller inputs
are unchanged. No 10-degree experiment was needed after the 5-degree limitations.

Table entries are OFF -> ON. Settle force/pressure are means from **250 Hz physics**;
tilt is at the end of Settle, before release. The intended P00 bottom plane is
carried with the object and compared to the actual fixture table normal. This is
not an inference from zero torque. The object's true weight is approximately 1 N,
used only in metrics. Control observations are 10 Hz and reference logs 25 Hz;
reported impact peaks depend on the 0.004 s sampling interval.

| Case | Settle grasp force N | Settle downward hand force N | Settle table-force peak N | Pre-release tilt degrees | Result OFF / ON |
| --- | --- | --- | --- | --- | --- |
| Right flat | 22.88 -> 15.05 | 4.58 -> 1.67 | 6.14 -> 2.89 | 4.11 -> 8.29 | completed / return check rejected |
| Left flat | 18.58 -> 15.80 | 18.49 -> 3.86 | 20.17 -> 11.15 | 19.47 -> 12.04 | live joint overshoot / release connection collision |
| Right +5 mm table | 22.69 -> 15.04 | 5.94 -> 2.17 | 7.53 -> 3.47 | 4.20 -> 7.99 | completed / return check rejected |
| Right 5 degree table | 20.39 -> 15.05 | 12.00 -> 5.46 | 13.94 -> 6.90 | 14.94 -> 11.03 | completed / return check rejected |

Final ON artifacts are `right_on_final2`, `left_on_final2`, `height_on_final2`,
`tilt5_on_final2`; paired OFF artifacts end in `_off_final`. Earlier `*_on_final`
runs used Z weight 1000 and are tuning evidence only.

Right flat Stage 3: mean 14.892 N, RMS target error 0.161 N; Stage 4: mean 15.211 N,
RMS error 0.338 N. Left Stage 3: mean 14.214 N, RMS error 2.981 N; Stage 4: mean
14.967 N, RMS error 0.715 N. Left nominal OFF lost the object during carry, so its
later pressure comparison is **not** an equivalent successful-grasp baseline.
Final ON cases have table contact before release, but time-based completion still
provides no support guarantee, as the earlier unsupported trials demonstrate.

Downward pushing decreased in these paired cases. Alignment improved in the tilt
and left cases but worsened in the flat right/height cases. In the final flat right
Settle, palm deviations were approximately [0.70, -3.37, 19.87] mm and world rotation
[-0.0585, 0.1468, 0.00133] rad. Measured mean hand Fz was -1.715 N versus predicted
-0.0355 N. Thus the local stiffness model substantially mispredicts contact loading;
this is neither a table-contact model nor a guarantee of parallel placement or low
impact. Post-release settling can improve tilt independently of MPC alignment.

All final right ON cases complete Release 2, then the retained exact model-limit
check rejects measured fingers slightly below zero (roughly 1e-9 to 1e-7 rad from
MuJoCo soft limits). They never execute Retreat; flat right return error remains
0.600 rad. No measured clipping or tolerance relaxation was used to bypass this.
Left ON is rejected at the first release connection by the existing static collision
check; its arm return error is 1.107 rad. Left OFF reaches a 0.101 rad live joint
overshoot. These failures are retained, not counted as full pipeline successes.

Stage 4 right-flat solve median/p95/max: 58.4/123.0/152.3 ms, with 5/54 samples over
100 ms. Height: 9/54 misses; tilt: 28/54; left: 0/68, maximum 95.2 ms. No final ON
command solve was degraded. Timing is workstation measurement, with regression
workload during portions of validation, not a dedicated real-time benchmark.
Even raw solve time exceeds the unchanged hardware deadline in several cases;
hardware would reject those runs. Tactile/IPC overhead is additional.

## Offline hardware and regression evidence

Mock publication tests cover both sides, one worker, phase/reference timing,
continuous commands, native-rate nominal arm composition, full placement proposals,
retained dwell, release from a nonnominal arm pose, unchanged packet/digest and
Stage 4 deadline rejection. Real workers initialize on left/right models and reject
missing sensing without ROS; valid recorded hardware tactile progression and physical
hardware behavior are not claimed. Numerical tests cover zero/changing contacts,
force increase/decrease, rejection policies, gradients and all six mode interfaces.

- Initial baseline: 863 tests, 760 passed, 101 skipped, 2 failed. Failures:
  calibrated nominal selection and active launcher with occupied 8089.
- Final focused run: **61 passed**. Final full suite: **871 tests, 779 passed,
  90 skipped, 2 failed** (231.436 s); the preceding full run had the same counts.
  The launcher passed once 8089 was free; the previously skipped hardware viewer
  test then ran and failed with `NO_FEASIBLE_GRASP`. Repeating that exact test from
  an untouched HEAD extracted under `/tmp/ada_transition_20261130/baseline_checkout`
  reproduces the failure. The other failure remains calibrated nominal selection.
- Ruff lint, compileall and diff whitespace checks pass. Global format check retains
  eight pre-existing unrelated files; changed Python files are formatted.
- Fresh quick gate: Shadow 68 success / 4 failure / 21 invalid / 7 degraded,
  zero execution errors, all 100 outputs. The same three exact classification
  differences as the baseline report remain (`quick_gate_difference.json`). Gate
  failed; Allegro/LEAP were not reached. No golden or comparison tolerance changed.

Environment: maintained `.conda`, Python 3.10.20, NumPy 1.26.4, SciPy 1.15.3,
MuJoCo 3.6.0, Torch 2.2.2; see `environment.json`. Logs are also retained under
`/tmp/ada_transition_20261130/`.

## Reproduction and operator handoff

From the repository root, with a fresh output directory:

```bash
export PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl
.conda/bin/python -m unittest discover -s tests -p 'test_dual_mpc*.py' -v
.conda/bin/python -m unittest discover -s tests -p 'test_shared_executor.py' -v
.conda/bin/python -m unittest discover -s tests -p 'test_placement_execution.py' -v
.conda/bin/python -m unittest discover -s tests -v
.conda/bin/python -m compileall -q src tests
ruff check src tests script
ruff format --check src tests script
git diff --check

PYTHONPATH=src PYTHON_BIN=.conda/bin/python \
  ADA_GRASP_CTRL_RELEASE_GATE_ROOT=/tmp/ada_transition_quick_NEW \
  bash script/run_release_gate.sh quick

.conda/bin/python output/simulation/release_alignment_validation_20261130/cli.py \
  --placement-execute --mpc --output-root output/simulation/transition_NEW

.conda/bin/python output/simulation/transition_placement_validation_20261130/replay.py \
  output/simulation/transition_placement_20261130_right_on_v1/session/attempt_0001/placement/target_0002/simulation_plan.json \
  output/simulation/transition_placement_validation_20261130/replay_NEW --mpc
```

The actual focused command additionally loads `test_dual_mpc_core_isolation`,
`test_dual_mpc_integration`, `test_dual_mpc_scheduled`, `test_shared_executor`,
`test_placement_execution`, `test_unified_publisher`, `test_timed_trajectory` with
`PYTHONPATH=src:tests`. Installed Ruff is
`/home/hao-fang/.cache/uv/archive-v0/ybMZaBS9Gm8eIiW3/bin/ruff`.
For perturbations append `--height 0.005` or `--tilt 5` to the **test driver**;
omit `--mpc` for its paired OFF run. `left_cli.py` in the artifact directory records
the left GUI setup. `invocation.json` in each CLI root records the exact real command.

Operator-only hardware command, **not executed by the agent**:

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH ROS_DOMAIN_ID=87 \
  .conda/bin/python script/run_dual_grasp_pipeline.py \
  --environment hardware --ros-domain-id 87 \
  --selector hierarchical --arms auto --grasp-model native_multimode \
  --placement-aware --placement-execute \
  --output-root "output/hardware/transition_placement_mpc_$(date +%Y%m%d_%H%M%S)"
```

Use the existing 8089 review/Execute workflow, enable MPC and retain 15 N for the
first operator experiment; confirm the selected mode is single-arm. Bimanual remains
nominal. New-stage tuning is only in the isolated `scheduled_weights` section,
optionally through the existing MPC config overrides. No new manual confirmation
point, force adaptation, support detector, retry planner or safety bypass was added.
The observed deadline and release/return blockers remain unresolved prerequisites
for claiming successful hardware or full physical MPC ON validation.
