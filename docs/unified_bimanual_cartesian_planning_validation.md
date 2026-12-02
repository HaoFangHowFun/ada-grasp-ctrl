# Unified checked single-arm / bimanual simulation planning

Implemented from `c9f537224c3359c0ca1b4f5c739b6f5a2451f53f`, using the actual local checkout.
The default hierarchical simulation path evaluates paired candidates, prepares a checked prefix through
Settle, and uses the shared executor with measured-state Release/Retreat. After the operator-approved
5-degree planning-copy allowance and shared RRT retreat follow-up, the frozen large-can replay now reports
**completed**, with both arms returned to their captured initial configuration. The original failed replay
below is retained as historical evidence; the final section records the superseding successful run.
No hardware operation, new dependency, bimanual MPC, or golden promotion was performed.

The pre-existing JSON normalization change in `simulation_placement.py`, its `test_continuous_branch.py`
regression, and the two unrelated untracked task notes were preserved.

## Implementation and reuse

- `pipeline/placement_preview.py`, `dual_runner.py`: remove the obsolete paired filtering/planner prerequisite.
  Native availability, enabled arms, ranking, `both_only` prerequisites, and inference caching remain authoritative.
  Endpoint-only previews retain their endpoint-only label. Reviewed execution uses the cached accepted plan.
- `pipeline/simulation_placement.py`, new `paired_simulation_placement.py`: dispatch on canonical `required_arms`.
  The single-arm implementation remains in place. The paired adapter uses the existing preshape, 0–50 mm
  backoff search, full finger/arm transitions, attachments, phase order, timing, and revision/hash binding.
- New `pipeline/paired_cartesian.py`, `cartesian_approach.py`: interpolate both wrist targets on common progress;
  reuse per-arm IK, bounded seeds, jump/equivalence constants, and posture preference. The intermediate beam
  is bounded by the existing seed count. Jointly check every retained connector. Adopt forward endpoints;
  use existing checked 12-DoF RRT/shortcutting only for approach fallback, without an unchecked connector.
- `pipeline/nominal_placement.py`: extract the existing strict paired connector checker and reuse it for
  bounded continuous object-space paths. Preserve its 1 mm / 0.01 rad wrist **and relative-wrist** bounds.
  Nominal source attachments are `inverse(T_W_O_source) @ T_W_H_squeeze[side]`; expected relative pose is
  `inverse(A_left) @ A_right`. Carry has no unconstrained RRT or warning-only fallback.
- `pipeline/continuous_branch.py`, `robot_environment/posture.py`, `placement/feasibility.py`,
  `grasp_selection/multi_arm.py`: publish both adopted endpoints, retain ordered placement alternatives,
  distinguish expected paired IK/collision rejection from unexpected solver errors, and preserve candidate order.
- `pipeline/placement_execution.py`, `simulation_placement.py`: validate both active blocks on the same
  56-axis piecewise-linear schedule and preview the nominal attached object using the adopted source wrist.
- `pipeline/release_aware.py`, `mpc_retreat.py`, `mpc_handoff.py`,
  `motion_planning/simulation_tail_collision.py`: generalize the existing measured/command reconciliation,
  opening guide and separation checks to both hands. The existing bounded release search uses 12 arm axes
  plus one common opening progress. After release, the actual observed object stays as static collision
  geometry. Paired retreat now uses the same direct-first checked RRT return as single-arm retreat, searching
  12 arm axes without a mandatory Cartesian lift; the full executable connection is checked again.
- `script/validate_release_aware_simulation.py`: also replay saved targets that originally had no selected
  endpoint, retain input hashes, and record both MPC dispatch states. No new inference is invoked.

The explicit legacy `rrt_connect` route retains its original semantics. Single-arm native/extended Stage 2,
Stage 4, posture hold, completion/timeout behavior, force settings, 25 Hz nominal / 250 Hz physics,
10 Hz MPC solves / 50 Hz MPC commands, explicit squeeze ratio 2.0, and 5-degree live measured tolerance
are unchanged. Source limits remain unchanged; the operator-approved measured planning-copy allowance is now
5 degrees on either side of each limit. Raw physics and commanded joint limits are not widened.
Finite collision sampling is not a continuous geometric proof; a nominal attachment is not grasp evidence.

Tests were added to the existing bimanual, selection retry, tail-collision and placement-web suites. They
cover shared progress and timing, endpoint adoption, paired RRT fallback, forbidden connectors, relative
drift, candidate retries, cancellation/errors, cached/hash-bound publication, both MPC states, actual-state
tails, common opening progress, and real Viser/WebSocket review/Execute/edit/reset behavior.

## Original frozen large-can evidence (before approved follow-ups)

Original input:
`output/simulation/squeeze_cases_20261202_003635/attempt_0007/placement/target_0010/`.
Object `ddg_gd_can_poisson_016`, scale 0.267, source XY `[0.45, -0.45]`, original target revision 10.
The scene, settled robot/object state, candidates, destination and effective configuration were available.
An accepted endpoint/plan was absent because the original selector disabled all ten paired candidates.
This is a cached-input replay, not fresh inference or an easier replacement fixture.

Evidence root: `output/simulation/unified_bimanual_validation_20261202/`.
Each replay's `case.json` records all input SHA-256 values. Principal identities:

| Input | SHA-256 |
| --- | --- |
| `object/object.npz` | `c49cf5056ab8481e40458b23f7b44d8187882ed5bdecfcaf66013cdc0b3d9d83` |
| `settled_state.npz` | `306dcfd74ae7f69592495974ce0211e951353a38381225bcb793791e6121e9e4` |
| `simulation_candidates.json` | `695d1a37dd0f17991671778b3b766aded048b51f3766388785c12e7efc8c3adc` |
| `placement_target.json` | `2ff2e55aaac8ce26f1ae01e1fdc7fd61c2364c34a66b9ef26c5d1a320467890d` |
| `effective_config.yaml` | `100200cbe7eae4a17d90545ac51bb83bf65092bb015c49696ca66908816089a9` |

`auto`, `both_only`, and `final_auto` all evaluate 10 candidates: three pass grasp/place endpoint checks.
The first complete checked branch is **`both_full:c0473`, grasp seed 0, placement seed 0**.
`auto` selection/planning takes 21.605 s; `both_only` takes 21.739 s on this machine. Their complete schedules
and adopted endpoints are exactly equal. `final_auto` adds final reporting fields and per-phase planning times;
its complete executable schedule is also exactly equal to the `auto` plan executed by `off`.

Both dispatch checks use that same paired plan: checkbox OFF is nominal; checkbox ON is inactive MPC with
reason `bimanual_nominal`. No redundant MPC-ON physics run was made. The actual checkbox remains requested
and the UI explicitly reports nominal paired dispatch.

Approach needs the existing **20 mm** backoff and checked **12-DoF RRT**; bounded Cartesian continuation fails
near progress 0.51. The accepted approach's left/right FK path lengths are **0.551369 / 0.568908 m** versus
endpoint distances **0.397504 / 0.177235 m**; largest adjacent joint steps are **0.114031 / 0.121310 rad**.
The accepted RRT search takes 2.912 s in `final_auto`; total prefix preparation is 15.321 s including failed
offset attempts. Pregrasp FK residuals for left/right are below `7e-16 m / 2e-15 rad`; Place residuals are
below `9e-15 m / 8e-14 rad`. These tiny endpoint residuals do not describe physical tracking accuracy.

| Phase | Planning method/status | Planning s (`final_auto`) | Reference motion s | Actual elapsed s (`off`) |
| --- | --- | ---: | ---: | ---: |
| Above object | Checked paired RRT + preshape | Approach attempts recorded separately | 48.400 | 48.720 |
| Pregrasp | Forward paired Cartesian endpoint + checked finger connector | 0.305 | 5.285 | 5.600 |
| Grasp | Same | 0.059 | 2.200 | 2.520 |
| Squeeze | Same | 0.187 | 2.200 | 2.520 |
| Lift | Checked object interpolation / dual IK | 2.133 | 5.941 | 6.280 |
| Reorient | Same; original target requires no rotation | 0.061 | 2.200 | 2.520 |
| Transport to Preplace | Checked object interpolation / dual IK | 1.403 | 3.943 | 4.280 |
| Place | Same | 2.126 | 5.390 | 5.400 |
| Settle | Checked stationary endpoint | Included in total | 0.500 | 0.520 |
| Release 1 | Runtime actual-state direct checked opening | In runtime report | 0.500 | 0.520 |
| Release 2 | Same; existing arrival completion | In runtime report | 1.000 | 4.960 |
| Retreat | Measured boundary rejected | No path accepted | — | Not executed |

Actual elapsed time includes existing dwell/arrival behavior and clock quantization. Reviewed prefix total
including dwell is 78.159 s. No Reorient geometry or speed was shortened to achieve this result.

On executable Carry connectors, maximum wrist position/orientation errors are `1.334e-5 m / 2.164e-5 rad`;
maximum relative errors are `1.681e-5 m / 2.072e-5 rad`. Per-arm joint jumps, travel, and FK metrics are saved in
`path_checks.json`; object waypoint/attachment and connector residual evidence is in `simulation_plan.json`.

### Physical outcome and remaining blocker

`off/execution_report.json`, `physics.jsonl`, `truth.jsonl`, `force_evidence.jsonl`,
`physical_summary.json`, and `measured_attachments.json` distinguish these outcomes:

- Maximum measured lift: **0.129663 m**. Both hands have positive object contact load in every sampled Lift,
  Reorient, Transport and Place frame. Object/table load is zero throughout Reorient/Transport;
  sampled robot/table load is zero throughout the episode.
- Physical attachment is imperfect: during Transport the maximum left/right object-relative attachment
  position drift is **31.06 / 69.18 mm**; relative-wrist drift reaches **45.02 mm / 0.06638 rad**.
  These are raw measured FK diagnostics, computed without clipping or physics steps, not planning acceptance.
- At Settle, object pose error is **14.31 mm / 0.22670 rad**, support-face tilt **7.55 degrees**.
  Release commands complete, but both hands still register object contact. After Release 2 the pose error
  is **40.27 mm / 0.26547 rad**, tilt **15.21 degrees**. Complete separation/stable placement is not established.
- At simulation time **84.36 s**, Retreat planning rejects `left_index_PIP=-0.00782220655`,
  `left_index_DIP=-0.00360663225`, and `right_thumb_IP=-0.00175027251` rad against zero lower bounds.
  These exceed the existing `1e-5 rad` lower planning-copy allowance. Raw values, bounds and call stack are in
  `off/joint_validation_failures.jsonl`. The 5-degree *live* tolerance does not authorize these planning states.
  Final status is **`motion_failed`**, not pipeline completion. No clipping, new waiting gate or retry was added.

Real paired Retreat success is therefore unverified for this frozen physical case. Analytical tests exercise
checked paired lift/return and retained released-object geometry. Addressing physical release/limit behavior
requires a separate decision; this implementation does not silently change the agreed numerical policies.
The detergent approach case was not retuned or rerun.

## Validation and reproduction

Use a fresh output directory for every replay. Commands actually run from the repository root:

```bash
export PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case_root=output/simulation/squeeze_cases_20261202_003635/attempt_0007/placement/target_0010
run_root=output/simulation/unified_bimanual_validation_20261202
.conda/bin/python script/validate_release_aware_simulation.py "$case_root" "$run_root/auto" --retry --planning-only --grasp-mode auto
.conda/bin/python script/validate_release_aware_simulation.py "$case_root" "$run_root/both_only" --retry --planning-only --grasp-mode both_only
.conda/bin/python script/validate_release_aware_simulation.py "$case_root" "$run_root/off" --use-plan "$run_root/auto/simulation_plan.json"
.conda/bin/python script/validate_release_aware_simulation.py "$case_root" "$run_root/final_auto" --retry --planning-only --grasp-mode auto
.conda/bin/python "$run_root/analyze_attachments.py"
```

Focused regression command (**171 tests passed**, `/tmp/unified-bimanual-targeted.log`):

```bash
.conda/bin/python -c 'import torch; import unittest; unittest.main(module=None, argv=["unittest", "test_bimanual_placement", "test_nominal_hardware_placement.NominalPlannerTests", "test_continuous_branch", "test_cartesian_approach", "test_cartesian_carry", "test_simulation_object_approach", "test_simulation_placement_retry", "test_release_aware", "test_simulation_tail_collision", "test_mpc_retreat", "test_simulation_planning_state", "test_dual_mujoco_simulation", "test_simulation_mpc_stability", "test_simulation_mpc_bounds", "test_dual_mpc_scheduled", "test_dual_mpc_integration", "test_mpc_posture_maintenance", "test_mpc_contact_completion", "test_rrt_placement", "-q"])'
```

The new real-8089 cached paired UI test passed independently (`/tmp/paired-default-ui.log`):

```bash
.conda/bin/python -c 'import torch; import unittest; unittest.main(module=None, argv=["unittest", "test_placement_aware_web.PlacementAwareWebTests.test_default_paired_cached_review_mpc_dispatch_edit_and_reset", "-v"])'
```

It uses synthetic endpoint geometry and real Viser/WebSocket/MuJoCo APIs. It proves review/dispatch/revision/reset
integration, not a browser-rendered or physical large-can success. No user's running viewer was stopped.
Final selection/paired regressions also passed (38 tests, `/tmp/unified-bimanual-selection-final.log`).

```bash
.conda/bin/python -c 'import torch; import unittest; unittest.main(module=None, argv=["unittest", "discover", "-s", "tests", "-v"])'
.conda/bin/python -m compileall -q src tests script
ruff check src tests script
ruff format --check src tests script
git diff --check
PYTHONPATH=src PYTHON_BIN="$PWD/.conda/bin/python" \
  ADA_GRASP_CTRL_RELEASE_GATE_ROOT=/tmp/ada-unified-bimanual-quick-20261202 \
  bash script/run_release_gate.sh quick
```

`ruff` resolves to `/home/hao-fang/.cache/uv/archive-v0/ybMZaBS9Gm8eIiW3/bin/ruff`.
Lint, compilation and whitespace checks pass. Whole-repository format checking reports the same eight unrelated
pre-existing files; changed Python files pass formatting. The maintained quick gate runs Shadow and fails the
retained classification inventory: **68 success, 4 failure, 21 invalid, 7 degraded, 0 execution errors**.
This matches the December 2 handoff; Allegro/LEAP are not reached. No release-gate pass is claimed.

The first full discovery ran 988 tests (including duplicate inherited tests subsequently removed), with three
failures and 90 skips. All three failures were then reproduced on untouched HEAD in
`/tmp/ada-bimanual-head-6nxzp1mv`, with the same local calibrated assets linked in:

1. `test_dual_mujoco_web...test_preview_execute_hold_reset_same_server_and_passive_editor`: stale expected
   `Total fingertip ΣFn` label versus the already existing Whole-hand HUD.
2. `test_hardware_placement_integration...test_one_viewer_target_planning_packet_preview_and_readonly_execution_gate`:
   synthetic hardware fixture selects no feasible grasp.
3. `test_nominal_hardware_placement...test_real_calibrated_model_selection_and_complete_plan_without_physics`:
   selected endpoint is `None`.

Baseline log: `/tmp/unified-bimanual-baseline-assets.log`. The first isolated baseline attempt lacked the
local `output/dual_arm` fixture link and was inconclusive; only the asset-complete rerun supports this comparison.
Final discovery: **987 tests, 894 passed, 90 skipped, the same 3 baseline failures**
(`/tmp/unified-bimanual-final-full.log`, 216.023 s). Final endpoint-publication checks separately pass
21 tests (`/tmp/unified-bimanual-endpoints-final.log`).

The final `review/` replay uses the final published attachment-derived Place targets and paired label.
It selects the same branch in 15.119 s of prefix preparation; its full schedule and all nominal endpoints
are exactly equal to the `auto/` plan physically executed by `off/`. No newer trajectory is substituted for
that physical evidence. This last replay was run with:

```bash
.conda/bin/python script/validate_release_aware_simulation.py "$case_root" "$run_root/review" --retry --planning-only --grasp-mode auto
```

All logs are also copied to the evidence root's `checks/`. `validation_manifest.json` records the current
source hashes, input identities, output hashes, and the exact executable-geometry equality checks.
The unchanged-HEAD comparison ran the following command in `/tmp/ada-bimanual-head-6nxzp1mv` (extracted with
`git archive HEAD src tests script pyproject.toml README.md AGENTS.md`, with existing local asset directories linked):

```bash
PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/hao-fang/hugs-workspace/ada-grasp-ctrl/.conda/bin/python -c 'import torch; import unittest; unittest.main(module=None, argv=["unittest", "test_dual_mujoco_web.SimulationWebTests.test_preview_execute_hold_reset_same_server_and_passive_editor", "test_hardware_placement_integration.HardwarePlacementIntegrationTests.test_one_viewer_target_planning_packet_preview_and_readonly_execution_gate", "test_nominal_hardware_placement.CompiledNominalTests.test_real_calibrated_model_selection_and_complete_plan_without_physics", "-v"])'
```

The existing user command remains sufficient, with optional `--grasp-mode both_only` and no planner override:

```bash
.conda/bin/python script/run_dual_grasp_pipeline.py \
  --environment simulation --selector hierarchical --arms auto --grasp-model native_multimode \
  --placement-aware --placement-execute --output-root "output/simulation/manual_$(date +%Y%m%d_%H%M%S)"
```


## Approved follow-ups: 5-degree boundary and shared RRT retreat (2026-12-02)

The operator explicitly approved a 5-degree measured planning-copy allowance, followed by changing paired
retreat to match single-arm retreat. These supersede the original prompt's mandatory paired Retreat Lift.

`simulation_planning_state.py` projects only the planning copy to source bounds for excursions up to 5 degrees;
raw measurements are preserved. Larger/nonfinite states remain rejected. Its regression covers both bounds,
representative arm/finger joints, exact 5-degree acceptance, and rejection above that allowance.
The intermediate replay `output/simulation/planning_five_degree_20261202/off` cleared the joint-boundary
failure but rejected the Cartesian lift's starting contact (`right_thumb_DP` / object, 6.43 mm overlap in
planning geometry). This is not a measurement of physical penetration.

`mpc_retreat.py` now sends both arms directly to `plan_retreat` after the existing measured/command
reconciliation. That shared planner recomputes initial contacts at the actual planning start, tries the
checked direct connection, and uses 12-DoF RRT-Connect when needed. It retains shortcutting, separation and
collision checks, complete execution-curve validation, final clear-goal validation, and arrival/dwell checks.
There is no separate Cartesian lift or new numerical tolerance. Single-arm and hardware paths retain their
existing behavior; legacy schedule/config fields remain readable.

Fresh evidence: `output/simulation/paired_rrt_retreat_20261202/`, with `summary.json`,
`validation_manifest.json`, current logs in `checks/`, and the complete execution in `off/`.

- Execution: **completed**, `pipeline_completed=true`; retreat uses **rrt_connect**, 42 iterations,
  742 collision queries, 0.2812 seconds planning, 0.3630 seconds total runtime boundary preparation.
- Retreat executes for 30.64 simulated seconds and finishes at simulation time 115.00 seconds.
- Final maximum arm error: left 0.0016454 rad, right 0.0006525 rad; both satisfy the retained 0.01-rad
  arrival tolerance. Both arms reach the captured initial configuration within that tolerance.
- Physics, object-truth and force records before Retreat are byte-identical prefixes of the intermediate
  5-degree replay; all preceding phase events are exactly equal.
- At completion, recorded hand-object force is zero for both hands; object-table support is 0.9168 N
  against object weight 0.9810 N. These observations establish this recorded outcome, not an aggregate
  physical placement accuracy or success-rate claim.
- Focused regression: **35 tests passed**. Coverage includes paired direct return, a blocked direct path
  requiring real RRT, full command/finger preservation, and rejection of an impossible collision scene.
- Full suite: **988 tests, 895 passed, 90 skipped, the same 3 baseline failures** listed above (215.819 s).
- Ruff lint, changed-file format, compileall, and diff whitespace checks pass. The maintained quick gate
  retains the known Shadow classification mismatch: 68 success, 4 failure, 21 invalid, 7 degraded,
  0 execution errors. Allegro/LEAP are not reached; no full gate pass is claimed.

Commands (maintained Python 3.10 environment; `torch` loaded before Pinocchio):

```bash
export PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.conda/bin/python -c 'import torch; import unittest; unittest.main(module=None, argv=["unittest", "test_mpc_retreat", "test_bimanual_placement", "test_simulation_planning_state", "test_simulation_tail_collision", "-v"])'
.conda/bin/python -c 'import torch; import unittest; unittest.main(module=None, argv=["unittest", "discover", "-s", "tests", "-v"])'
.conda/bin/python script/validate_release_aware_simulation.py \
  output/simulation/squeeze_cases_20261202_003635/attempt_0007/placement/target_0010 \
  output/simulation/paired_rrt_retreat_20261202/off \
  --use-plan output/simulation/unified_bimanual_validation_20261202/auto/simulation_plan.json
PYTHON_BIN="$PWD/.conda/bin/python" ADA_GRASP_CTRL_RELEASE_GATE_ROOT=/tmp/ada-paired-rrt-quick-20261202 \
  bash script/run_release_gate.sh quick
.conda/bin/python -m compileall -q src tests
ruff check src tests script
ruff format --check src/ada_grasp_ctrl/pipeline/mpc_retreat.py tests/test_bimanual_placement.py tests/test_mpc_retreat.py
git diff --check
```

The requested interactive preview was served at `http://127.0.0.1:8090`, using the exact recorded `q56` and object
poses from this run's `physics.jsonl`. It offers Play, speed, frame seeking and phase selection. It reconstructs
visual geometry in a fresh temporary directory and only calls `mj_forward`; it never advances physics or
sends robot commands. The temporary helper is `/tmp/ada_paired_pick_place_preview.py`, also copied into
`checks/preview.py`. HTTP and Viser WebSocket scene/control delivery were verified. The operator reviewed the
result and requested closure; the preview server was stopped before commit and push.
