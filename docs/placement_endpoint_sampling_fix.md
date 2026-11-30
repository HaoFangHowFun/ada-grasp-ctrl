# Placement endpoint sampling roundoff (2026-11-30)

## Root cause and measured differences

`verify_plan()` correctly checks exact identity between the nominal Place sample
and `accepted_place_q56`. The shared `mpc.reference.linear_reference()` previously
computed `start + 1 * (end - start)` even at/after the endpoint. Subtraction/addition
roundoff need not reproduce the original end value.

The failed sources are under `output/simulation/mpc_20261130_104705/`.
The Place segment was reconstructed from the recorded `path_checks.json` Preplace
configuration and `placement_endpoint_preview.json` accepted Place configuration.
These are trajectory reference comparisons, not measured robot tracking errors.

| Source | Joint | Accepted (rad) | Old endpoint sample (rad) | Absolute error (rad) |
| --- | --- | --- | --- | --- |
| `attempt_0001/placement/target_0001` | `right_J4` | -0.000956796334055783 | -0.0009567963340557832 | 2.168404344971009e-19 |
| `attempt_0013/placement/target_0009` | `left_J1` | -0.5728486409183506 | -0.5728486409183504 | 2.220446049250313e-16 |
| same | `left_J5` | 0.23803519805742862 | 0.23803519805742868 | 5.551115123125783e-17 |
| same | `left_J6` | 1.2018624193579044 | 1.2018624193579042 | 2.220446049250313e-16 |

Maximum error was **2.220446049250313e-16 rad**. All other coordinates matched.
After the fix, all coordinates match exactly (maximum error **0**).

The target is passed directly from the accepted Place solution into the schedule;
it was not changed by planning or MPC. Verification occurs during preparation,
before the MPC episode exists. The faulty sampler already exists in HEAD and was
last changed in `6cb9933`; it was not introduced by the uncommitted Phase 2 integration.

## Minimal change

`src/ada_grasp_ctrl/mpc/reference.py` now returns a copy of the original start/end
when elapsed time is at or outside the segment boundaries. Interior linear
interpolation and finite-value/duration validation are unchanged.
`simulation_plan.verify_plan()` and its `np.array_equal()` check are unchanged;
no tolerance, new restrictions, solver mathematics or planner changes were added.

Regression tests in `tests/test_mpc_phase2.py` and
`tests/test_placement_execution.py` use the actual failing coordinates, check
endpoint/hold identity, interior interpolation and invalid-input rejection, and
prove that a real one-ULP change to accepted Place still fails verification.

## MuJoCo validation

The user's existing 8089 viewer was occupied and was left untouched. Validation
used the existing `prepare_execution()` and `SimulationExecutor` headlessly with
real object meshes, restored immutable settled snapshots, actual dynamics/contacts
and unchanged accepted selections/targets. A bootstrap rejects ROS imports. Each
run wrote fresh outputs; source artifacts/hashes were not edited. MPC target stayed
15 N and all existing guards/completion criteria were retained.

| Scene | MPC | Exact Place endpoint | Physical execution |
| --- | --- | --- | --- |
| Original failed right-side scene | OFF | 0 rad error | All 13 stages through Retreat completed |
| Same failed scene | ON | 0 rad error | Preparation succeeds; native MPC later reaches its existing 88-step budget without completion (last recorded force 14.5943 N); no carry executed |
| Existing representative scene, same target for both runs | OFF | 0 rad error | All 13 stages through Retreat completed |
| Same representative scene | ON | 0 rad error | Continuous Grasp/Squeeze MPC and full carry/release/retreat completed; no solver degradation; completion force 15.2570 N |

The original scene's MPC timeout is a separate existing completion failure, not
an endpoint mismatch; no controller tuning or guard bypass was used to conceal it.

Evidence:

- `output/simulation/endpoint_fix_20261130/report.json`: complete recorded joint
  differences and original-scene ON/OFF outcomes; per-run plans, physics and reports
  are in `mpc_off/` and `mpc_on/`.
- `output/simulation/endpoint_fix_representative_20261130/report.json`: representative
  ON/OFF outcomes, with corresponding per-run evidence.
- Drivers: `/tmp/endpoint_fix_replay.py`, `/tmp/endpoint_fix_representative.py`.
  Invoked with `PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl .conda/bin/python`.
  They require fresh output paths for reruns and do not operate hardware.

## Checks

- Focused: `PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl .conda/bin/python
  -m unittest test_mpc_phase2 test_placement_execution -v`: **24 passed**.
- Full suite: **861 tests; 758 passed, 101 skipped, 2 failed**. Log:
  `/tmp/endpoint_fix_full_tests.log`. Failures: the already-known
  `test_nominal_hardware_placement.CompiledNominalTests` no-feasible-candidate case,
  and `test_task1_active_pipeline.ActiveLauncherTests.test_explicit_one_command_routes_real_components_without_prompts`
  encountering the user's occupied 8089 port. The latter passes when only its port
  probe is mocked (all viewer/transport subprocesses are already mocked by that
  test); production code and the running viewer were untouched. Additional web
  tests skipped because the port was occupied.
- Fresh quick gate: `PYTHONPATH=src PYTHON_BIN=.conda/bin/python
  ADA_GRASP_CTRL_RELEASE_GATE_ROOT=/tmp/ada-endpoint-fix-release-20261130
  bash script/run_release_gate.sh quick` failed the Shadow inventory comparison.
  All 100 outputs were produced: 68 success / 4 failure / 21 invalid / 7 degraded,
  zero execution errors. The three per-sample differences exactly match the
  preceding Phase 2 gate; Allegro/LEAP were not reached. Golden files were unchanged.
  Log: `/tmp/endpoint_fix_release_gate.log`; exact differences:
  `output/simulation/endpoint_fix_20261130/quick_gate_difference.json`.
- `ruff check src tests script`, `python -m compileall -q src tests` and
  `git diff --check` passed. Only this fix's changed files were formatted; the global
  format check still reports the same eight unrelated pre-existing files.

The preceding uncommitted Phase 2 work and unrelated task documents were preserved.
No physical hardware test or commit was performed.
