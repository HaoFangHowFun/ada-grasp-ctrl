# Phase 1: isolated MPC core

The `ada_grasp_ctrl.dual_mpc` package is an independently owned copy of the validated
**single-arm** Ours algorithm. It does not implement coupled bimanual control or
connect to the Shared Executor. No hardware validation was performed.

Baseline: `40a5f0d1cffcd61a3970210a512a40b2177fb85a`.
Inspected HEAD: `0bbbfce6d8d9ad2108d50cbafc1a2aacf8da4f6e`.
The relevant original core, policy, adapter, native/worker/observation/offline
construction, configuration and Sharpa experiment configuration/model sources
have no intervening differences from that baseline. The two pre-existing untracked
files under `agents/tasks/` were preserved.

## Files and construction

| Changed file | Source / purpose |
| --- | --- |
| `src/ada_grasp_ctrl/dual_mpc/__init__.py` | Exports `Controller`, `GraspController`, `make_runner` |
| `src/ada_grasp_ctrl/dual_mpc/grasp_controller.py` | Complete baseline `utils/grasp_controller.py`; only imports redirected |
| `src/ada_grasp_ctrl/dual_mpc/optimization.py` | Byte-identical baseline `optimization.py` |
| `src/ada_grasp_ctrl/dual_mpc/policy.py` | Copies `WrenchControlPolicy` and `_CoordinatedWrenchPolicy` from `optimized_runner.py` |
| `src/ada_grasp_ctrl/dual_mpc/controller.py` | Copies `right_full_control.Controller`, its mode/time constants, and adds explicit `make_runner` |
| `src/ada_grasp_ctrl/dual_mpc/config/__init__.py` | Hydra composition of this package's defaults |
| `src/ada_grasp_ctrl/dual_mpc/config/base.yaml` | Copied control defaults, independent Sharpa force target and debug default |
| `tests/test_dual_mpc_core_isolation.py` | Focused numerical, failure and isolation regression |
| `docs/dual_mpc_core_isolation.md` | This handoff |
| `pyproject.toml` | Includes `dual_mpc/config/*.yaml` in package data |

The proposed layout is retained. `config/` is a Python package to support Hydra's
module-based composition. The simulation episode entry function and unrelated
right-full validation/interpolation helpers were not copied; the entire grasp
controller, including its existing ancillary methods, was retained without a
numerical rewrite. Policy/controller class ASTs match the baseline exactly.

`make_runner(robot, robot_adaptor, path_approach, path_squeeze, overrides=())`
constructs the isolated `GraspController` directly with independent configuration.
It returns the existing runner state shape, then `Controller("ours").reset(runner)`
binds the isolated policy. The caller supplies paths sampled at 0.1 seconds and
an episode-local robot adapter. This avoids calling the legacy `mpc.offline.make_runner`,
which would instantiate the research core. As with the original low-level adapter,
`reset` accepts supplied runner state; use the new factory to establish isolation.

Only the shared packaging manifest was edited (one package-data entry). All original
MPC source, configuration, runtime factories and entry points remain unchanged.
There is no worker copy, new CLI, publisher, dispatch, safety condition or dependency.

## Effective parameters

Historical construction was traced through `worker -> selected_runner/make_runner
-> crx_sharpa_right_evaluation.make_config -> sharpa_regression.phase_config
-> phase_comparison.build_config -> base + task/control_eval + hand/dummy_arm_sharpa_right`.
The native adapter fixes the period at 0.1 s. The historical `right_full.yaml`
frequency is also 10 Hz. The 100 Hz command publisher is execution infrastructure,
not part of this isolated algorithm.

All **28 top-level `task.control` fields**, including nested objective weights and
solver settings, were compared in resolved form with `make_config` using the report
referenced by the November 13 milestone manifest. They match. The phase configuration
changes simulation friction to `[0.8, 0.02]`, initialization/contact admission settings,
grasp preparation and recording; it does not override `task.control`. Those simulation
settings are outside this core's contact-observation interface and were not copied.

Key unchanged values (the complete authority is `dual_mpc/config/base.yaml`):

- `Ke_scalar=100000`, clipped actuator gains in `[0, 1000]`, controller friction `mu=0.3`.
- Initial stage 1 and force reference `0.2 N`; wrench-balance threshold `0.2`.
- Final total normal force `15 N`; force increment `15 / len(path_squeeze)`;
  trajectory upper bound `15.2 N`.
- Both SLSQP solves: `ftol=1e-6`, `maxiter=200`. Default rejected-command policy:
  `apply_candidate`, retaining rejection/degradation diagnostics.
- Free stage switching and Stage 2 after the full path remain enabled. Completion
  remains `index >= len(qpos_path)` and force **strictly greater** than the final
  target; step budget remains twice the path length.

`load_config(overrides)` reads only the new package. For example,
`hand.controller.final_sum_force=12` retains the original interpolation semantics;
`task.control.final_sum_force=9` takes precedence over that hand default. Nested
solver/policy overrides use the original Hydra field names. No research configuration
fallback or runtime root activation is used.

Shared dependencies are `ContactObservation` and the existing contact/tactile
adapters, `EpisodeStep`/`StepControl` and runner contracts, robot models/metadata,
FK/Jacobian adapters, transform utilities in `mr_utils`, schema/error contracts,
and NumPy/SciPy/Hydra/OmegaConf. Robot gains, joint order and velocity/position limits
remain caller-supplied model metadata, so changing those inputs can change behavior;
isolation does not freeze robot assets, calibration, infrastructure or numerical
library versions. No remaining research-side policy, optimizer helper or algorithm
configuration is used by the new factory/control path.

## Minimal offline evaluation

This runnable example uses the deterministic synthetic robot fixture from the new
test file. It executes real SLSQP and performs no actuator writes:

```bash
PYTHONPATH=src:tests .conda/bin/python - <<'PY'
from ada_grasp_ctrl.dual_mpc import Controller, make_runner
from test_dual_mpc_core_isolation import (
    CartesianKinematics, robot_fixture, paths, observation, state,
)

approach, squeeze = paths()
runner = make_runner(robot_fixture(), CartesianKinematics(), approach, squeeze)
controller = Controller("ours")
controller.reset(runner)
obs = observation(count=2, force=2.0)
sample = state(runner, obs)
command = controller.step(sample, obs, 0.1, timestamp=obs.timestamp)
print(command.target_qpos_a)
print(controller.diagnostics()["stage"])
print(runner.grasp_ctrl.r_data["solver_diagnostics"])
PY
```

For real-model offline inputs, supply the existing robot and `RobotAdaptor` plus
sampled approach/squeeze references to the same factory, then supply matching
`EpisodeStep` and `ContactObservation` inputs. Import Torch before Pinocchio as in
the existing worker. No production pipeline is integrated in this phase.

## Verification

Used the existing `.conda` Python 3.10.20, NumPy 1.26.4, SciPy 1.15.3 environment;
`PYTHONPATH=src` removes inherited ROS Python 3.12 paths. No dependencies installed.
The existing cached Ruff binary was added to PATH for lint commands.

```bash
export PATH="$PWD/.conda/bin:/home/hao-fang/.cache/uv/archive-v0/ybMZaBS9Gm8eIiW3/bin:$PATH"
PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl python -m unittest discover -s tests -p test_dual_mpc_core_isolation.py -v
PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl python -m unittest discover -s tests -p 'test_mpc*.py' -v
PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl python -m unittest test_optimization test_right_full_control test_dual_mpc_core_isolation -v
PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl python -m unittest discover -s tests -v
python -m compileall -q src tests
ruff check src tests script
ruff format --check src tests script
ruff format --check src/ada_grasp_ctrl/dual_mpc tests/test_dual_mpc_core_isolation.py
git diff --check
```

- Focused core: **6 passed, 0 skipped, 0 failed**. The synthetic Cartesian robot
  supplies exact FK/Jacobians; no solver, stiffness, optimization callback or policy
  is mocked for numerical parity. Cases cover empty/single/balanced contacts, Grasp
  and Squeeze, first-step Squeeze, switching back, forced Stage 2, force cap/options,
  initialization/reset, command/delta/contact forces, objective/constraint solver
  diagnostics, completion boundary and all three failure decisions. Rejection is
  induced with a real `maxiter=1` solve. Retained repository tolerances:
  `rtol=1e-5`, `atol=1e-6`; timing diagnostics excluded, decisions compared exactly.
- Isolation: original constructors, policy methods and numerical helper symbols
  are patched to raise while the isolated path still constructs and solves. Config
  instances are independent; resolved defaults and override precedence match.
- Legacy MPC group: **38 passed, 11 skipped, 0 failed** (49 total).
- Optimization/right-full/core group: **37 passed, 8 skipped, 0 failed** (45 total;
  includes the six focused tests).
- Full unit suite: **756 passed, 90 skipped, 2 failed** (848 total, 217.427 s).
  Failures are the existing placement tests listed below; the six new tests passed.
- Whole-repository Ruff lint and compile checks passed. Whole-repository format
  check reports eight pre-existing files; the new files pass. Original files were
  not reformatted.
- A wheel was built with `pip wheel --no-index --no-deps --no-build-isolation` from
  a temporary project copy. The YAML is present and isolated config/controller
  import succeeds from the extracted wheel outside the checkout.
- Baseline source comparison passed: complete helpers are byte-identical; grasp
  controller differs only in imports; the copied policy and adapter classes have
  identical ASTs. Original tracked MPC files have no changes.

### Limits and unresolved items

The historical preview at
`output/regression/crx-sharpa-right-preview-x080-y070-config-v1` fails its existing
`load_preview` dependency check because
`/home/hao-fang/ws_fanuc/src/dual_crx_control/urdf/dual_crx.urdf.xacro` changed.
No dependency hashes or checks were bypassed. Reading its report to resolve control
configuration does not certify the preview for execution. Five native integration
and eight right-full integration tests remain skipped without a verified preview;
one selected-packet test and five ROS-only receiver tests are also skipped in the
focused legacy run. Full 28-axis frozen-preview trajectory parity is therefore
**unverified**; genuine optimization parity is demonstrated on synthetic offline
inputs. No new hardware, contact calibration, timing, placement or success-rate
validation is claimed.

The two full-suite failures also reproduce in a fresh process loading only those
original tests; assertions before and after the run confirm that no
`ada_grasp_ctrl.dual_mpc` module was imported (2 failed, 0 skipped):

- `test_hardware_placement_integration.HardwarePlacementIntegrationTests.test_one_viewer_target_planning_packet_preview_and_readonly_execution_gate`:
  expected `PREVIEW_READY`, received `NO_FEASIBLE_GRASP`.
- `test_nominal_hardware_placement.CompiledNominalTests.test_real_calibrated_model_selection_and_complete_plan_without_physics`:
  `selected["selected"]` is `None`.

These unchanged placement tests were left out of scope. The reproduction used
`PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl .conda/bin/python` with
`unittest.defaultTestLoader.loadTestsFromNames` for the two fully qualified names
above and `unittest.TextTestRunner(verbosity=2)`; the loaded-module assertions bracketed
that runner. Logs for this session are `/tmp/dual_mpc_full_unit.log`,
`/tmp/dual_mpc_unrelated_recheck.log`, `/tmp/dual_mpc_legacy_mpc.log` and
`/tmp/dual_mpc_control_tests.log`.

The eight existing formatting issues are in `script/run_crx_sharpa_phase1.py`,
`script/run_crx_sharpa_phase2.py`, `src/ada_grasp_ctrl/crx_sharpa_adaptive.py`,
`src/ada_grasp_ctrl/crx_sharpa_demo.py`, `src/ada_grasp_ctrl/crx_sharpa_preview.py`,
`tests/test_crx_sharpa_demo.py`, `tests/test_crx_sharpa_preview.py`, and
`tests/test_dummy_arm_ik.py`.

Stopped at Phase 1: no left-hand adaptation, coupled bimanual MPC, Shared Executor
integration, MPC-to-Carry handoff or online replanning.
