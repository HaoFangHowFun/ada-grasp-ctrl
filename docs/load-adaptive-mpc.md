# Load-adaptive MPC in MuJoCo

Single-hand control at `e60f171` covers loading, slip recovery and unloading.
In simplified simulation, enabling MPC selects `load_adaptive` by default.
Hardware and full placement use separate control paths.
The adaptive policy uses simulated contact forces, relative velocities and object
geometry. Object mass affects the simulation. The solver infers load from contacts.

## Follow one control cycle

[SimulationExecutor.mpc_solve](../src/ada_grasp_ctrl/pipeline/simulation_executor.py)
dispatches adaptive commands to [Feedback.control](../src/ada_grasp_ctrl/pipeline/load_feedback.py)
at 10 Hz. [The single-step solver](../src/ada_grasp_ctrl/dual_mpc/load_adaptive.py)
predicts contact forces from joint command increments and calls the shared SLSQP
solver. The executor interpolates commands at each physics step.

| Phase | What changes |
| --- | --- |
| Squeeze | Once contacts exist, the default **5 N** is a lower bound on total predicted normal force. |
| Lift and carry | Each contact also needs `normal ≥ γ × reference shear / 0.5`. Slip above 5 mm/s for 30 ms raises γ from 1.2 by 0.2 per event, up to 2.0. The controller retains the larger of current and pre-slip shear for 0.5 s. |
| Place | Upward table force above 0.2 N for 30 ms confirms support and stops descent. |
| Release 1 | MPC removes the per-contact load minimum, keeps friction cones and ramps the total floor to zero. The default gate requires a completed ramp, support and measured grip ≤ 1 N. |
| Release 2 | [The release planner](../src/ada_grasp_ctrl/pipeline/release_aware.py) ends MPC and checks opening from the corrected hand and wrist state. |

## Compare experiments

[The validator](../script/validate_release_aware_simulation.py) accepts one experiment
row at a time. Use `--simplified --mpc --mpc-mode load_adaptive --me231a --v3 --tilt`
with either `--v4-row B1` or `--v6-row H10` to compare the cases below.
[V3](me231a-v3.md) adds predicted grip tracking during unloading.

- [V4](../src/ada_grasp_ctrl/pipeline/me231a_v4.py) varies finger gains (A), wrist
  moment and tracking weights (B), or release thresholds, dwell and ramp time (C).
- [V6](../src/ada_grasp_ctrl/pipeline/me231a_v6.py) latches the first confirmed
  support state, aligns for 1 s and checks wrist bounds along interpolated commands.
  Compare `N10` and `H10` to isolate active grip tracking during alignment with
  the same 10° roll/pitch limits. Both require measured grip strictly below 1 N.

## Verify from a checkout

Run from the repository root in the [project environment](../environment.yml).
These tests use synthetic inputs and require no saved trial.

```bash
PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl python -m unittest \
  test_load_adaptive test_me231a_v3 test_me231a_v4 test_me231a_v6
```

Two local MuJoCo runs used the same 400 g mug and `--tilt-deg 10` descent.
Measured grip just before opening was 0.57 N for V4 B1 and 0.84 N for V6 H10.
These runs check execution only. Repeating them requires the [saved scene](me231a-simplified-mpc.md),
robot snapshot, target and reviewed plan with its referenced files. Those inputs
live outside Git. For hardware transfer, first identify which sensors could
replace simulated shear, slip velocity and table support measurements.
