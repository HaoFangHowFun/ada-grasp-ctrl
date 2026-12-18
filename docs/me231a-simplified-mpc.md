# ME231A single-hand placement in MuJoCo

See the [load-adaptive MPC guide](load-adaptive-mpc.md) for the control flow,
V4 and V6 experiments, and tests that run without a saved scene.

The experiment uses the existing placement preview, simulation worker and
`SimulationExecutor`. The interactive entry point and the headless validator use
the same controller settings. Only simulated single-arm simplified placement
with the default planner supports this MPC path. Paired nominal placement and
ordinary simplified geometry remain available. Simplified hardware and
RRT-Connect cannot run this experiment.

## Local reproduction

Run from the local checkout with the saved fixture in place. The reviewed plan
binds absolute source paths and hashes. The working tree includes changes on
top of `443e9ec453ea08e8aed1c742110697a6f6a80da7`. The run used Python 3.10
and MuJoCo 3.6.0. Each output directory must be fresh.

```bash
cd /home/hao-fang/hugs-workspace/ada-grasp-ctrl
export PATH="$PWD/.conda/bin:$PATH" PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl
m=output/me231a_1213
target="$m/u1/source/placement/target_0001"
plan="$m/frozen/simulation_plan.json"
v=script/validate_release_aware_simulation.py
out=$(mktemp -d "$m/replay.XXXXXX")

# Replay the 400 g adaptive smoke test. A release timeout returns 1.
python "$v" "$target" "$out/smoke" --simplified --mpc --me231a --mass-kg 0.4 --use-plan "$plan"

# Run the three policies at each mass, then prepare one shared tilt plan and run both variants.
bash script/run_me231a.sh "$target" "$plan" "$out/comparison"
# Run this separately even when failed conditions give the batch a nonzero exit.
python script/plot_me231a.py "$out/comparison" "$out/report"

# Alternatively regenerate only the report from the recorded batch.
python script/plot_me231a.py "$m/comparison" "$out/recorded"
```

For position control omit `--mpc` on this fixture. For the grasp-only baseline
add `--mpc --mpc-mode coorgrasp`. The default for `--simplified --mpc` is
`load_adaptive`. The UI snapshots the force setting on execution. Replay accepts
`--target-force`. The comparison used defaults throughout. The following commands
prepare a new vertical plan from the fixed selection or start an interactive
simulation with a new selection. Only the saved branch reproduces the comparison.

```bash
python "$v" "$target" "$out/planning" --simplified --me231a --planning-only
python script/run_dual_grasp_pipeline.py --environment simulation --selector hierarchical \
  --grasp-model native_multimode --arms right --placement-aware --placement-execute \
  --simplified --mpc --me231a --mass-kg 0.4 --output-root "$out/interactive"
```

### Frozen inputs and outputs

- The cached placement examples had side-lying mugs. The one-time local helper
  `python "$m/fixture.py" "$out/fixture" .105 0` builds an upright scene, invokes
  local HUGS-DexLearn, keeps right full-hand candidates and uses the existing
  placement selector. It requires the local checkpoint and
  `output/simulation/transition_placement_20261130_right_on_v1/session/effective_config.yaml`.
  Replays skip inference and selection.
- The asset is `examples/assets/object/DGN_2k/processed_data/core_mug_a3cd44bbd3ba5b019a4cbf5d3b79df06/mesh/simplified.obj`.
  Scale was 0.105, XY was (0.49, −0.53) m, seed was 4, right-hand candidate
  was `right:right_full:c0263` and IK seed index was 2. See `$m/u1/effective_config.yaml`
  and `$m/u1/source/{requested_scene.json,scene_config.yaml,settled_state.npz,settling_report.json}`.
  The 12 main cases used plan SHA-256
  `0793be566849f5bc2c3e5fe5d48fa3306e96cd0fcb049caad0e747f0c5090837`.
- Under `$m/comparison/<case>/`, `case.json` captures inputs, original model,
  exact argv and dispatch. Actual scaled mass, inertia, COM, friction and support
  settings are in `execution_report.json`. Use `measurements.jsonl` for per-contact
  and per-digit forces, wrist poses, tracking, object pose relative to the hand
  and commands. `physics.jsonl` contains joint and scene state. `events.json`
  records contact churn, slip and feedback times. MPC runs also include
  `mpc_episode.json` with measured, predicted and applied values, solver residuals
  and timings. Times use the simulation clock, including scene settling.
- `$m/report/` contains `ME231A.pdf`, six PNGs, `summary.csv`, `run_report.json`,
  `run_manifest.yaml` and `failures.jsonl`. Blank fields denote unavailable
  quantities. The executor reports motion completion. The analysis also checks
  physical retention, including a completed empty-hand motion.

## Implementation and engineering choices

The shared options live in `pipeline/simplified_options.py`. The runner,
preview, UI, plan and schedule pass them through to `mpc_episode.py`,
`simulation_executor.py` and `release_aware.py`. The adaptive math is in
`dual_mpc/load_adaptive.py`, with a contact-establishment switch in the original
policy/controller. `pipeline/load_feedback.py` owns per-trial sensing and memory.

- `--me231a` scales mass and inertia together about the original COM, refreshes
  MuJoCo constants and retains the scene's object-only gravity of 10 m/s².
  All trials measured 0.5 sliding friction on active hand–mug contacts. These
  pairs alone are updated before constraint solution. Controller μ is 0.5.
  The solver receives COM geometry and contact measurements. Mass and weight
  are used only by the simulator and analysis.
- Pregrasp initializes the robot directly, then settles for 0.4 s. Grasp and
  Squeeze run physically. The preset uses continuous IK seeded by the previous
  point, 2 mm steps, 100 mm vertical travel over 5 s, 2 s Hold, then 20 mm/s
  descent with up to 10 mm additional travel to find support. There is no
  lateral transfer or Retreat. Opening is followed by 2 s of observation.
  Physics runs at 4 ms, measurements at 20 ms and MPC at 100 ms. Commands are
  interpolated at every physics step.
- Position follows the nominal trajectory. CoorGrasp uses its original 15 N
  target during grasp establishment, then holds the final finger commands and
  follows the moving arm reference. Both use position release.
- Adaptive uses the original first-stage approach without a force cap. During
  Squeeze, free digits follow the path. Loaded digits track their first-contact
  fraction plus 10% of current progress. The 5 N floor starts when contacts
  exist. Full-hand completion requires the reference to finish, thumb and two
  other digits, and at least 4.75 N. Force above 5 N is allowed. Losing all
  loaded contacts in adaptive carry is a failure.

### One-step adaptive solve

SLSQP uses analytic derivatives and the existing full stacked stiffness model
with measured configuration, last applied command and normal-first measured
forces. The decision is the command increment `u`. All three contact components
are eliminated with `f_next = f + B (u - b)`, where `B = Ks J(qd)` and
`Ks = solve(I + Ko J(qd) inv(Kp) J(q)^T, Ko)`. Only the nominal arm increment
is subtracted during lift, hold and descent, even while supported. During
squeeze and unloading `b = 0`. The grasp map uses world N and N m about the
mug COM. It rotates contact frames and lever arms by the nominal wrist rotation
over one step, assuming rigid carry. Common translation cancels. The supported
mug is approximated as stationary during unloading.

- The quadratic penalizes next reference error, predicted wrench, increment and
  change from the last applied increment. Wrist tracking uses the world
  Jacobian with Cartesian weights (500, 500, 500, 10, 10, 10). Finger tracking
  is 0.01 in carry and 1 otherwise. R is identity with an additional
  `0.01 B_tan_hand^T B_tan_hand` on finger increments in carry to penalize
  induced shear. S is 0.1 times identity.
- W starts from (1, 1, 1, 400, 400, 400) scaled by 0.0005 in squeeze, 0.00002
  in carry and 0.002 in unloading. Carry has zero vertical force weight.
  Unloading multiplies roll/pitch moment weights by 10 and their tracking
  weights by 0.05. Stiffness `Ke_scalar` remains 100000.
- Existing actuator increments and joint limits bound the solve. Active
  contacts require nonnegative predicted normals, a predicted Coulomb cone
  and the total floor. During carry each also requires
  `fn_next >= gamma * Tref / 0.5`. There is no fixed carry force target.
  Z correction is bounded at 3 mm in lift and unloading. Roll and pitch
  corrections up to 0.06 rad are available only in unloading unless
  `--lock-rp` is set. Other world directions have zero linearized error.
  Hold and descent track the moving arm reference exactly in command space.
  Rejected solves invoke `hold_current` and remain degraded in the report.

### Sensing and release

These signals use MuJoCo ground truth. Each 4 ms carry step compares both
material velocities at the same world point using body COM velocities plus
angular velocity crossed with the COM-to-point offset. Tangential speed above
5 mm/s for 30 ms fires once until it falls back below threshold. Loaded points
above 1 µN match greedily one-to-one by geom pair and nearest hand-local point
within 3 mm. Contact loss discards that track. New tracks start at γ = 1.2.
Events persist until the next solve on that track, adding 0.2 each up to 2.
For 0.5 s from application, Tref is the larger of current and pre-onset shear.
Baseline event counts are observational. Palm-relative drift never drives MPC.

During descent, upward table-on-object force above 0.2 N for 30 ms freezes the
nominal reference. Adaptive Release 1 keeps MPC active with slip feedback and
the measured-load constraints disabled. It holds the squeeze reference and
floor for 0.5 s, then ramps to Grasp and zero floor over 1 s while retaining
the cones. Persistent support and measured grip at most 1 N after the ramp
allow checked position opening from the actual command. Otherwise 2 s more
are allowed before timeout. These provisional values and wrist bounds are
configurable in `load_feedback`. The opening handoff has a synthetic test.
None of the adaptive physical runs reached it.

## Evidence and limitations

The scene settled in 0.52 s with continuous support over the final 0.5 s.
Across the four masses the measured Pregrasp height span stayed below
0.009 mm. At 400 g the thumb had 0.336 N of contact at Pregrasp. Adaptive
end-of-squeeze forces from thumb through pinky were 3.30, 1.05, 1.00, 1.50,
1.79 N, with zero palm force. The middle finger later lost contact.

A retained lift requires at least 30 mm measured object rise from pre-lift,
positive grip and no debounced support at lift end. A retained hold requires
that condition at every sample for all 2 s. The report tracks loss after
raising separately from grip lost before clearing 30 mm. Peak relative drift
uses the first lift sample as the reference through the last available descent
sample. Each cell below is one run. Entries are mean normal grip in N during
retained holds, followed by the observed outcome.

| Mass | Position | CoorGrasp | Adaptive |
| --- | --- | --- | --- |
| 200 g | 42.63, opened | 13.32, opened | 16.25, timeout at 7.67 N |
| 400 g | 41.69, opened | 10.36, opened | 27.39, timeout at 8.60 N |
| 600 g | 41.78, opened | grip lost | joint limit overshoot |
| 800 g | 43.16, opened | grip lost | joint limit overshoot |

The 600 and 800 g baseline CoorGrasp lifts peaked at 8.24 and 1.82 mm before
empty-hand opening. Adaptive measured joint overshoots of 0.10470 and 0.08882
rad exceeded the existing 5° check. These cases had 35 and 40 slip events,
32 and 28 reaching a solve, and 1 of 31 and 18 of 48 rejected adaptive solves.
The two lighter adaptive trials had zero slip events and zero rejected solves.
Their minimum hold heights were 90.45 and 75.88 mm. Neither completed release.
The methods differ in initial grip settings, so this comparison cannot isolate
the effect of the measured-load inequality.

The 400 g smoke and batch measurement files matched byte for byte. Among 169
adaptive solves, minimum inequality slack was −1.75e−6 and maximum absolute
equality residual was 2.61e−18 or less. Peak commanded lift Z correction was
0.172 mm. Of 190 recorded endpoint comparisons, 189 were exact. Support
interrupted the final descent command with 0.00754 rad remaining. Table force
first exceeded 0.2 N at 16.396 s and the controller switched at 16.424 s.
An offline sensitivity check at 50 Hz found the same first sustained crossing
at 16.400 s for 0.1, 0.2 and 0.3 N using three consecutive records. This check
has coarser timing than the physics loop. At timeout the hand still supplied
1.99 N upward and the table 2.01 N. Across retained holds the absolute mean
balance error over the last second was below 0.003 N.

The separate 400 g tilt plan turns the wrist 5° about world X over the first
2 s of descent. Both modes allowed Z during unloading. The actual mug base
angle (local +Y against the table normal) at first support was 3.758° in both.
Free and locked roll/pitch ended at 4.459° and 4.178° with residual grip
6.27 and 8.04 N respectively. Both timed out. Pre-opening angles are missing,
so the trials provide no evidence of successful controlled alignment.

### Checks

```bash
PYTHONPATH=src:tests python -m unittest test_manual_hardware_placement test_simplified_pipeline test_load_adaptive test_simulation_mpc_stability test_dual_mpc_scheduled
PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl python -m unittest discover -s tests -v
python -m compileall -q src tests
ruff check src tests script
ruff format --check src tests script
git diff --check
bash -n script/run_me231a.sh
ADA_GRASP_CTRL_RELEASE_GATE_ROOT="$out/gate" bash script/run_release_gate.sh quick
```

Full discovery ran 1020 tests with 90 skipped and no failures. The final
focused run passed 35 tests including the added opening handoff test. Compile,
lint, shell syntax, diff and formatting of the 20 touched Python files passed.
Repository-wide formatting lists eight unrelated files in `$m/format.log`.
Before and after this work the quick gate stopped at the same three Shadow
classification differences, yielding 68 successes, 4 failures, 21 invalid
and 7 degraded cases. The expected inventory has 66 successes and 9 degraded.
See `$m/gate.log` and `$m/gate_after.log`. Golden data was left unchanged.
