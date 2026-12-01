# Squeeze force and bottle placement diagnosis

Evaluated on 2026-12-01 at `a5496b8`. These are simulation findings, not hardware
validation. No controller parameters, completion criteria, physical settings,
collision tolerances, or production implementation were changed during diagnosis.

## Squeeze plateau: core comparison

The failing interactive fixture is
`output/simulation/approach_release_rrt_20261201_001728/attempt_0009/placement/target_0002`:
left candidate `left:right_full:c0235`, mug, 10 N target.

The historical right-only fixture is the selected `g0000` bottle from
`output/right_full_integration/ours`, using the frozen model under
`output/regression/crx-sharpa-right-preview-x080-y070-config-v1`.

| Scene | Controller core | Squeeze result |
|---|---|---|
| Historical right bottle, 15 N | Legacy | 15.235372 N at completion after 40 actions |
| Same historical scene and inputs | Current | Identical trajectories and completion force |
| Current left mug, 10 N | Current | Timeout after 88 actions; final 20 samples 9.475899 ± 0.053964 N |
| Same left scene and inputs | Legacy | Identical commands, predicted forces, measured forces, and timeout |
| Current right mug, 15 N, candidate c0275 | Current | Squeeze completes at 15.060505 N after 52 actions |

The historical scene also reproduces the saved legacy trajectories exactly. Its
full legacy lift evaluation succeeds. The current right mug later fails the
retained joint-limit check; its Squeeze completion is not full placement success.

The historical CLI preflight rejects an externally changed source
`dual_crx.urdf.xacro`. The offline comparison instead consumes the frozen generated
model, scene, and selected grasp. Of 143 preview dependencies, the other 142 still
match their recorded hashes; the changed source xacro is not used by this replay.
Production preflight behavior remains unchanged.

### Isolated execution comparisons

For the same saved left mug and 10 N target:

| Diagnostic condition | Final 20 samples, mean | Result |
|---|---:|---|
| Current execution | 9.4759 N | Timeout |
| Historical five-increment command delivery | 9.3054 N | Timeout |
| Historical object contact stiffness | 9.5504 N | Timeout |
| Historical all-geometry contact stiffness | 9.5299 N | Timeout |
| Historical delivery, measured initialization, and 2 s / 2 s references | 9.3555 N | Timeout at historical 80-action budget |

Contact-stiffness interventions affect only independent replay models at the MPC
start state; object stiffness also affects table contact. These comparisons do not
cover every interaction between differences.

The current executor delivers only 60% / 80% of successive command increments in
this fixture before the next MPC update. Restoring historical complete delivery
does not remove the plateau. Both loaded physics models use a 0.004 s timestep and
matching actuator gains and torque limits. The maximum estimated hand actuator
torque in the final 21 left samples is 55.9% of its limit, providing no evidence of
hand torque saturation there.

### Interpretation and remaining uncertainty

Stage 2 caps the predicted total normal-force target at the configured target plus
0.2 N. This cap and the Stage-1/2 policy already exist in the successful legacy
controller. The native terminal condition requires the path to finish and measured
total normal force to exceed the target; it does not require a sustained dwell.

The left mug's measured tangential loads differ substantially from the optimized
loads. At its final recorded solve, the thumb has 2.445 N tangential load, whereas
the optimizer predicts 1.356 N with 4.520 N normal force. All four predicted contacts
are on the controller's `Ft <= 0.3 * Fn` boundary. The legacy bottle's final measured
`Ft/Fn` ratios are approximately 0.048, 0.069, 0.228, and 0.170.

**A friction cone does not impose an upper bound on normal force.** With fixed
tangential force it requires more normal force. Here the optimizer can instead
predict reduced tangential loads while keeping its total normal-force target.
The mismatch between predicted and realized contact response remains the main
diagnostic lead, not a demonstrated unique root cause. Some contacts in the
successful current right case also reach the friction-cone boundary. No closed-loop
test changing the controller friction coefficient was performed.

Local evidence, scripts, plots, and detailed limitations are retained under
`output/simulation/squeeze_comparison_20261201/`, including `REPORT.md`,
`summary.json`, `model_audit.json`, and `scripts/`. These generated artifacts are
not versioned.

## Bottle: force display and placement path

The later fixture is
`output/simulation/squeeze_cases_20261201_130047/attempt_0003/placement/target_0017`,
candidate `left:right_three:c0127`, MPC enabled at 15 N. The earlier attempt 0001
has MPC disabled and was canceled during Reorient.

### HUD and controller count different contacts

The original run completes Squeeze at simulation time 22.660 s with measured total
normal force **15.014292 N**. Its Transport total averages **14.974447 N**.

`pipeline/fingertip_forces.py::FingertipForceSource` counts only five exact
`*_elastomer_collision_0` sensing geoms. The HUD labels this `Total fingertip ΣFn`.
The MPC adapter created by `SimulationExecutor.begin_mpc` counts all selected-side
hand-object contacts, including finger links outside the sensing surfaces.

An instrumented replay's completion measurement decomposes as follows:

| Contact group | Normal force |
|---|---:|
| Thumb PP and DP links | 3.678805 N |
| Thumb, index, and middle sensing surfaces | 11.323034 N |
| MPC whole-hand total | 15.001838 N |

During replay Transport, the HUD averages **9.669515 N**, while MPC averages
**14.952508 N**. Thus a roughly 10 N fingertip display can coexist with a satisfied
15 N whole-hand criterion. A UI correction should expose both totals, the MPC
target, and its completion measurement explicitly without changing the criterion.

### Long carry segments come from distant IK branches

The approach report is `method=direct`, zero RRT iterations, two waypoints, and
zero selected offset. Transport and Place use nominal joint interpolation between
individually solved endpoints. Release and Retreat RRT are never reached.

| Segment | J3 motion | Wrist endpoint distance | Nominal wrist path | Duration |
|---|---:|---:|---:|---:|
| Transport | +201.552° | 0.246624 m | 0.776384 m | 46.270 s |
| Place | −177.462° | 0.150000 m | 0.627008 m | 40.752 s |

Place starts and ends near world X=0.610 m but swings out to X=0.901 m.
`simulation_placement.prepare_branch` solves Reorient and Preplace separately
using the accepted Place configuration as the held seed/reference.
`placement_execution.solve_endpoint` selects the closest accepted bounded IK
solution to that reference. The schedule does not jointly enforce branch
continuity across the carry/descent sequence, and its static collision check does
not reject an inefficient excursion solely because of path length.

A diagnostic Preplace solve seeded from the preceding Reorient endpoint fails
the retained pose tolerances. Straight Cartesian IK continuation loses acceptance
at 16.7% of the move. These local failures do not prove that no alternative exists,
but a simple seed replacement is not an established fix. Further planning work
needs to evaluate connected branches across the sequence and retry candidates
when necessary, retaining existing collision and IK tolerances.

### Actual stop reason

The original execution stops 5.48 s into Place with
`live_joint_limit_overshoot: 0.010405526064785517`, above the retained 0.01 rad
measured-state allowance. Its last logged state has `left_thumb_IP=-0.0099431965`
rad against a zero lower bound. The exception omits the rejected state and joint
name, so that log alone cannot identify the exact offending joint at the next tick.

The final original MPC sample measures 19.524 N, with no solver degradation.
This failure is separate from Squeeze completion and RRT search exhaustion.

The instrumented replay reproduces the display mismatch, large nominal path, and
type of limit failure, but is **not bitwise identical**: completion is 0.2 s later,
and it stops on `left_index_PIP` at 95.360 s. Its per-contact values are replay
evidence, not exact reconstruction of the original run. This evaluation does not
prove that the long path alone causes the later dynamic limit violation.

Detailed evidence and a reproduction command are in
`output/simulation/bottle_diagnosis_20261201/REPORT.md`; related files include
`summary.json`, `path_audit.json`, `replay/force_audit.json`, and
`force_and_path.png`. No whole-suite or release-gate rerun was needed for this
documentation-only diagnosis.
