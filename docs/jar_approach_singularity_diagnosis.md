# Jar approach: singularity and IK branch diagnosis

The frozen Cartesian approach does **not** show a singularity-induced IK jump. Sequential IK stays smooth
and well conditioned, but finishes on a different joint branch from the retained grasp endpoint. The retained
RRT route, in contrast, crosses singular configurations. These are separate observations.

This is a diagnostic-only follow-up to [Task 9](task9_approach_validation.md), on the uncommitted working tree
at `374529620aee2e8ae77c72715286d1fd9f3f3112`. No application code, controller, thresholds, collision policy,
selected endpoint or hardware behavior was changed. No physics or hardware execution was launched.

## Frozen case and method

- Candidate `left:right_full:c0233`, seed 1; saved target
  `output/simulation/squeeze_cases_20261201_171750/attempt_0011/placement/target_0002`.
- Replayed the existing planning-only validator with instrumentation around `approach_path` and arm IK.
  IK seeds, results, targets and acceptance diagnostics were recorded without adding Jacobian work inside
  the timed planner. The resulting schedule exactly matches the previously saved Task 9 Jar schedule.
- Computed the 6-by-6 active-arm geometric Jacobian at `left_hand_flange`, using Pinocchio
  `LOCAL_WORLD_ALIGNED`, canonical joint ordering, translation in metres and rotation in radians.
  Also evaluated `diag(10,10,10,1,1,1) @ J`, matching the local scaling of the existing IK residual at a pose
  solution. Condition numbers depend on this scaling; neither set is a new acceptance threshold.
- Verified the geometric Jacobian against central finite differences at the start and both endpoint branches:
  maximum absolute errors were `4.99e-11`, `1.13e-10`, and `2.38e-10` (step `1e-6` rad).
- The actual warm-start lane has 67 waypoints including the start. Sampled each of its 66 joint edges at
  11 points (726 evaluations including duplicate edge boundaries). RRT edges were sampled at at least
  11 points each and at most 0.01 rad per joint between samples (497 evaluations). These samples diagnose
  conditioning; they do not prove absence of every possible between-sample minimum.

## Cartesian continuation

Every previous-solution-seeded IK solve succeeds, including the final pose. No such solve needs replacement
by an alternative seed. The final endpoint pose residuals are `6.94e-17` m and `2.75e-16` rad.
The final sample is rejected only by `wrong_endpoint_branch`.

| Measurement | Cartesian approach |
| --- | ---: |
| Smallest sampled singular value, geometric Jacobian | 0.203732 |
| Largest sampled condition number, geometric Jacobian | 9.05231 |
| Smallest sampled singular value, IK-scaled Jacobian | 0.441596 |
| Largest sampled condition number, IK-scaled Jacobian | 16.6106 |
| Largest adjacent waypoint joint change | 0.00891850 rad / 0.510992 degrees |
| Minimum joint-limit margin at captured forward waypoints | 0.537901 rad / 30.82 degrees |
| Recorded edge-collision rejections | 0 |

The final wrong-branch edge is rejected before collision checking. Therefore these diagnostics do not certify
that replacing the selected endpoint with the forward solution would produce a fully collision-checked plan.
The initial alternative-seed attempts and terminal alternative-seed attempts do not indicate the warm-start
lane jumping: the eight `ik_rejected_or_discontinuous` entries belong to those alternative attempts.

The endpoint difference is substantial, not numerical endpoint tolerance:

| Joint | Forward Cartesian endpoint, degrees | Retained approach endpoint, degrees |
| --- | ---: | ---: |
| J1 | -28.7674 | 116.8981 |
| J2 | 37.1362 | -36.1682 |
| J3 | -35.7305 | 205.2355 |
| J4 | -5.3662 | 41.3261 |
| J5 | 50.7119 | -44.2500 |
| J6 | 9.2988 | 167.6306 |

Neither endpoint is itself singular: the forward endpoint has geometric condition number 8.99619, and the
retained endpoint has 10.7686. With IK scaling these are 16.6106 and 19.9171.

## Singularity on the retained RRT connection

The geometric Jacobian determinant is `+0.0555270` at the actual approach start, `+0.0399744` at the forward
Cartesian endpoint, and `-0.0409962` at the retained endpoint. These values use one fixed frame convention and
joint ordering. Continuity and the sign change imply that any continuous joint-space path from this start to
this retained endpoint must pass through a singular configuration. This is a branch-connectivity issue, not
evidence that the forward Cartesian IK became unstable.

The saved 34-waypoint RRT route has a smallest sampled singular value of `8.80e-6` and a largest sampled
condition number of approximately `2.28e5` (`2.52e5` with IK scaling). Root-finding on determinant sign changes
locates three singular configurations along its linear joint edges:

| Zero-based edge | Edge fraction | Smallest singular value at numerical root |
| --- | ---: | ---: |
| 14 | 0.000200546 | 1.61e-16 |
| 14 | 0.447360861 | 8.74e-17 |
| 19 | 0.332831625 | 6.18e-17 |

These are detected crossings, not a proof that no additional tangential zeros exist. No singularity type is
assigned merely from a joint angle: the exported model's axes and offsets matter. Joint-space RRT can cross
such configurations without solving differential IK. Their presence does not by itself prove the cause of
the previously recorded physical `live_collision`, or prove that a 3.50 m detour is necessary.

The evidence supports revisiting the retained grasp/approach IK branch and checking its consistency with
subsequent grasp, carry and placement. It does not justify silently substituting the forward endpoint or
relaxing collision checks. This follow-up only diagnoses the case; the long route remains unchanged.

## Evidence and reproduction

Fresh evidence root: `output/simulation/jar_singularity_20261201_agent/`.
`singularity_diagnostics.json` contains all captured IK calls and results; its convenience `forward_path`
includes a duplicate accepted first-step solution from an alternative seed. `singularity_summary.json`
correctly reconstructs the 67-waypoint seed-0 lane and is the source for the numbers above.
`verification_manifest.json` records source/input/artifact hashes and the reproduced schedule comparison.

From the repository root, using a new output directory:

```bash
PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .conda/bin/python output/simulation/jar_singularity_20261201_agent/diagnose.py FRESH_OUTPUT
PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .conda/bin/python output/simulation/jar_singularity_20261201_agent/analyze.py FRESH_OUTPUT
```

Checks performed: planning-only frozen-input replay; exact saved-schedule equality; three finite-difference
Jacobian checks; dense singular-value analysis and determinant root finding. No application source changed,
so the full application test suite and physics benchmark were not repeated for this diagnostic-only work.
