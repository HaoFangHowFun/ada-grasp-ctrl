# Native MPC delivery and Extended Stage 2 validation

Implemented on the dirty working tree based on `374529620aee2e8ae77c72715286d1fd9f3f3112`.
No commit, push, hardware motion, dependency, asset or third-party change. The two pre-existing untracked task
notes remain untouched. Task 9 is a subsequent planning change, not part of the controller implementation.

## Implementation and boundaries

- `dual_mpc/{grasp_controller,policy,controller}.py`: one internal per-call `extended_stage2` flag reuses native
  coordinated Stage 2. It zeros the **entire** finger-position weight matrix, including noncontacting joints,
  in the existing objective and gradient. All other native terms, contact multipliers, hand-only stiffness,
  constraints, joint/velocity bounds and rejection policy are unchanged. Desired force is the configured run
  target (15 N default; 10 N override retained). Arm increments obey the existing zero-arm equality.
- `pipeline/mpc_episode.py`: after native completion, simulation Lift/Reorient/Transport/Preplace dispatch
  Stage 2 with that flag, without native ramp, switching, timeout or completion tests. Diagnostics identify
  `extended_stage2`. Hardware retains Stage 3. `scheduled_stage()` itself and Stage 3 remain available.
  Place/Settle retain Stage 4, its weights, objective, constraints, cold/warm-start logic and scheduled exit.
- `pipeline/simulation_executor.py`: each 100 ms solve interval delivers 20/40/60/80/100% at 0/20/40/60/80 ms,
  holding each target for five 4 ms physics steps. The exact bounded endpoint is written, not recomputed with
  floating subtraction. The 25 Hz nominal reference runs independently; during carry it owns active arm joints,
  while MPC owns fingers. Stage 4 owns both. Passive targets are unchanged. No extra steps, sleeps or solves.
  Anchors and simulation delta history use actual applied commands. An interrupted carry interval at Place
  discards its unapplied remainder and retains the applied command until the next existing solve tick; there
  is no boundary wait or clock restart. Grasp completion retains applied finger commands.
- `pipeline/{mpc_handoff,simulation_executor}.py`: the native handoff uses measured arm start and measured held
  geometry with the existing planning-copy roundoff policy. It preserves the applied finger target, including
  motor deflection, and original arm waypoints. Existing commanded/reference checks remain; the same static
  reference checker also checks the measured held-hand snapshot. This snapshot does not certify future adaptive
  fingers. Existing live hand/object, hand/table and other physical checks remain active.
- `simulation_plan.py`, `placement_preview.py`, simulation UI/target UI and the dual pipeline YAML: the existing
  ratio field now defaults to `null` (automatic). A numeric override always wins. Otherwise each single-arm
  dispatched MPC candidate uses 1.0 and nominal/bimanual candidates use 2.0 **before** IK/selection. Candidate
  provenance supplies preview/export/execution metadata. Simulation locks the existing activation checkbox at
  Confirm Scene, unlocking on Reset, because it now changes planning geometry. Force remains editable until
  Execute. Hardware controls/defaults are unchanged. Previously saved plans retain their recorded references.
- `multi_arm.py` and the existing static/placement planning callers: an explicit simulation-planning policy
  ignores only `within_robot` contacts with one canonical side and **both bodies** in the authoritative hand
  subtree membership. Static selection, placement endpoint/reference checks, Cartesian carry, RRT/shortcut,
  MPC handoff and legacy/current release/retreat planners use it. `PlanningScene.observe(live_data)` retains
  the original policy; only its isolated planning data receives the relaxation. Scene initialization checks,
  runtime physical rejection, raw contact/force logs, geometry, contact masks and hardware planners are unchanged.

No contact means native Stage 2 omits its force equality. Carry explicitly reports
`force_equality_available=false`; an accepted empty-contact solve does **not** satisfy positive force regulation.
Infeasible contact cases retain the configured apply/hold/abort policy, including degraded diagnostics. There
is no soft fallback, invented contact, extra force margin, regrasp or retuning.

## Deterministic checks

Before changes: 50 focused tests passed (`/tmp/ada_stability_baseline.log`). After changes: the 113-test focused
MPC/planning run passed (`/tmp/ada_stability_focused_final.log`). Nine new tests cover mathematical subtraction,
finite differences, reference independence, feasible/infeasible/empty contacts, hardware dispatch, five writes
and applied-command anchoring, ratio precedence, real MuJoCo contact-force invariance and measured/commanded
handoff separation. Existing native isolation tests compare original/current controller outputs and policies;
existing Stage 4 numerical/warm-start tests pass at identical inputs.

Commands use `.conda/bin/python` (Python 3.10), `PYTHONPATH=src:tests`,
`MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`:

```bash
.conda/bin/python -m unittest test_simulation_mpc_stability test_dual_mpc_core_isolation \
  test_dual_mpc_scheduled test_dual_mpc_warm_start test_dual_mpc_soft_deadline \
  test_dual_mpc_integration test_simulation_mpc_bounds test_simulation_tail_collision \
  test_simulation_planning_state test_simulation_object_approach test_simulation_placement_retry \
  test_cartesian_carry test_rrt_placement test_release_aware -v
PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl .conda/bin/python -m unittest discover -s tests -v
PYTHONPATH=src PYTHON_BIN="$PWD/.conda/bin/python" \
  ADA_GRASP_CTRL_RELEASE_GATE_ROOT=/tmp/ada-mpc-stability-quick-20261201 \
  bash script/run_release_gate.sh quick
```

The first full run executed 944 tests, with 90 skips, three failures and one new fixture-compatibility error.
The error was a `PlanningScene.__new__` fixture missing the new policy attribute; a default-false class value
fixes it without changing hardware behavior. The three failures concern old fingertip HUD wording and two
hardware nominal-selection fixtures; baseline verification and final checks are recorded below.
The quick gate ran Shadow: 68 success, 4 failure, 21 invalid initialization, 7 degraded, zero execution errors.
It failed the retained expected classification inventory, matching the previously documented counts at this
baseline. It stopped before Allegro/LEAP. No baseline or tolerance was changed.

## Controlled physical evidence

Evidence root: `output/simulation/mpc_stability_20261201_agent/`. `case_summary.json` and per-case
`*_force_series.json` retain measured/predicted/desired normal force, contact count, solver outcomes and world
wrench where available. Original `physics.jsonl`, `truth.jsonl`, `force_evidence.jsonl`, boundary states,
`mpc_episode.json`, plan and execution reports are retained. Summary also reports arm and hand tracking errors,
physical self-contact and external penetration. The initial two isolated-source attempts failed preflight
because external data roots were missing; `_v2` baselines explicitly set the existing root environment variables.

Baseline uses a source copy at `/tmp/ada-stability-baseline-3745296/src`. Each pair executes the **same saved
plan**, candidate, branch, settled snapshot, force and assets. These plans explicitly contain the historical
ratio-2 references: these pairs isolate delivery/carry changes, not the new automatic ratio-1 plan default.
The baseline replay's Jar peak differs from the earlier interactive 91.2 N observation; do not conflate them.

| Frozen case | Baseline replay | Changed delivery/carry replay |
| --- | --- | --- |
| Left Mug `left:right_full:c0235`, 10 N | Native timeout, 88 actions; last 20 force 9.475899 ± 0.053964 N | Native timeout, 88 actions; last 20 force 9.290942 N; no rejected control solves |
| Right Mug `right:right_full:c0275`, 15 N | Native completes at 52 actions, 15.060505 N; later planning bound failure after Settle | Native completes at 47 actions, 15.115453 N; Lift stops at actual joint overshoot 0.0104718 rad; no rejected control solves |
| Left Jar `left:right_full:c0235`, 15 N | Completes at 68 actions, 15.208889 N; Lift handoff rejected by commanded same-hand overlap 11.4499 mm | Completes at 67 actions, 15.030188 N; passes handoff and enters Lift; force peaks at 197.722923 N, two rejected carry solves; actual joint overshoot 0.0416673 rad stops physics |
| Saved Bottle placement case, 15 N | Native completes at 79 actions; Place stops at retained `live_collision` | Stops during native grasp at actual joint overshoot 0.0130925 rad; never reaches Place |
| Historical right Bottle `g0000`, 15 N | Archived native reference: 40 actions, 15.235372 N | Frozen historical replay succeeds; it is the historical generated model, not the current dual CRX scene |

Replay uses existing `script/validate_release_aware_simulation.py TARGET FRESH_OUTPUT --mpc --target-force N
--use-plan PLAN`. Exact absolute source/plan paths and candidate identities are in each `case.json`:

- Left Mug: `approach_release_rrt_20261201_001728/attempt_0009/placement/target_0002`.
- Right Mug: `transition_placement_20261130_right_on_v1/session/attempt_0001/placement/target_0002`;
  plan `approach_release_validation_20261130/right_on/simulation_plan.json`.
- Jar: `squeeze_cases_20261201_171750/attempt_0016/placement/target_0029`.
- Bottle: `squeeze_cases_20261201_144151/attempt_0001/placement/target_0011` (the documented **left** J6/object
  case, despite the task's navigation label saying right Bottle).
- Historical replay: `output/simulation/squeeze_comparison_20261201/scripts/ada_squeeze_frozen_right.py current FRESH_OUTPUT`.

All modern cases remain unsuccessful. Planner acceptance removed the Jar's specified same-hand rejection but
**did not establish physical stability**. Hard predicted force equality does not guarantee measured force;
infeasible carry solves and the existing apply-candidate policy remain visible. No threshold or alternative
controller was introduced to hide these outcomes.

## Final verification and retained artifacts

Final source remains an uncommitted working tree at the HEAD stated above, including the subsequent Task 9.
The final full suite ran **952 tests: 859 passed, 90 skipped, 3 failed, zero errors**. All three failures were
independently reproduced using the untouched baseline source:

- `test_dual_mujoco_web.SimulationWebTests.test_preview_execute_hold_reset_same_server_and_passive_editor`:
  expects obsolete `Total fingertip ΣFn` text while the baseline displays whole-hand forces.
- `test_hardware_placement_integration.HardwarePlacementIntegrationTests.test_one_viewer_target_planning_packet_preview_and_readonly_execution_gate`:
  the baseline fixture finds no feasible candidate.
- `test_nominal_hardware_placement.CompiledNominalTests.test_real_calibrated_model_selection_and_complete_plan_without_physics`:
  the baseline fixture finds no selection.

Baseline logs are `verification/ada_existing_failure_baseline.log` and `verification/ada_baseline_hud.log`
under this task's evidence root. The first baseline HUD invocation had a source-root setup error; the second
log records its corrected invocation and reproduced assertion failure. The final full-suite log is
`verification/ada_final_full_tests.log`. The fixture fix also passed its 20-test regression run.

Final repository checks:

```bash
.conda/bin/python -m compileall -q src tests
/home/hao-fang/.cache/uv/archive-v0/ybMZaBS9Gm8eIiW3/bin/ruff check src tests script
/home/hao-fang/.cache/uv/archive-v0/ybMZaBS9Gm8eIiW3/bin/ruff format --check src tests script
git diff --check
```

Compile, Ruff lint and whitespace checks pass. Full format checking reports eight pre-existing, unchanged
files; all changed/new Python files pass formatting. The quick gate remains failed as described above;
these results do not constitute a passed release gate. Its current-run root is
`/tmp/ada-mpc-stability-quick-20261201`; the log is retained in `verification/ada_stability_quick_gate.log`.

The historical `g0000` replay and archived legacy record both classify as success with 40 native actions.
Recursive comparison of all record fields, including solver diagnostics, stages, contact order and episode
status, passes at unchanged `rtol=1e-5`, `atol=1e-6`; only the three `t_*` timing fields are excluded.
`historical_parity.json` records file hashes and the empty mismatch list; `historical_parity.py` reproduces it.
This result applies to the historical generated model, not to the modern dual-scene failures above.

For MPC OFF, `baseline_nominal_parity/physics.jsonl` from the original source is byte-identical to
`../task9_20261201_agent/baseline_mug_off/physics.jsonl` from completed Task 1, using the same saved Mug plan.
Both SHA-256 values are `5f0e2f6e8686fc25350a1e314065852bddc2f5bb988bbe8eec4b40edafd2d2bd`.
Task 9 deliberately changes approach references afterward.

The final controller replay directories are `final_left_mug`, `final_right_mug`, `final_jar` and `final_bottle`;
they include final diagnostics and exact-endpoint delivery. Earlier `candidate_*` runs have the same physical
outcomes. `final_worktree.patch`, `source_snapshot/`, and `verification_manifest.json` retain the final source
changes and hashes, test logs and reproduction harnesses. They do not replace any golden baseline.
