# Mode-aware native grasp completion and timeout-to-Lift

Starting HEAD: `7cacd8db17f8d5eb68f9c5d9063bd92a924b20dd` (2026-12-01).
Only simulation validation was performed; no hardware launch, commit or push.
The two pre-existing untracked task notes remain unchanged.

## Change and scope

Changed files:

- `src/ada_grasp_ctrl/pipeline/mpc_episode.py`: simulation placement completion predicate,
  bounded timeout transition and additive native diagnostics.
- `tests/test_mpc_contact_completion.py`: 11 regression tests.
- `tests/test_dual_mpc_scheduled.py`: supply verified Two-mode contact identities in the
  existing synthetic lifecycle fixture; scheduled controller inputs remain unchanged.
- This report.

For supported single-arm simulation full placement, the episode reuses
`Controller.should_stop(state)` and additionally requires simultaneous contact by the
selected mode's digits:

```python
reference_complete = step.index >= len(runner.qpos_path)
force_complete = step.current_sum_force > final_sum_force
fingers_complete = required_fingers.issubset(current_object_contact_fingers)
native_complete = reference_complete and force_complete and fingers_complete
```

Normal completion is checked first. Otherwise, `index >= controller.max_steps()` ends
native grasp with `native_timeout_lift`. `max_steps()` remains exactly
`2 * len(runner.qpos_path)`. The terminal observation consumes no native action or solve;
normal completion wins at the budget boundary. Before exhaustion, the original Stage 1/2
controller keeps running with its existing clamped last squeeze reference.

Both reasons use the same existing `grasp_complete` phase flag, preserve the last applied
command, and return `command=None`, `complete=False` for full placement. The executor's
existing measured geometry / commanded actuator handoff, runtime stage checks and carry
routing are unchanged. `grasp_complete` means the native phase ended; it does not certify
physical grasp success. `native_termination` and `native_completion` survive in the episode
summary even if later scheduling completes or execution fails.

Hardware calls (`hardware=True`) and grasp-only episodes retain their original completion
and timeout behavior. MPC OFF and bimanual nominal dispatch are unchanged. The existing
single-arm MPC + online `rrt_connect` placement limitation remains. Unknown or side-inconsistent
mode mappings raise an explicit unsupported/ambiguous mapping error; they do not become Full
or an empty requirement. Bimanual MPC was not enabled.

No policy/solver/contact-adapter, action budget, frequency, squeeze default, Approach, collision,
force-ramp, Stage 2/4 mathematics, rejection policy or physical success definition changed.
Exceptions are not caught or converted into timeout-to-Lift.

## Verified mapping and physical contacts

| Effective mode | Required digits on that physical hand |
| --- | --- |
| `left_two`, `right_two` | thumb, index |
| `left_three`, `right_three` | thumb, index, middle |
| `left_full`, `right_full` | thumb, index, middle, ring, pinky |

`pinky` is the repository's canonical name for little finger. Requirements and observations
are side-qualified (for example `left_thumb`). Effective `execution_mode` takes precedence
over a source-mode label. The Jar candidate is `left:right_full:c0233`, source `right_full`,
generator `mirrored_right_full`, raw index 233, effective `left_full`.

Mapping evidence inspected locally:

- `pipeline/grasp_models.py`, `pipeline/dual_selection.py` and candidate provenance establish
  source modes, mirroring and effective execution labels.
- HUGS-DexLearn's `pilots/dual_sharpa_phase4_v1/dataset/sharpa_dual/*/metadata.json` identifies
  the Sharpa family, named joints and wrist. All modes have the full joint vector; joint count
  is therefore not a mode-to-digit mapping.
- HUGS-BODex's `src/curobo/content/configs/manip/sim_sharpa_multimode/{1_right_two,2_right_three,3_right_full}.yml`
  explicitly names the selected contact links. `src/task/visualize_prior_path.py::GRASP_TYPE_FINGERS`
  confirms the same digit mapping, including side-qualified Both Three/Full semantics.
- `robot_environment/model.py` and the actual `output/dual_arm/phase1_20261111/commit_snapshot/source.urdf`
  confirm physical link names: `<side>_<digit>_...`, including proximal PP/MC, MP, DP and elastomer links.

The existing `simulation_body_sets()` and `MuJoCoContactAdapter` already supply the whole-hand,
selected-object contacts used by MPC, with canonical hand `body1_name`. The episode classifies
these names using the existing canonical `FINGERS` vocabulary and deduplicates digits. Palm,
arm, table, self and wrong-hand contacts cannot substitute for a required finger. Adapter
validation and existing wrong-side rejection remain in force. No extra observation or physics
step is introduced: reference/force/finger checks use the same validated timestamp.

`simulation_forces.py` has whole-hand membership but no reusable whole-hand digit aggregator;
`fingertip_forces.py` aggregates only elastomer sensing surfaces. The small episode classifier
therefore uses the adapter's existing full-hand membership and verified body naming, without
changing either force source. It deliberately imposes no positive-load/display cutoff: a valid
zero-load adapter contact can count. No geometric distance query, accumulated contact union,
minimum count, per-finger force threshold or dwell is used.

Native-step diagnostics include effective mode, side, required/contacting/missing digits,
reference/force/finger booleans, index/path length/budget, measured total and target force,
contact timestamp and the saved `pose_adjustment`. Explicit/default provenance is not invented
when absent from old plans. The sweep manifests separately record explicit ratio overrides.
Existing `mpc_runtime_stages`, `phase_events`, physics/force logs and execution errors show
whether Lift checks passed and physical motion occurred.

## Fixed-candidate physical comparison

Fresh evidence root: `output/simulation/contact_completion_20261201_agent/`.
All sweep cases reuse raw candidate `left:right_full:c0233`, the original scene/settled state,
left hand, placement target, 15 N target and baseline controller settings. Original source:
`output/simulation/squeeze_cases_20261201_171750/attempt_0011/`; target `placement/target_0002`.

**The saved `continuous_branch_20261201_agent/jar_v1` and `jar_on` plans actually record ratio
2.0.** They cannot serve as a ratio-1 baseline. A new ratio-1 plan was prepared from the raw
saved candidate and run with both clean starting-HEAD source and the changed source. The four
sweep plans all selected seed index 5; the archived plan had seed index 1. Each ratio's squeeze
references, IK, checked paths and bound hashes were regenerated through existing APIs.
The archived plan comparison is reported separately to avoid conflating these branches.

All new cases have a 44-reference native path and an unchanged 88-action budget. All four
new-policy cases terminate at 24.08 s with `native_timeout_lift`; all require the five left-hand
digits. All four enter ordinary checked Lift preparation and physical Lift execution.

Loads below are ordered **thumb / index / middle / ring / pinky**, in N. Peak force is the
maximum sampled whole-hand force across the complete recorded run. Lift heights are relative
to the existing pre-Lift pose, measured during Lift/carry; the requested Lift is 150 mm.
“End Lift” is a measured height, not a retention certification.

| Ratio / policy | Native termination; actions | Contacting at handoff | Per-digit loads | Total at handoff N | Peak N | Max / end Lift mm | Drop / contact | Subsequent outcome |
| --- | --- | --- | --- | ---: | ---: | --- | --- | --- |
| 1.0 / starting HEAD | native timeout error; 88 | N/A: no handoff | N/A | N/A | 0.586 | N/A | No Lift attempt | Native phase failed |
| 1.0 / new | `native_timeout_lift`; 88 | none | 0 / 0 / 0 / 0 / 0 | 0 | 3.249 | 0 / 0 | No held object during Lift | Schedule completed; no physical grasp |
| 1.25 / new | `native_timeout_lift`; 88 | thumb, middle | 7.636 / 0 / 7.611 / 0 / 0 | 15.247 | 264.558 | 42.245 / −1.403 | Lost contact; returned to table | Joint-limit failure |
| 1.5 / new | `native_timeout_lift`; 88 | thumb, middle | 7.688 / 0 / 7.581 / 0 / 0 | 15.269 | 255.437 | 75.044 / −1.661 | Lost contact; returned to table | Joint-limit failure |
| 2.0 / new | `native_timeout_lift`; 88 | thumb, ring | 7.423 / 0 / 0 / 7.862 / 0 | 15.285 | 204.681 | 14.599 / 0.156 | Lost contact; returned to table | Schedule completed, solver-degraded |

No case demonstrates stable grasp/placement. The existing placement route explicitly has no
placement-success classifier and no Hold evaluation (`not_evaluated_no_hold_stage`). Schedule
completion is therefore not reported here as placement success. Final object target errors
were respectively 496.158 mm / 156.856°, 81.799 mm / 133.936°, 154.288 mm / 101.090° and
53.208 mm / 104.357° for the four new-policy ratios.

All native solves were accepted. Whole-run rejected control solves: 0, 5, 4 and 3 respectively;
the unchanged `apply_candidate` policy retained degraded diagnostics. Ratio 1.25 failed at
84.000 s with `left_thumb_CMC_AA` 0.000814814 rad below its lower bound; ratio 1.5 failed at
84.160 s with `left_thumb_IP` 0.000700595 rad below its lower bound. Subsequent metrics after
those stopped executions are unavailable. Their last observed target errors are not final
completed-placement errors. The replay CLI exits zero for returned execution reports even
when motion fails, so conclusions use the reports and physics, not subprocess exit status.

The saved ratio-2 seed-1 plan was also replayed unchanged (`saved_ratio_2/`). Its old policy
completed at action 64 / 21.68 s / 15.639271 N; its maximum pre-Lift-relative rise was 18.514 mm
(the previously documented 19.336 mm uses initial world Z). New policy waits to action 88,
with thumb/ring only and 15.318138 N, then attempts Lift. It reaches 62.208 mm, loses contact,
and later fails a joint limit; peak force 234.093 N, one rejected carry solve. These different
physical outcomes do not establish a single causal explanation for the drops.

The clean ratio-1 baseline and changed execution have **exactly identical** commands, applied
commands, measured configurations and measured forces for all 88 native actions. The archived
ratio-2 baseline and new saved-plan replay are also exactly identical for the original 64
native actions. This isolates the intended completion-boundary change; no tolerance was relaxed.

### Previously missing fingers

`comparison.json` and each replay's `missing_finger_trajectories.json` retain time-aligned
native reference / applied command / measured angles for index, middle and pinky. References
are reconstructed using the existing `episode_references()` and logged clamped reference index.
For the saved ratio-2 plan at timeout, maximum measured-to-reference error across each digit's
joints is 0.000413 / 0.019379 / 0.000928 rad; maximum applied-command-to-reference error is
0.000403 / 0.001197 / 0.000928 rad. These digits moved by up to 0.143701 / 0.117324 / 0.094434 rad
from the first native sample, yet did not contact at handoff. Extra native time did not establish
all required contacts. Tracking the squeeze reference does not guarantee physical contact.

For regenerated ratio 1.0, measured errors at timeout are 0.000021 / 0.003715 / 0.002115 rad,
with no contacting fingers at handoff. Middle contacts at ratios 1.25/1.5; its reference error
then need not approach zero because existing native Stage 2 removes tracking on contact-involved
joints. This task did not change that objective or add contact search.

Whole-hand per-digit loads and MPC force remain separately recorded with timestamps. The
handoff samples in this sweep share 24.08 s and agree to rounding; older separately sampled
15.655 N display evidence is not substituted for the 15.639271 N native sample.

## Verification

Environment: maintained `.conda/bin/python` (Python 3.10), with:

```bash
export PYTHONPATH=src:tests
export MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.conda/bin/python -m unittest test_mpc_contact_completion test_simulation_mpc_stability \
  test_dual_mpc_core_isolation test_dual_mpc_scheduled test_dual_mpc_warm_start \
  test_dual_mpc_soft_deadline test_dual_mpc_integration test_simulation_mpc_bounds \
  test_simulation_tail_collision test_simulation_planning_state test_simulation_object_approach \
  test_simulation_placement_retry test_cartesian_carry test_rrt_placement test_release_aware \
  test_simulation_forces test_contact_frame test_fingertip_forces test_mpc_retreat -v
PYTHONPATH=src .conda/bin/python -m unittest discover -s tests -v
.conda/bin/python -m compileall -q src tests
/home/hao-fang/.cache/uv/archive-v0/ybMZaBS9Gm8eIiW3/bin/ruff check src tests script
/home/hao-fang/.cache/uv/archive-v0/ybMZaBS9Gm8eIiW3/bin/ruff format --check \
  src/ada_grasp_ctrl/pipeline/mpc_episode.py tests/test_mpc_contact_completion.py tests/test_dual_mpc_scheduled.py
git diff --check
PYTHON_BIN="$PWD/.conda/bin/python" \
  ADA_GRASP_CTRL_RELEASE_GATE_ROOT=/tmp/ada-contact-completion-quick-20261201 \
  bash script/run_release_gate.sh quick
```

- Focused suite: **156 passed**, including all 11 new tests, native numerical parity,
  scheduled Stage 4, hardware/grasp-only isolation, Approach, ratio precedence, handoff and contact checks.
- Final full suite: **969 tests: 876 passed, 90 skipped, 3 failed, zero errors**.
- Full Ruff lint, compile, changed-file format and whitespace checks pass.
- Full repository format still reports eight pre-existing unchanged files.
- Fresh quick gate: Shadow 68 success, 4 failure, 21 invalid initialization, 7 degraded,
  zero execution errors. Expected classification inventory mismatch; gate stopped before
  Allegro/LEAP. No golden or tolerance was changed. This is not a passed release gate.

All three full-suite failures were reproduced with clean starting-HEAD source extracted with
`git archive HEAD src pyproject.toml` into `/tmp/ada-contact-baseline`, explicit data/asset/output
roots and local fixture links:

1. `test_dual_mujoco_web.SimulationWebTests.test_preview_execute_hold_reset_same_server_and_passive_editor`
   expects obsolete `Total fingertip ΣFn` text.
2. `test_hardware_placement_integration.HardwarePlacementIntegrationTests.test_one_viewer_target_planning_packet_preview_and_readonly_execution_gate`
   finds no feasible candidate.
3. `test_nominal_hardware_placement.CompiledNominalTests.test_real_calibrated_model_selection_and_complete_plan_without_physics`
   finds no selection.

Baseline commands use the same `python -m unittest <exact test name> -v`, with
`PYTHONPATH=/tmp/ada-contact-baseline/src:tests` and `ADA_GRASP_CTRL_{DATA,ASSET,OUTPUT}_ROOT`
set to this checkout, its `assets`, and its `output`. Logs are in the evidence root's
`verification/`: `final_focused_tests.log`, `final_full_tests.log`, `baseline_nominal_failure.log`,
`baseline_web_hardware_failures.log`, `baseline_hud_failure.log`, `quick_gate.log`,
`ruff_check.log`, `full_format.log`. The first baseline HUD attempt lacked the tests fixture
path; the corrected attempt reproduces the actual assertion. The first changed full suite
had one synthetic fixture error, fixed as described above; its log remains separately retained.

## Reproduction and limitations

The product's existing override is `simulation.squeeze_extrapolate_ratio` in the pipeline
YAML/config. The saved-plan replay CLI has no ratio flag. `sweep.py` in the evidence root uses
that existing config field plus `simulation_candidates()` and `PlacementPreview.prepare()`:
it filters the saved raw candidate list to exactly c0233, writes fresh adjusted candidates,
restores the original settled snapshot, regenerates checked planning artifacts, and invokes:

```bash
PYTHONPATH=src .conda/bin/python script/validate_release_aware_simulation.py \
  output/simulation/contact_completion_20261201_agent/ratio_1_0/plan \
  /tmp/ada-contact-ratio1-fresh --mpc --target-force 15 \
  --use-plan output/simulation/contact_completion_20261201_agent/ratio_1_0/plan/simulation_plan.json
```

Use a new empty output path on every replay. Other ratio plan directories are `ratio_1_25`,
`ratio_1_5` and `ratio_2_0`; all manifests record exact commands. Re-running the entire sweep
requires changing only its evidence output root to a fresh directory, keeping raw source,
candidate, target, config overrides and planner entry points identical. Set the same thread
environment variables above. The clean baseline source root is retained separately.
Two harness setup failures (old config lacked `mpc`; missing scene output directory) are
preserved under `ratio_1_0_setup_failed*`; neither produced physical evidence. Old evidence
was not overwritten. These saved local inputs are required to reproduce the experiment on
another workstation; they are not committed source assets.

Bimanual MPC, contact search, force redistribution and squeeze retuning remain outside scope.
No default changed based on this sweep. More contacting fingers would not by itself prove
stable grasp; timeout-to-Lift only restores an attempt through ordinary planning and execution.

## Follow-up: Execute rejected a right-hand preview (2026-12-01)

Session `full_20261201_224916`, `attempt_0017/placement/target_0012`, selected
`right:right_full:c0269` with ratio 1.0. Execute stopped before constructing the physics
executor with `Reviewed plan changed`. All 13 source hashes still matched.

The forward Cartesian carry report stores `allowed_pairs=sorted(pairs)`, whose elements
are tuples. JSON writes these as lists. `bind_plan()` previously returned the unnormalized
in-memory plan, so the UI's exact comparison with the saved JSON rejected plans with
nonempty contact-pair diagnostics. This is independent of the chosen hand and native
MPC completion policy; it is triggered by the contents of the planning report.

`pipeline/simulation_placement.py::bind_plan()` now uses the existing `jsonable()` conversion
before verification, writing and returning the plan. Preview and disk therefore share the
same representation. The exact Execute comparison and reference-hash checks are unchanged.
`tests/test_continuous_branch.py` reproduces tuple-pair mismatch, verifies the round trip,
preserves caller-owned input and confirms edited source files still fail verification.

Before correction, the added round-trip assertion fails. After correction, 48 tests pass:

```bash
PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .conda/bin/python -m unittest \
  test_continuous_branch test_cartesian_approach test_simulation_object_approach \
  test_simulation_placement_retry test_release_aware test_dual_mpc_integration \
  test_mpc_contact_completion -v
```

Logs: `/tmp/ada-plan-json-before.log`, `/tmp/ada-plan-json-after.log`. Ruff lint and format
checks pass on both changed Python files; compile and whitespace checks pass. A separate
check of the actual saved right-hand plan reconstructed its 56 tuple-pair entries, bound
it in a temporary directory and passed both exact JSON equality and source verification.
No live simulation, original artifacts or running viewer were changed. The running process
must restart and regenerate its preview to load this source fix; resetting its scene alone
does not reload Python modules. No commit or push was performed.
