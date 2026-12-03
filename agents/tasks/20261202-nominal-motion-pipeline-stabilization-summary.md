# Nominal motion pipeline stabilization — 2026-12-02

This is an implementation and validation record, not a new project policy. The work is simulation-only. No ROS/hardware connection, MPC changes, controller-gain changes, physical parameter tuning, inference-model changes, or geometry changes were made. The operator's existing port 8089 process was not stopped or reused. Its running Python process will not acquire these source changes until the operator restarts it.

## Implementation

- `motion_planning/reduced_space.py` resolves canonical arm and proximal-thumb names into 9/18-dimensional spaces. Every RRT sample expands to the complete 56-joint configuration; inactive robots and nonsearchable fingers stay fixed. Existing RRT-Connect, directed edges and shortcutting are reused.
- `pipeline/pregrasp_endpoint.py` selects the actual Pregrasp endpoint before Approach. Offsets are exactly 0, 10, 20, 30, 40, 50 mm, with independent wrist radial directions and one shared scalar offset for bimanual candidates. IK/configuration/signed-distance results are cached per offset and reused for clearance priority 2, 1, 0.5 mm. Endpoint search performs no Cartesian/RRT search. One selected endpoint receives one Cartesian-first/RRT-fallback attempt. A failed source path still skips redundant destination seeds.
- Full active-hand signed distances include palm, proximal finger links and thumbs, even without contact-list entries. The fixed-finger endpoint connector is checked explicitly. Selected original Grasp/Squeeze endpoints remain unchanged. Existing nominal squeeze extrapolation is retained, not retuned.
- Simulation CRX/table, CRX self and inter-robot execution tolerance is 0.0001 m; their planning tolerance is zero. Early active-hand/object execution tolerance is also 0.0001 m, with strictly positive planned clearance. Hardware thresholds remain unchanged. Existing same-hand planning exemption/execution cap, Sharpa/table policy, support and intended later grasp contacts remain. Existing strict tail hand/table policy remains 10 µm. Genuine forbidden contacts no longer become warning-only successful execution; the legacy unchecked linear fallback was removed.
- Runtime Release and Retreat remain measured-state operations after Settle and Release respectively. The existing Release-aware planner is retained. Nominal Retreat uses 9/18-dimensional search with an independent 10 s RRT budget and fixed captured initial arm goal; thumb endpoints retain Release-completed measured values. Fixed nonsearchable fingers retain their completed Release reference. The existing measured-boundary projection and checked command connector remain. No offline Release/Retreat candidate gate was added.
- Retreat retains directed initial-contact separation, no new pair/recontact, no increasing planned penetration and complete initial connector separation. Search, reconstruction and shortcuts use execution direction. Full reduced coordinates participate in the original connector-radius metric. The runtime monitor records forbidden measured separation changes; the pre-existing numerical hand/object separation allowance is retained, without disabling other collision gates.
- Approach/Retreat references use shared segment durations for all active arm/thumb joints and linear interpolation. Thumb paths bypass corner blending. New Cartesian Approach schedules mark `coupled_motion`; old serialized schedules remain readable with their original timing. Complete executable early references are checked, including control-frequency samples.
- Collision evidence is saved before raising: actual/reference full joints, measured object pose, candidate/mode/arms, phase/time, geometry/body pair, depth/tolerance and tracking error. Noncollision failures also save the failure frame. Execution reports distinguish planning, full motion completion, cleanup, physical acquisition, retention and placement. Physical acquisition/retention fields are contact-evidence proxies; physical placement success remains unknown rather than inventing a new threshold.
- Green translucent goal meshes use private FK data, actual adjusted wrist/finger configuration, both active hands and optional complete goal arms. The controls are `Show Pregrasp Hand` (on) and `Show Pregrasp Arm` (off). Revision/candidate/IK-branch changes invalidate stale goals. Sidebar progress includes dimension, offset, clearance, endpoint validation, method/budget and failures. Failed collision links are highlighted red and the scene is preserved.

## Evidence and reproduction

All bulk evidence is local under `output/simulation/nominal_stabilization_20261202/` and is not committed. Inputs include saved settled states, robot state, source/target parameters and cached real native inference, with hashes. Baseline code is exported from commit `2d5fe433a539a23121a613e9aca2174912cabcdb` to `/tmp/ada-nominal-baseline-20261202`. The validated final planning/execution code is frozen in `/tmp/ada-nominal-final-20261202`; `frozen_source.json` binds its source hashes. The final runtime correction is separately frozen in `/tmp/ada-nominal-measured-thumb-20261202`, bound by `measured_thumb_source.json`: searchable thumb endpoints use measured Release-completed values, and the existing command connector remains checked. Every affected scene was fully re-executed with the identical pre-execution plan and fresh runtime planning (`runtime_final`, 22 primary scenes; `supplemental/runtime_final`, 8 supplemental scenes). Earlier-stage failures are unaffected. `final_evidence_selection.json` records this composition and verifies no affected replay is missing. The later progress fix clears goals on same-candidate IK-branch changes and has its own real Viser regression.

Primary fixed manifest: [20261202-nominal-motion-validation-manifest.json](20261202-nominal-motion-validation-manifest.json), ten existing library assets × five scenes, 40 forced bimanual and 10 right-arm scenes. Assets: Can, Bottle, Milk carton, Box, Book, shallow Bowl, Detergent, Container/HotPot, Mug and Jar. The shallow Bowl is an explicitly documented flat-object proxy because the library has no tray asset. No assets were downloaded.

Eleven original large-object placements overlap the initial right robot and fail scene initialization. They remain in the fixed 50-scene denominator and have per-scene failure evidence. They do **not** count as actual bimanual planning coverage. [The separate supplemental manifest](20261202-nominal-motion-supplemental-manifest.json) moves only source XY for those cases, retains original identity/scale/yaw/seed/target/mode, and runs both revisions independently. Supplemental scenes never replace the original failures or inflate the primary suite rate.

Reproduction commands (use fresh output directories):

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .conda/bin/python \
  script/validate_nominal_motion.py \
  agents/tasks/20261202-nominal-motion-validation-manifest.json \
  output/simulation/nominal_stabilization_20261202/inputs \
  --output /tmp/ada-nominal-new-run

.conda/bin/python script/summarize_nominal_motion.py \
  agents/tasks/20261202-nominal-motion-validation-manifest.json \
  output/simulation/nominal_stabilization_20261202 \
  --runtime-results output/simulation/nominal_stabilization_20261202/runtime_final

PYTHONPATH=src .conda/bin/python script/audit_nominal_motion.py \
  output/simulation/nominal_stabilization_20261202/inputs \
  output/simulation/nominal_stabilization_20261202/final \
  /tmp/ada-nominal-reference-audit.json \
  --runtime-results output/simulation/nominal_stabilization_20261202/runtime_final
```

Input preparation uses the same validation entry point with `--prepare` and a fresh inputs directory. Baseline imports use the baseline export's `src` with the same runner and immutable input files. The normal interactive CLI remains unchanged. Independent batch workers use one BLAS/OpenMP thread; some baseline scenes run concurrently and share machine resources with final validation. Wall-clock comparisons are observational, not controlled hardware-independent performance measurements. A 900 s harness cap on isolated baseline/supplemental scenes is classified as harness budget exhaustion, never geometric impossibility. Per-scene `result.json` is authoritative; root reports from parallel single-scene invocations are reconstructed by the summarizer.

## Recovered original cases

Original sources are `output/simulation/manual_20261202_124223/`:

| Case | Original target | Final frozen replay | Interpretation |
| --- | --- | --- | --- |
| Large Can | `attempt_0007/placement/target_0017` | Planning succeeds; Release 2 arrival timeout | Original Approach bottleneck improved; full motion still fails |
| Milk | `attempt_0003/placement/target_0014` | Retreat command connector rejected before execution | Earlier replay exposed increasing physical penetration; final measured-thumb integration rejects the inconsistent boundary |
| Book | `attempt_0005/placement/target_0013` | Full motion completed; acquisition/retention contact evidence false | Physical grasp/placement failure does not automatically terminate valid motion |
| Small Can | `attempt_0023/placement/target_0016` | Full motion completed | Single-arm runtime Release/Retreat regression exercised |

Evidence: `final_frozen_known_can/execution_report.json`, final `measured_known_{milk,book,small_can}/execution_report.json`, associated full physics logs, and `baseline_known_*`/`baseline_milk`. The original `final_frozen_known_*` tails precede the measured-thumb integration correction. The original Small Can saved plan is not grandfathered into the new policy: its Pregrasp has approximately 0.275 mm middle-finger/object penetration and is rejected on replay. A newly planned full run succeeds. `small_can_settle_control_tick/report.json` exactly reproduces 59.12 s, 0.017976247651142478 mm CRX/table penetration using the saved targets and one existing force/control tick. Old tolerance rejects it; new tolerance accepts it. This is boundary evidence, not a full-pipeline replay.

Earlier exploratory `final_v2` and `final_milk_v1` runs are excluded from final rates: they precede strict measured Retreat enforcement/reference fixes. In particular, an early apparent Milk completion became a genuine measured-collision failure when the agreed policy was enforced.

## Checks and preservation

- Full `PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl .conda/bin/python -m unittest discover -s tests -v`: 1022 tests, 918 passed, 102 skipped, 2 failures (`tests_measured_final.log`). Both failures reproduce on unmodified baseline (`preexisting_baseline_tests.log`): calibrated nominal hardware fixture has no candidate; active-launch fixture encounters the user's occupied 8089.
- Focused motion tests: 74 passed; subsequent strict no-fallback tests: 64 passed. The post-freeze goal/IK-branch and planning sidebar tests: 7 passed, including a real isolated Viser WebSocket. The measured thumb boundary has 41 focused tests passing; 24 real scene/executor tests additionally verify no failure reset and separate physical outcome fields. The last full suite includes the final runtime implementation and both added regressions.
- Ruff check and compile pass. Modified/untracked Python files pass formatting after task-only formatting. Whole-repository format failures are the eight pre-existing unrelated files. `git diff --check` passes. No golden results were changed.
- Maintained quick gate retains the established Shadow inventory mismatch: 68 success, 4 failure, 21 invalid, 7 degraded, 0 errors. Allegro/LEAP are not reached after that gate failure. The first quick invocation inherited an incompatible ROS Python path; the corrected `PYTHONPATH=src` invocation is the reported run. Neither issue is reported as a new pipeline regression.
- `original_file_preservation.json` verifies byte-identical original force HUD, robot/target visualization modules, tests and historical documents. The two integrated UI files retain all original content with additive goal/failure integration; their diffs against the starting backups are saved. Generated outputs are ignored, and no commit was created.

## Final batch metrics and limitations

**Acceptance is not achieved.** Planning feasibility/time and failure interpretability improved, but complete motion rates did not. The remaining single-arm regression and genuine execution collisions are not accepted as successful motion.

Official machine report: `comparison.json`; readable tables are `per_scene_results.csv` and `planning_time_by_phase.csv`, with paired full reports in `per_scene_reports/*.json`. The machine report combines `baseline` + `baseline_parallel` and `final` prefixes + explicit `runtime_final` executions. All 50 original scenes have a result. One baseline scene (`milk_carton_03`) exhausted the 900 s harness cap; its comparison is censored. Every failed scene retains its reason, planning attempts and, when execution started, measured physics/report evidence.

| Metric | Baseline single (10) | Final single (10) | Baseline bimanual (40) | Final bimanual (40) | Baseline total | Final total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Endpoint search success | N/A | 10/10 | N/A | 29/40 | N/A | 39/50 |
| At least one successful Approach | 10/10 | 10/10 | 17/40 | 29/40 | 27/50 | 39/50 |
| Complete pre-execution planning | 10/10 | 10/10 | 15/40 | 21/40 | 25/50 | 31/50 |
| Retreat planning, among attempted boundaries | 10/10 | 9/10 | 6/8 | 2/12 | 16/18 | 11/22 |
| Full motion completion | 10/10 | 9/10 | 6/40 | 1/40 | 16/50 | 10/50 |
| Cleanup-only completion | 0 | 0 | 0 | 0 | 0 | 0 |
| Unexpected execution collision | 0/10 | 0/10 | 3/40 | 6/40 | 3/50 | 6/50 |
| Unexplained collision termination (missing pair evidence) | 0 | 0 | 3 | 0 | 3 | 0 |
| Mean planning time, seconds | 5.92 | 8.41 | 215.06 | 48.82 | 160.03 | 38.46 |
| Median planning time, seconds | 4.94 | 7.02 | 123.41 | 40.06 | 56.86 | 30.04 |

Planning times exclude initialization failures and the censored baseline scene: baseline 38 observations, final 39. Per-phase mean/median and their individual denominators are in `comparison.json`; unsuccessful attempt totals are reported separately by their terminal phase and are not falsely presented as phase-only cost. New RRT diagnostics record 9/18-dimensional searches; recorded RRT collision queries total 331,911 versus baseline 623,208 (only reported searches, not a complete count of all IK/static checks). Source retry deduplication skipped 1,003 redundant place-seed attempts in final runs, versus 1,512 baseline. Fewer final skips reflect fewer failed retries, not removal of deduplication. Endpoint offset search has zero path searches.

Final primary failures: 11 initial robot/object overlaps; 8 candidate/planning failures; 21 runtime failures. Runtime failures comprise 11 Retreat boundary/planning rejections, five Approach collisions, three Release 2 arrival timeouts, one Release planning failure and one actual Retreat recontact. Candidate/planning terminal phases include Pregrasp/Approach, Transport and Place; exhaustion/timeouts are not proofs of geometric impossibility. There are no harness/runtime infrastructure errors in the final fixed suite.

`mug_03` is the remaining single-arm regression against baseline. Before the final boundary correction it physically deepened right pinky/object contact (0.3359 mm penetration; maximum joint reference tracking error about 0.1376 rad). The final measured-thumb command connector is rejected before Retreat for increasing penetration/recontact. It remains a failed motion, not a physical-grasp-only failure. A preliminary interpretation that the measured-thumb change introduced this failure was corrected by full paired evidence: it already failed under the stricter runtime policy. The correction retains all nine single-arm completions and changes `container_02` from failed to completed. No tolerances were relaxed to obtain that outcome.

## Independent geometry and visualization evidence

- `reference_audit_final.json` independently reconstructs all 31 accepted pre-execution plans. Across **83,387** dense segment/control-frequency Approach/Pregrasp samples there are **zero forbidden configurations**; the minimum measured active-hand/object distance is **2.2798 mm**, above the selected 2 mm clearance. Distance queries cap at 3 mm, so capped values are lower bounds, not exact distant separations.
- All **11** exported final Retreat references pass forward whole-path hand/object separation and base collision checks in the independent audit. The audit retains original strict tail-table reports; it does not independently reconstruct every measured passive/table boundary. This is commanded-reference evidence, not a claim of perfect physical tracking. One physically executed Retreat still recontacts and is stopped.
- Real Approach paths contain searched thumb motion. Holding initial thumbs fixed along identical arm paths produces rejected configurations in Can/Bottle examples, while the planned references remain clear. Final real Retreat paths also contain searched thumb motion, with fixed Release-completed endpoints. Fixed-thumb counterfactuals on the audited real Retreat paths still pass; **necessity** of thumb motion on those particular paths is not established. A focused blocked-corridor test demonstrates that the shared Retreat RRT can find a path requiring thumb movement, without hard-coded waypoints.
- `selected_pregrasp_hands.html`, `selected_pregrasp_complete_arms.html`, `selected_pregrasp_hands.viser` and `goal_visualization_evidence.json` capture the actual adjusted Can bimanual endpoint. Real WebSocket tests verify mesh/control publication, both hands, private FK and stale-revision rejection. These are isolated exports/tests; no claim is made that the already-running 8089 process loaded the new code.

## Physical outcomes and remaining limits

Physical metrics are recorded only, never optimized: contact-based acquisition 24/26 observed episodes; retention 15/26; contact-loss-after-acquisition 9/24. These are proxies and do not prove a stable grasp or quantify every actual drop. Mean final object translation error is 0.0588 m across 31 executed episodes; single 0.0814 m, bimanual 0.0480 m. Mean final orientation error is 0.2847 rad (single 0.4029, bimanual 0.2284), computed from saved actual and hashed target transforms. A calibrated physical-placement success rate is not available; `physical_placement_success` remains null. The Book known case completes motion despite failed acquisition/retention evidence.

Implemented and verified: named reduced coordinates, endpoint-first search, positive complete-hand clearance, shared linear references, simulation-only numerical tolerance, preserved runtime-tail architecture, detailed runtime collision frames, revision-safe goal geometry and no automatic failure reset. Baseline/final actual simulations and independent reference audits support these claims.

Implemented with limits: some planning connector failures retain a reason and full measured/commanded boundary but not a named rejected geometry pair at the exact connector sample; full all-phase query accounting is not available from older reports. Live failure link highlighting is exercised through real Viser APIs, not an operator screenshot of a failed 8089 run. Physical placement success remains unmeasured; pose-error and contact-based proxy metrics are available.

Remaining motion failures are material: tracking-sensitive premature hand/object collisions, Release arm-arrival timeouts, fixed-goal/command-boundary Retreat infeasibility, and actual Retreat recontact. They were neither suppressed nor labeled successful. Further resolution cannot be claimed from this implementation; no controller/physics tuning, clearance relaxation, arbitrary connector-radius increase or unchecked fallback was used. There is no evidence of improved full bimanual motion completion versus baseline, and the no-new-single-arm-regression goal is unmet.


## Supplemental coverage

All eleven supplemental scenes enter the actual forced-bimanual planner; all eleven find a pre-execution plan, one completes full motion, and ten fail with recorded runtime reasons. This brings actual bimanual planning coverage to **40 distinct scenes** across the retained primary suite and supplements (29 + 11). The primary fixed 50-scene rates above still include all eleven original initialization failures and are not replaced by supplemental successes.

`supplemental_reference_audit.json` independently checks another 36,520 early reference samples with zero forbidden configurations; minimum active-hand/object clearance is 2.4932 mm. The supplemental completion is Detergent 05, with its final measured-state runtime replay. Supplemental baseline comparison is saved separately in `supplemental/comparison.json`: baseline planning 10/11, motion 3/11, mean/median planning 339.61/200.68 s; final planning 11/11, motion 1/11, mean/median planning 86.12/64.21 s. Both revisions have two observed execution collisions; final has zero unexplained terminations versus two baseline missing-pair failures. All eleven supplemental before/after results are present. Rescheduled baseline partial artifacts and the stopped duplicate worker are retained and explicitly excluded in the scheduling records.


The saved baseline references were also audited counterfactually under the **new** 0.5 mm minimum clearance and planning collision policy (`baseline_clearance_counterfactual.json`). Of 25 executed baseline plans, 18 fail that new policy; 18 actually penetrate the target during Approach/Pregrasp. Among 16 baseline motion completions, 9 fail the new planning policy and 9 contain early target penetration. These checks do not rewrite baseline outcome counts or excuse final runtime collisions.

`thumb_retreat_search_evidence.json` isolates actual RRT thumb excursions from command-boundary motion: final Box 03 and Container 02 use 18-dimensional RRT paths with up to approximately 0.35 and 0.50 rad thumb travel respectively, and zero final thumb deviation from their measured Release-completed goals. Container 02 completes execution; Box 03 still fails actual recontact.
