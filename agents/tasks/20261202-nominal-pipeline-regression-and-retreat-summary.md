# Nominal pipeline regression recovery — implementation and paired validation

Implemented on local restoration commit **`6d97ed6`**, which restores `636b539e09fce0e0e6204f4c34518648187c85fe` while retaining `819a857` visualization changes. Final changes remain in the working tree; nothing was pushed. The evaluated final runtime is the immutable **`source_final_v4`** export, with per-file SHA-256 hashes. `final_source_integrity.json` verifies that working runtime source matches it.

**Single-arm completion recovers to 25/25; full motion improves from current 23/50 to 28/50. Acceptance is not fully achieved:** meaningful dual regressions remain, including `detergent_05__supplemental` on the fixed manifest and `container_02` in the separate exact-boundary Retreat set. Real collisions, recontact and Release failures remain enforced.

All bulk evidence below is relative to ignored `output/simulation/nominal_recovery_20261202/`. Original `nominal_stabilization_20261202` evidence is untouched. No ROS, hardware connection, MPC/controller modification, physics tuning, speed-policy change, collision-threshold relaxation, automatic restart or golden promotion was performed. Existing user-owned 8089 was not stopped or restarted.

## Final changes

- Nominal Retreat saves full `mjSTATE_INTEGRATION`, targets, measured joints/velocities and executor metadata at Release 2. Search starts from measured geometry, with only the existing numerical limit projection. Passive geometry and nonsearchable fingers remain fixed; only active commands are issued. Arm goals return to captured initial joints; searchable thumb endpoints retain measured Release-completed coordinates.
- The old command is no longer a Retreat waypoint. Handoff uses existing `check_start` and `BaselineStream.start`, including the maintained Release 2 hand arrival allowance of 0.15 rad. It explicitly records the old-command/measured delta. This is a checked reference-origin change; it does not teleport qpos/qvel or erase physical tracking error. It does **not** claim the old and new actuator targets are identical or that their difference satisfies a one-tick speed limit. Subsequent linear reference steps retain the existing step/speed checks.
- Forward per-pair contact history permits multi-edge separation, latches disappearance, rejects new/recontact pairs and prevents cumulative penetration-tolerance drift. Hand/table policy is retained. The nominal 0.2 rad separation stop is removed; the RRT extension and hardware/MPC policies remain unchanged. A forward separation tree precedes ordinary bidirectional RRT only in clear space. Final references and shortcuts are checked in execution order; the actual monitor retains the same history invariant with the existing execution tolerance.
- Hierarchy is direct → arm-only → arm/thumb. Retreat shares 10 s stochastic search, first level up to 3 s; Approach retains independent Cartesian continuation then shares 3 s stochastic search, first level up to 1 s. Direct/reference checks are separately bounded. Shortcutting shares at most 1 s across levels; cost is summed CRX edge-L2 travel plus 0.2 times summed proximal-thumb edge-L2 travel. Lower-level success requires the final finger connector and executable reference. Failed shortcuts can fall back to the validated original path before advancing levels.
- Endpoint-first offsets and clearance priority remain. Nearby legal IK goals are hints; Cartesian continuation adopts its reached branch. All Approach methods feed the accepted endpoint into the original forward Grasp/Squeeze helpers. Original Cartesian/finger targets, synchronized linear timing, displayed goals and unrelated visualization/speed settings remain.
- A diagnosed nominal-only distance-query correction reuses the existing table separating-plane proof. MuJoCo can report approximately −86 mm for a mesh whose every vertex is above the table. A negative result is corrected **only** when all transformed vertices prove separation above the table top by more than the existing numerical epsilon. Intersecting, coplanar or uncertified geometry retains the original negative result. Single-arm MPC planning and other consumers do not opt in. No contact is suppressed and no clearance/support threshold changes.
- Existing Viser gains a collapsible read-only Validation Replay panel: All/Single/Both, revision and result filters, play/pause, restart, seek and 0.5/1/2/4x. Compact actual-state/force traces include failure endpoints. Private display data isolates playback; live controls and goal overlays are restored on exit. Legacy missing forces are labeled unavailable. Retreat-only runs are not counted as full motion completion.

## Fixed 50-scene comparison

The frozen manifest is `agents/tasks/20261202-nominal-recovery-validation-manifest.json`: five small assets × five scenes and five large assets × five scenes. All 50 settled scenes passed existing initialization checks (`preflight50.json`). Only invalid historical scenes were replaced, with provenance recorded before freezing. Hard valid scenes were retained. Fifteen additional small-object scenes were inferred once; all three revisions reuse the same inputs, candidate pools, poses and seeds. **All 50 input records match exactly across revisions** (`paired_input_integrity.json`).

| Runtime source | Single completed / 25 | Dual completed / 25 | Total completed / 50 |
| --- | ---: | ---: | ---: |
| Earlier `2d5fe433a539a23121a613e9aca2174912cabcdb` | 21 | 6 | 27 |
| Current `636b539e09fce0e0e6204f4c34518648187c85fe` | 22 | 1 | 23 |
| Final `source_final_v4` | **25** | **3** | **28** |

The earlier dual denominator contains one **900 s censored harness timeout**, `milk_carton_03`; it is not a geometric impossibility claim. Earlier `small_bottle_03` has a MuJoCo numerical-warning failure. Current and final have no harness-censored cases. All 150 outcomes are retained and aggregate root reports/manifests are rebuilt from per-scene records in manifest order.

There are **no single-arm completion regressions against either baseline**. Gains versus current are `mug_03`, `small_bowl_01`, `small_bowl_02`, `box_03`, `box_05__supplemental`, and `milk_carton_05__supplemental`. Final dual completions are the latter three dual cases.

Current `detergent_05__supplemental` completes with candidate `both_full:c0454`, seed 7. Final selects `both_full:c0458`, seed 1, and its checked arm-only Retreat actually recontacts with the left thumb/object, pair 30/148, at 33.64 µm penetration. It is a retained regression, not a physical-only drop or a hidden cleanup success. Against the earlier revision, five dual completions become failures: `can_02`, `can_03`, `milk_carton_02`, `detergent_03`, `detergent_05__supplemental`. The earlier executable references for all six earlier dual completions violate the retained positive Approach clearance policy; minimum reported distances range into 2.8–9.9 mm penetration. Those counterfactual diagnostics do not justify restoring illegal paths, nor do they erase the observed paired regressions.

Final remaining failures are all dual: 2 pre-execution planning failures (`book_02`, `box_02`), 3 actual Approach collisions, 1 Release planning failure, 2 unchanged Release 2 arrival timeouts (`can_01`, `can_04__supplemental`), 3 Retreat planning failures and 11 actual Retreat separation/recontact failures. No candidate is rejected merely for dropping the object. Release policy, gains and runtime thresholds remain unchanged.

Authoritative paths: `validation50/{baseline,current,final_v4}/`, `comparison50_final.json`, `outcome_inventory_final.json`. The comparison contains per-scene phase outcomes, selected candidate, methods/dimensions/budgets, costs, reference/actual durations, sampled per-wrist translation lengths, CRX/thumb travel, tracking discrepancies and physical labels. Travel uses summed per-edge L2 radians across active coordinates; actual travel is a recorded-cadence lower bound with **raw measured soft-limit excursions preserved**, not clipped. Per-scene selection can differ; cross-candidate path averages are not presented as controlled path-quality improvements.

## Exact-state Retreat isolation

The original 22 Release-completed cases were rerun with their saved prefix plans and immutable current source to capture complete restorable boundaries. `mj_setState` restoration verifies the entire integration vector and targets before isolated execution.

| Variant, identical boundaries | Single / 10 | Dual / 12 | Total / 22 |
| --- | ---: | ---: | ---: |
| Current `636b539` | 9 | 1 | 10 |
| Actual-state start, old reduced search | 10 | 2 | 12 |
| Multi-edge, arm/thumb search | 10 | 2 | 12 |
| Final hierarchy, exact final source | **10** | **2** | **12** |

Stage variants are diagnostic combinations, not pure one-line ablations: the actual-state variant retains old search-edge behavior but uses final forward-reference validation and the actual contact monitor. Intermediate variants complete `container_02` and `detergent_04`; final completes `box_03` and `detergent_04`. Identical aggregate counts conceal this difference.

`mug_03` recovers from the old retained-transition rejection. `milk_carton_02` gets past the old reconciliation connector but actually recontacts almost immediately. `milk_carton_01` has an invalid final arm goal against actual object geometry. Final `container_02` has a valid shorter arm-only reference but actual left-pinky/object recontact (pair 62/146, 21.53 µm); the original longer arm/thumb route completes. Maximum all-joint tracking discrepancy at that failure is 0.01197 rad. No tracking termination gate or automatic alternative execution was added.

Evidence: `boundaries/`, `retreat_stages_v2/{actual_state,multi_edge}/`, `retreat_final_v4/final/`, and `retreat_comparison_final.json`, including exact pairs and planned/actual travel. `retreat_stages_v1` contains an exploratory trace-finalization bug and is not authoritative.

## Fixed-candidate Approach and numerical diagnosis

Same candidate/seed, source and target; wrist lengths below are metres along the accepted Approach path, excluding later carry. Joint-space paths are densely interpolated. These are not whole-pipeline success rates.

| Case | Earlier | Current | Branch-only | Final |
| --- | ---: | ---: | ---: | ---: |
| mug_01, right | 0.20947 Cartesian | 0.39142 RRT | 0.39142 RRT | 0.28135 arm-only |
| mug_03, right | 0.17216 Cartesian | 0.38365 RRT | 0.38365 RRT | 0.18194 arm-only |
| jar_01, right | 0.34700 Cartesian | 0.38152 RRT | 0.38152 RRT | 0.37656 arm/thumb |
| book_01, left/right | 3.72662 / 4.89452 | 4.42181 / 4.42826 | No accepted path | 0.55374 / 0.43396 arm-only |

Mug_01 CRX travel changes 2.94652 → 2.61710 rad; mug_03 changes 1.91083 → 1.47803 rad. Branch-only retains nearby endpoint selection and forward adoption but disables the new stochastic hierarchy. It reproduces current simple-case detours: **the observed shortening is not evidence that removing a forced branch connector alone fixed them**. Cartesian fallback, clearance, hierarchy and shortcutting are material causes.

Fixed mug_03 reaches a valid short Approach but later carry/place fails; full selection finds another candidate and completes. Fixed can_02 fails executable-reference clearance and is not executed. Book_01 exposed a shortcut/reference sampling gap; final levels now require the existing complete `check_reference`, and its unsimplified arm-only fallback plans successfully. Evidence: `approach_matched/{baseline,current,branch_only}/`, `approach_matched_v4/final/`, `approach_comparison_final.json` (branch deltas, endpoint residuals, connector lengths, methods and costs).

An initial final candidate (`final_v3`) regressed `small_bowl_03`. Same-candidate investigation found a 3.88 rad alternative legal joint branch with only 1.89e-15 m / 1.28e-14 rad wrist-pose difference. The resulting virtually identical attachment triggered a −86 mm table-distance result although all mesh vertices were above the table. The nominal geometric-proof correction resolves this: final `small_bowl_03` completes with the original successful candidate `right:right_full:c0236`. Evidence: `bowl03_same_candidate_geometry.json`, `bowl03_fixed_geometry.json`, `bowl03_fixed_probe/`. All 50 scenes were rerun after this correction; v1/v2/v3 results remain preserved and superseded.

Independent audits cover 42 earlier, 46 current and 48 final executed plans. Earlier has 29 Approach query-rejection cases, current zero, final one numerical ambiguity (`jar_03`). All **39 planned final Retreat references** pass independent forward validation; 9 executed prefixes never obtain a Retreat reference. No audit error remains. Scope is executable Approach and Retreat; this is not an independent continuous-proof audit of every carry phase.

At jar_03 Pregrasp t=1.0619465837413644 s, MuJoCo hand/object pair 101/192 returns zero, while ±1e-12 s yields ~2.915254 mm. At the **exact rejected configuration**, all transformed mesh vertices projected onto a separately obtained separating axis prove a minimum gap of **2.915254193409 mm**, exceeding the unchanged 2 mm clearance. The raw rejection remains in the audit; no hand/object query override was added. Evidence: `reference_audit_v4/`, `audit_inventory_final.json`, `jar03_dense_clearance_probe_v4.json`. Raw oracle pass counts and this independent geometric certificate are deliberately distinct.

## Tests and provenance

- Canonical full suite: **1,034 tests, 2 failures, 90 skipped**, 220.278 s (`full_tests_v4.log`). Both failures reproduce on restored baseline: `test_hardware_placement_integration.HardwarePlacementIntegrationTests.test_one_viewer_target_planning_packet_preview_and_readonly_execution_gate`; `test_nominal_hardware_placement.CompiledNominalTests.test_real_calibrated_model_selection_and_complete_plan_without_physics`. No new test failure remains. The separate restored-export asset error was a symlink/export-root artifact.
- Focused recovery tests: 10 passed, including negative-oracle separation proof, actual-state handoff, fixed coordinates, cumulative contact history, recontact, hierarchy/fallback and cancellation. Existing Approach, paired-placement, RRT and replay tests also pass and are included in the full suite.
- Ruff lint, compileall and `git diff --check` pass. All 26 changed/new Python files pass formatting. Whole-repository formatting reports 8 unchanged pre-existing files; see `format_final.log`.
- Maintained quick gate ran and failed the existing Shadow classification inventory: 68 success, 4 failure, 21 invalid, 7 degraded, 0 execution errors. It stops before Allegro/LEAP. No golden/inventory changes; no passing release claim.
- Final evaluation uses four workers, baseline comparison three, one BLAS/OpenMP thread each. Shared-host wall-clock budgets can affect search outcomes. These are paired empirical results, not a same-worker deterministic reproducibility claim. The earlier v3 scheduler transition is separately recorded; v4 is one complete fresh run.
- Final runtime hashes, input integrity, immutable source exports, per-case logs and reproduction drivers are retained under this evidence root. Bulk outputs are not committed.

## Replay and physical labels

Open the final index in the normal application (default port 8089):

```bash
.conda/bin/python script/run_dual_grasp_pipeline.py \
  --environment simulation --selector hierarchical --arms auto \
  --grasp-model native_multimode --placement-aware --placement-execute \
  --validation-replay output/simulation/nominal_recovery_20261202/replay/index.json \
  --output-root output/simulation/replay_review_NEW
```

If replacing an existing user-owned 8089 viewer, stop it manually first. `--viewer-port 18089` starts an isolated viewer instead. Playback reads saved actual traces; it does not rerun inference, planning or physics. Failed and planning-only cases remain accessible. `retreat_*` revisions are explicitly Retreat-only and are excluded from full-motion filtering.

Physical placement is an **offline browsing label**, never a runtime gate: ≤30 mm position error, ≤15° orientation error, ≥0.5 s post-release evidence, ≤5 mm / 3° terminal stability, ≤3 mm support gap within the finite table footprint, ≥30 mm lift and transport, plus acquisition evidence. Full orientation is required; no unsupported symmetry equivalence is assumed. Missing evidence stays unknown. Recorded acquisition/retention are contact proxies, not independent proof of grasp quality. Physical success can coexist with a later motion failure.

Real Viser tests on isolated 18089 exercise HTTP/WebSocket publication, actual start/mid/end poses, seek/restart, all speeds, filters, recorded forces/HUD alignment, zero physics steps, live-qpos isolation and restored overlays. Successful saved-trace tests and final case IDs are recorded with the final index below.

The final index contains **238 validation cases and one supplementary pre-reset view**, with 225 recorded trace views and 14 planning-only/censored cases without execution. Final physical labels: **15 true, 13 false, 22 unknown**. Concrete qualifying cases include `final/mug_01`, `final/box_03`, `final/milk_carton_05__supplemental`, and `final/small_bowl_03`. `current/box_03` demonstrates physical placement success with later motion failure. Earlier baseline physical labels remain unknown where acquisition/release evidence is insufficient.

Final-source viewer evidence is `viser_final_v4/viewer_evidence.json`: `final/mug_01` passes actual-pose rendering, four speeds, zero physics, live-state/overlay isolation and a seven-contact frame with matching force-marker positions and HUD timestamp on port 18089.

Four earlier baseline failures lacked a recorded terminal frame. Saved-plan reruns on immutable `2d5fe43` reproduce **every previously recorded q/object pose/timestamp exactly** and the same outcomes, then capture the real terminal state (`legacy_terminal_recovery/equivalence.json`). Three collision clips now include that final frame and original-policy rejected pairs. The numerical-warning case `small_bottle_03` causes MuJoCo to reset its clock from 56.28 s to 0.004 s. Actual timestamps are not fabricated: `baseline/small_bottle_03` shows the exact post-reset terminal state, and `baseline_before_reset/small_bottle_03` exposes the recorded pre-reset trajectory separately. Original outcome reports remain unchanged. Final runs have zero unexplained terminations; the earlier report's three missing-collision-detail flags are supplemented by these recovered frames.

### Replay calibration correction after user review

The user reported a floating left hand in `final/box_05__supplemental` starting at slider 75.221 s (recorded frame 75.76 s). The real CLI applies current base/hand-mount calibration at startup, whereas these runs used `commit_snapshot`. Earlier viewer checks constructed SceneBuilder directly and missed this CLI calibration difference. A read-only WebSocket capture of the user's running viewer confirmed the correct object mesh/pose but approximately 9.15 mm maximum coordinate error at the left thumb body. Recorded contact points remained within 1 mm of the original object and finger visual meshes; the displayed calibration was inconsistent with those recorded contacts.

Replay now reconstructs robot world transforms using the recorded snapshot in private FK buffers, mapping bodies by name into existing display handles. Existing traces resolve the snapshot from saved plan references; new traces include additive `robot_snapshot` metadata. All 225 indexed executed views have a saved model reference. Live calibration, controllers, trajectories and outcome labels are unchanged. Legacy traces without model provenance retain their previous current-model fallback.

Validation: both `test_validation_replay.py` tests pass, including a deliberate 30 mm live hand-mount difference, original-snapshot FK/publication checks, no physics stepping, and live-state isolation. Ruff, compile and diff checks pass. Headless Chrome renders the corrected 75.221 s frame using the actual CLI's calibrated configuration; screenshot: `output/simulation/nominal_recovery_20261202/box5_display_diagnostic/fixed_75.221.png`. This viewer-only correction postdates immutable `source_final_v4`; no new motion evaluation is claimed. Existing viewer processes must be restarted to load it.
