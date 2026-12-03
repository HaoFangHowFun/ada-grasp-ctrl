# ADA-Grasp-CTRL — Fix Approach Feasibility and Candidate Retry

## 1. Mission

Implement the smallest changes necessary to make the hardware Grasp-to-Place pipeline select and plan an actually feasible candidate instead of failing immediately after endpoint selection.

Repository: https://github.com/HaoFangHowFun/ada-grasp-ctrl/tree/main

Reviewed baseline: `bdd33e097cf2700cdbd7ad3097fbb2df2ee44b9c`.

Work in the existing checkout (`~/hugs-workspace/ada-grasp-ctrl`). Inspect `git status`, the current HEAD, and any newer changes first. Preserve user changes, calibration, run artifacts and existing working functionality. Do not reset, revert or overwrite unrelated work.

**Minimal implementation, minimal restrictions, pipeline completion first.** Implement the three agreed fixes below; do not redesign the architecture or add optional features.

## 2. Diagnosis and reproduction evidence

Read the user-provided `20261129-three-camera-grasp-placement-diagnosis.md` if available locally (or locate the corresponding run artifacts directly). Historical runs under `output/hardware/`:

| Run directory suffix | Target | Candidate / result |
| --- | --- | --- |
| `three_camera_grasp_20261129_191151` | `target_0001` (also `0013`) | `both_full:c0440`; two endpoint-feasible candidates, approach invalid_goal |
| `three_camera_grasp_20261129_191647` | `target_0001` | `both_full:c0413`; one endpoint-feasible candidate, approach invalid_goal |
| `three_camera_grasp_20261129_192547` | `target_0026` | No endpoint-feasible candidate; distinct upstream failure |

For the first two runs, the diagnostic reports zero forbidden contacts at the initial state, but 32/26 forbidden contacts at the arm-only approach goal with initial fingers. Maximum hull penetration was 54.249/59.110 mm. Using the full predicted pregrasp configuration reduced maximum penetration to 3.286/9.941 mm; both full pregrasp configurations passed the existing pregrasp collision policy. RRT returned `invalid_goal`, `iterations=0`, in about 3 ms. This is an inconsistent endpoint contract, not a search-time problem.

The 19:25 run failed upstream in endpoint IK/collision selection (including pregrasp penetrations of 29.84 and 38.41 mm). Do not assume the proposed changes resolve this case. Report its actual result separately if replayed.

The object is large. `both_full` selection is expected and is NOT a defect. Do not change HUGS scores, mode availability threshold (currently 0.9), generated candidates, native multimode ranking, mode eligibility or forced-arm behavior. Do not introduce forced single-arm fallback.

## 3. Task A — Hand Preshape before arm-only Approach

Primary files: `src/ada_grasp_ctrl/pipeline/nominal_placement.py`, existing `pipeline/rrt_placement.py`, `motion_planning/placement_collision.py`.

Current code creates the approach goal by copying the initial configuration and replacing only `scene.arm` with the pregrasp arm joints. The hand remains in its initial configuration; that is not the pregrasp configuration checked by the selector.

Change the hardware nominal planning prefix to:

```text
Captured initial q56
  -> Hand Preshape (active fingers only, linear)
  -> Approach (arm-only RRT-Connect with pregrasp fingers fixed)
  -> Pregrasp endpoint (same full configuration as selector)
  -> Grasp -> Squeeze -> existing remainder
```

- Construct `q_preshape` from the captured initial q56. Copy only the active 22/44 finger joints from the selected branch's `stages.pregrasp.q56`. All arm joints and inactive joints remain unchanged.
- Use the existing full-configuration linear transition checker for initial -> preshape, with the existing pregrasp collision policy. Do not add a new collision checker or new thresholds. If this transition is infeasible, reject that branch and continue Task C.
- Set the planning scene's fixed configuration to `q_preshape` BEFORE invoking the existing arm-only RRT. The RRT goal must be exactly the selected full pregrasp configuration, with the same active fingers. Verify frozen joints are unchanged in all reconstructed waypoints.
- Single-arm RRT remains 6 DoF; paired RRT remains 12 DoF. Do not plan in 28/56 DoF, or change the existing RRT settings, shortcutting, smoothing or local corner blending.
- Preserve trajectory continuity from the original captured initial state, including the preshape transition. Keep existing Pregrasp endpoint identity. If Pregrasp is now a no-op, avoid unnecessary duplicate motion/dwell where compatible with existing semantics. Reuse an existing stage representation if possible; otherwise introduce only the minimal `hand_preshape` stage and update placement-specific phase metadata, schedule/preview and packet adapters as necessary. Do not rewrite the shared executor or relax its validation. If a stage enum is the only blocker, make the smallest compatible schema/metadata change rather than discarding the transition.
- Passive arm/hand commands remain unchanged. Use the selected branch's original grasp, squeeze and placement endpoints; preserve fixed nominal attachment, carry and retreat behavior.

## 4. Task B — Unify Approach and Pregrasp collision policy

The approved 10 mm tolerance applies to the **existing eligible active-hand/object contact categories** throughout Hand Preshape, Approach (all sampled RRT edges, endpoints, shortcuts and accepted corner blends) and Pregrasp. It is a nominal convex-hull geometry tolerance, not permission for real physical penetration.

Use the existing `forbidden_contacts(..., phase="pregrasp")` policy as the single source of truth for this contact category. Avoid duplicating a hard-coded threshold. Ensure the full pregrasp state has the same active hand/object acceptance semantics in selector and approach planner. Continue to evaluate the existing full scene, with the same object hull and table geometry.

- Preserve all existing non-hand/object collision rules, including arm-object, arm/table, hand/table, robot self/inter-arm, passive-hand/object, object/table support, and joint limits. Do not change which hand body classes are eligible for the existing tolerance. Keep existing Grasp/Squeeze/Carry/Settle/Release/Retreat policies exactly as they are.
- Apply the approach policy consistently to RRT goal/start checks, edges and postprocessing; do not accept an unchecked final segment or unchecked fallback. Prefer a hardware-placement-specific opt-in on the existing planning scene if needed to preserve simulation behavior; the simulation pipeline must remain unchanged.
- No Above Object, adaptive overhead approach, extra waypoint, extra Cartesian offset, new IK target, new clearance parameter, extra safety layer or new rejection threshold.
- Do not increase any other tolerance or disable existing protections. Do not modify ROS-level behavior. Do not claim that a hull tolerance guarantees collision-free physical execution.

## 5. Task C — Minimum-effort ordered Candidate and IK Branch Retry

Primary files: `grasp_selection/multi_arm.py`, `grasp_selection/hierarchical.py`, `pipeline/dual_selection.py`, `pipeline/hardware_placement.py`, `pipeline/hardware_placement_ui.py` (all under `src/ada_grasp_ctrl/`).

Current backends already accumulate feasible endpoint solutions and sort by `(effort, candidate_id, seed_index)` but return only `feasible[0]`. The hierarchical selector also retains only one winner per mode, and `HardwarePlacementApp.prepare()` calls `plan_nominal()` exactly once.

Retain the existing feasible branch data and expose it to hardware placement with a minimal opt-in or internal interface. Preserve default selector behavior for legacy Grasp-only and simulation callers.

Algorithm:

1. Run inference once using the existing captured observation/cache. Keep the current hierarchical priority and eligible modes exactly unchanged.
2. For each existing ranked eligible mode, evaluate endpoints using the existing IK seeds, contact checks, placement gate and scoring. Retain every already feasible branch, including alternate branches of the same candidate. Use existing backend sorting and merge active-side results as appropriate.
3. Within the current mode, visit distinct feasible branches in ascending `(effort, candidate_id, seed_index)`. Effort remains the existing sum of squared CRX joint displacement from initial to grasp (existing weights unchanged). Do not compare modes by effort or rerank modes. If all branches in one mode fail, continue only to the next mode already eligible under the original ranking; no new modes are generated or enabled. In a both_full-only run, remain both_full-only.
4. Attempt `plan_nominal()` for each branch using a fresh/reset planning scene and the same immutable captured state, cloud, target revision, calibration and configuration. Reuse already computed endpoint and placement IK results. Full planning includes preshape through retreat. Stop at the first full feasible trajectory. Do not pre-plan all branches after finding success.
5. Retry ordinary candidate-local planning failures (invalid goal, blocked transition, collision, IK infeasibility, planner timeout, etc.). Classify them explicitly using the existing planner results or a narrow planning-failure exception; do not swallow arbitrary exceptions. Cancellation, changed target identity, malformed global configuration/state, or unexpected programming errors must stop/propagate. Do not retry after hardware execution starts.
6. Optional exact deduplication only for equivalent complete endpoint/placement configurations and task semantics, retaining the earliest ranked branch and provenance. Do not use approximate deduplication or cap the number of distinct branches. No new retry limit, global timeout or heuristic ranking. Retain existing individual planner budgets.
7. If no endpoint branch exists, retain the existing no-feasible-grasp outcome. If endpoint-feasible branches exist but all full plans fail, report a distinct motion-planning failure with branch IDs, seed indices, efforts, stage/reason and elapsed time. Do not export an executable packet or silently fall back to unchecked motion.

Conceptually:

```python
for mode in existing_ranked_eligible_modes:
    branches = existing_endpoint_feasible_branches(mode)
    for branch in sorted(branches, key=existing_effort_order):
        check_existing_cancellation()
        try:
            nominal = plan_nominal(fresh_scene(branch), branch, same_target, ...)
        except CandidatePlanningFailure as exc:  # conceptual; adapt to existing types
            record_failure(branch, exc)
            continue
        return finalize_selection_and_export(branch, nominal)
return report_no_motion_feasible_solution()
```

Do not rerun HUGS or already evaluated endpoint IK as a retry mechanism. Preserve existing lower-priority mode short-circuit behavior once a complete feasible plan has been found.

### Winner identity and integration

- Final `selection.json`, `hierarchical_selection.json`, selected mode/side/candidate ID, IK `seed_index`, effort, grasp-plan provenance, `nominal_plan.json`, 8089 preview, timed packet and run report must all describe the actual motion-feasible winner. Update existing audit/projection functions rather than bypassing identity validation or manually editing hashes. Recompute existing digests via the original export path.
- Record endpoint-feasible branches vs motion-feasible winner clearly. Log failed attempts and successful attempt (candidate ID, seed index, stage/reason, duration), using existing artifacts where possible. Do not label an endpoint-only winner as executable.
- Keep the existing 8089 target-selection workflow, preview and cancellation/target revision lifecycle. No additional clicks, confirmation gates, GUI panels or new CLI flags. Target edits must not publish or display an obsolete successful plan.
- Keep shared time parameterization and packet export semantics unchanged apart from minimal stage/metadata compatibility. If export fails because of a genuine integration error, report it, not a false candidate rejection or success.

## 6. Explicit non-goals

- No model inference/training, mode threshold or scoring changes; no single-arm mode injection.
- No camera fusion, calibration, object hull or table geometry changes.
- No changes to existing `hardware_placement.clearance_m`, carry constraints, nominal attachment, placement height, release-to-default-hand behavior or retreat arrival policy from current HEAD.
- Preserve the latest checked approach/retreat smoothing and continuous timing fixes.
- No shared executor redesign, speed changes, ROS topic changes or edits to `bimanual_manipulation`, `dual_crx_control` or `dual_sharpa_wave_ros2`.
- No simulation behavior changes, MPC, online replanning, new safety checks/thresholds, new dependencies or unrelated refactoring.

## 7. Verification and hardware authorization

**No physical motion is authorized.** Do not send motion commands to CRX or Sharpa, start a motion execution path, create hardware command publishers, call motion/enable/reset actions or publish mock commands on ROS Domain 87. The user will perform all real movement tests. Preserve existing runtime protections.

Prefer offline replay of saved runs. If live hardware is available, ROS Domain 87 may be used for subscription-only camera, robot-state and tactile reads and preview/export-only planning; do not start any executable hardware command path. Use fake publishers or an isolated mock domain (e.g. 88, localhost discovery) for command-stream tests, with hardware transport disabled. Do not change global ROS settings or hardware configuration.

### Required focused tests

- Reproduce the historical arm-only invalid_goal from the saved snapshots if available. Compare old/new initial, preshape and full pregrasp configurations, collision categories and maximum nominal penetration. Replay `191151` and `191647` using saved observation, robot snapshot, original candidate data, target and original calibration/configuration. Avoid recapture or inference unless saved data are unavailable. Do not substitute the newest calibration into historical cases. Report exact missing evidence if replay cannot be performed.
- Unit/fixture tests: 1-arm left, 1-arm right, both-arm preshape continuity and fixed pregrasp fingers during every RRT sample; inactive joints unchanged; 6/12 DoF only.
- Policy regression: eligible active-hand/object contact below existing 10 mm tolerance accepted throughout hardware approach, above tolerance rejected; preserve exact incumbent boundary semantics. Other collision categories unchanged. Test same policy in endpoint and edge checks and in accepted smoothing. Verify simulation unchanged.
- Retry regression: best branch fails, second branch of the same candidate succeeds; best candidate fails, another succeeds; both-arm branches; original mode priority and effort sorting; all fail; cancellation/target identity change stops; no repeated inference/endpoint solves; no planning after success. Use mocks as needed; prove actual final winner propagates through export/preview/digests.
- Validate all resulting stages and continuity in the existing shared timing/packet/preview path. Run focused tests for nominal hardware placement, hierarchical selector, paired candidates, RRT and path smoothing, hardware placement UI, timed packet/stream and relevant existing Grasp-only/simulation regressions. Use the repository's actual test names and environment, not guessed commands. Run Ruff, changed-file formatting, compile checks and `git diff --check` where available.
- Historical latest commit reports 40 focused tests passing and full suite 817 total / 721 passed / 95 skipped / 1 known placement-selection failure. Distinguish pre-existing failures from new regressions; reproduce if necessary. Do not alter baselines just to pass. Do not claim a test passed unless run.

A replay may move the failure to a later stage or exhaust branches; that is an honest result, not permission to relax unrelated constraints. The desired outcome is a complete feasible hardware plan/preview/packet for the reported cases whenever an existing candidate permits it. If none does, identify the precise blocker and leave it visible.

## 8. Deliverables / acceptance

Implement the changes and return a concise report with:

- HEAD and changed files, plus brief implementation summary.
- Before/after replay table: run/target, mode, candidate and seed, effort, endpoint-feasible branch count, planning attempts, per-stage failure/success, elapsed time and final packet/preview status.
- Tests run, pass/fail/skip counts, any known baseline failures or missing local artifacts, and any residual blockers.
- Exact existing hardware preview/export-only command(s) that work after the change, and the normal user-only execution command. Clearly label commands that would move real hardware; do not execute them yourself.
- Confirmation of no hardware motion and no unrelated model/calibration/executor changes (identify any necessary minimal stage-contract adaptation explicitly).

Do not create a new implementation plan instead of implementing. Do not push changes without the user's request. Keep the patch small and preserve the existing pipeline.
