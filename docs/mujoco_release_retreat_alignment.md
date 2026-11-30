# MuJoCo Release / Retreat alignment — 2026-11-30

The alignment now completes in fresh MuJoCo CLI/UI runs with MPC OFF and ON at 15 N. After the initial validation below, the user explicitly authorized relaxing the arrival judgment. Only the default preplanned simulation Release 2 hand tolerance is raised from 0.06 to 0.15 rad (about 8.6 degrees); a larger explicit hand tolerance is preserved. Arm tolerance remains 0.01 rad, settling remains 0.3 s, and the additional arrival timeout remains 8 s. Hardware, optional online planning, assets, gains, and MPC mathematics are unchanged.

## Authorized tolerance adjustment and successful validation

`SimulationExecutor.tick()` applies the 0.15 rad allowance only to Release 2 of an `initial_arm_rrt_connect` simulation schedule, and records the effective tolerance in each physics observation. Finger commands still target zero. The existing thumb/palm contact remains physically present; the user-authorized tolerance accepts its residual error.

Both headless same-scene replays and the actual CLI/UI runs completed. Fresh UI evidence:

| Measurement | MPC OFF | MPC ON, 15 N |
| --- | ---: | ---: |
| UI / execution status | COMPLETED | COMPLETED |
| Final right-arm error vs initial, at completion | 0.005764186 rad | 0.005764187 rad |
| Passive left-arm drift | 0.000118331 rad | 0.000118331 rad |
| Release 2 actual duration | 1.40 s | 5.36 s |
| Retreat actual duration | 8.28 s | 8.28 s |
| Return arrived within 0.01 rad | Yes | Yes |
| Every planned Retreat waypoint sampled | Yes | Yes |
| Retreat right-hand/object contact frames | 0 | 0 |

Retreat retains thumb/palm self-contact (207 sampled frames in each run). No contact or arrival guard was bypassed. The same representative scene and candidate `right:right_full:c0275` were used. On UI shutdown, the existing lifecycle marks the final holding session canceled; each `smoke_report.json` preserves the earlier completed state and phase events.

- [OFF completed CLI run](../output/simulation/release_tolerance_cli_off_20261130/smoke_report.json)
- [ON completed CLI run](../output/simulation/release_tolerance_cli_on_20261130/smoke_report.json)
- [Completion-time metrics, poses and phase errors](../output/simulation/release_alignment_tolerance_20261130/cli_summary.json)
- [Independent headless OFF/ON replay](../output/simulation/release_alignment_tolerance_20261130/report.json)

Reproduce with the CLI commands below and fresh output roots; they now use the updated tolerance automatically. Focused placement/simulation/MPC tests: 46 passed. Full suite: 863 tests, 760 passed, 101 skipped, the same two existing failures. Lint, compile and diff checks pass. The fresh quick gate at `/tmp/release_tolerance_quick_20261130` reproduced exactly the previous Shadow inventory and its three known baseline differences; golden data was unchanged. Logs are in `output/simulation/release_alignment_tolerance_20261130/`.

The remainder records the initial diagnosis and validation **before** the authorized tolerance adjustment.

## Diagnosis and changes

The former simulation path used Pregrasp fingers for Release 2 and fixed-offset IK for Retreat Lift / Retreat. It never targeted the captured initial CRX joints. In the prior representative runs, reported completion still left the right arm 0.560048 rad (OFF) / 0.558943 rad (ON) from its initial configuration. The scheduled retreat goal itself differed by 0.557747 rad. Timer-only completion hid this mismatch; this is distinct from the previously fixed Place interpolation roundoff.

- `pipeline/placement_execution.py`: zero Release 2 fingers; preplan return to captured initial CRX joints using the hardware observation hull, static nominal destination, and existing release transition checks. The default path no longer requires either fixed 10 cm retreat offset or source withdrawal direction.
- `pipeline/nominal_placement.py`: extract the existing `checked_arm_path` and `plan_retreat` operations for shared use. Hardware continues using the same `rrt_placement.arm_path`, `PlanningScene` / `EdgePolicy`, and `smooth_checked_path`; no new search, fallback, collision rule, or attachment update.
- `pipeline/placement_schedule.py`, `simulation_plan.py`: retain every checked waypoint and optional corner radius through `planned_stage` and the shared sampler; validate exact initial-arm / zero-finger return. Old saved schedules and the optional online `rrt_connect` route retain their behavior.
- `pipeline/simulation_executor.py`: honor stage-specific hand arrival, use the existing arrival/settling/8 s timeout loop for Release 2 and Retreat, keep the final reference during settling, and record scheduled versus actual completion plus final initial-arm error. The configured arm tolerance is 0.01 rad and hand tolerance is 0.06 rad; neither was relaxed.
- `ros_execution/shared_packet.py`, `rounded_path.py`: return exact final waypoint values at the endpoint. A new preparation regression exposed last-bit loss from waypoint clock multiplication/division; interior samples and timing laws are unchanged. The strict accepted Place equality check remains.
- `tests/test_placement_execution.py`: left/right goals, passive joints, zero fingers, every polyline waypoint, rounded sampling, MPC runtime equivalence, arrival hold, bounded timeout, and legacy compatibility.

The first five stages and Place / Settle / nominal Grasp Release 1 intent remain intact. MPC retains its existing continuous finger handoff and timing adaptation. Physics remains 0.004 s with 25 Hz references.

## Initial physical evidence before tolerance adjustment

Both invocations used actual CLI, UOP / native inference, UI preview and Execute, candidate `right:right_full:c0275`, the same seed-4 mug scene, P00 and destination X + 0.02 m. The test driver replaces only server construction to use free port 8091; the user-owned 8089 server was untouched. Application metadata still labels its conventional 8089 port. No selection, physics, solver, arrival or collision results were mocked in these runs.

| Measurement | MPC OFF | MPC ON, 15 N |
| --- | ---: | ---: |
| Planned return arm error vs captured initial | 0 rad | 0 rad |
| Release 2 commanded finger error vs zero | 0 rad | 0 rad |
| Final measured right-arm error vs initial | 0.596654341 rad | 0.596654230 rad |
| Final measured passive left-arm drift | 0.000118331 rad | 0.000118331 rad |
| Final maximum finger error vs zero | 0.137159228 rad | 0.137158006 rad |
| Place / Settle actual duration | 4.84 / 0.52 s | 4.84 / 0.52 s |
| Release 1 actual duration | 0.52 s | 1.00 s |
| Release 2 scheduled / actual duration | 1.00 / 9.04 s | 4.949851 / 12.96 s |
| Retreat planned / executed waypoints | 1 / 0 | 1 / 0 |
| Retreat reviewed duration | 7.931088 s | 7.931087 s |
| Actual return arrived | No | No |
| Result | `stage_arrival_timeout` | `stage_arrival_timeout` |

MPC itself completed normally without solver degradation. The nominal return needed only a direct RRT connection; multiple-waypoint and rounded paths are covered by focused tests, not claimed as executed by these blocked physical runs. Arrival tests with synthetic feedback isolate executor behavior and are not physical-success evidence. Left-side contracts were tested, but no left-side full physical run is claimed.

During Release 1, right-hand/object contact was present in all 13 OFF / 25 ON frames. During Release 2 it remained for 1 OFF / 6 ON frames, then disappeared. Right-hand self-contact persisted for 215 OFF / 269 ON Release 2 frames, between `right_hand_C_MC` and `right_thumb_MC`. At the end the CRX tracks Place closely (maximum error 1.38e-7 OFF / 4.35e-8 ON rad), while the thumb CMC AA remains near -0.13716 rad against a zero command. Thus waiting for arm tracking is not the blocker.

Final object world positions were `[0.453557, -0.455756, -0.071549]` m OFF and `[0.452537, -0.456968, -0.071529]` m ON. Position error relative to the nominal transformed original body pose was 17.43 / 18.81 mm. Full transforms, contact observations and per-stage tracking errors are in the summary and original physics logs; these placement errors introduce no new acceptance threshold.

An independent 8 s zero-hand hold at the captured home arm, without grasping or MPC, reproduced a 0.137307 rad error with **no right-hand/object contact**. Thumb CMC AA actuator force was +1.029803 and constraint force -1.029809; the actual velocity was only -0.000120 rad/s. This isolates a physical self-contact obstruction in the existing model. Correcting model geometry/contact exclusions or relaxing arrival would exceed this task's restrictions, so none was done. The original reported oscillation has not been proven fully resolved; this task establishes the wrong return goal, timer-only success, and the remaining zero-hand obstruction.

## Artifacts and reproduction

From the repository root, use fresh output directories:

```bash
PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl .conda/bin/python \
  output/simulation/release_alignment_validation_20261130/cli.py \
  --output-root /tmp/release_alignment_off_new --placement-execute
PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl .conda/bin/python \
  output/simulation/release_alignment_validation_20261130/cli.py \
  --output-root /tmp/release_alignment_on_new --placement-execute --mpc
PYTHONPATH=src .conda/bin/python \
  output/simulation/release_alignment_validation_20261130/diagnose_zero.py \
  /tmp/release_alignment_zero_new
```

- [OFF CLI evidence](../output/simulation/release_alignment_cli_off_20261130/smoke_report.json)
- [ON CLI evidence](../output/simulation/release_alignment_cli_on_20261130/smoke_report.json)
- [Combined metrics and full poses](../output/simulation/release_alignment_validation_20261130/summary.json)
- [Isolated zero-hand diagnostic](../output/simulation/release_alignment_validation_20261130/zero_hand_home_v2/diagnostic.json)

Each CLI session's `attempt_0001/placement/target_0002/` retains `simulation_plan.json`, `path_checks.json`, `physics.jsonl`, `execution_report.json`, and, for ON, `mpc_episode.json`. See `summary.json` for authoritative absolute paths. No bypass run was used to claim successful return.

## Initial regression results

- Targeted modules: 79 tests passed; the additional arrival/hold/timeout test passed. Commands: `PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl .conda/bin/python -m unittest test_placement_execution test_dual_mujoco_simulation test_dual_mpc_integration test_timed_trajectory test_shared_executor test_mpc_phase2 -v`, plus `test_placement_execution.PlacementPhysicsTests.test_release_and_retreat_require_arrival_hold_and_bounded_timeout`.
- Full canonical suite: **863 tests, 760 passed, 101 skipped, 2 existing failures**. The calibrated hardware fixture finds no feasible candidate; the active launcher fixture rejects occupied 8089. Both match the prior task's failures. Shared hardware nominal single/paired planning regression tests pass.
- `ruff check src tests script`, `.conda/bin/python -m compileall -q src tests`, and `git diff --check` pass. Modified-file formatting passes; global format check retains the same eight unrelated formatting failures.
- Fresh maintained quick gate: `PYTHONPATH=src PYTHON_BIN=.conda/bin/python ADA_GRASP_CTRL_RELEASE_GATE_ROOT=/tmp/release_alignment_quick_20261130 bash script/run_release_gate.sh quick`. It fails the same three Shadow classifications as the preceding endpoint-fix run: 68 success / 4 failure / 21 invalid / 7 degraded, zero execution errors, all 100 outputs. Allegro/LEAP were not reached. No golden or tolerances changed. [Exact differences](../output/simulation/release_alignment_validation_20261130/quick_gate_difference.json).

Logs and test drivers are retained in `output/simulation/release_alignment_validation_20261130/`. All earlier Phase 2 and Place precision changes remain uncommitted and preserved; this task makes no commit.
