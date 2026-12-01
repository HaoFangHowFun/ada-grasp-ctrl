# Stage 4 soft deadline and interactive preview — 2026-11-30

The hardware adapter now treats 100 ms as a soft deadline for owned Stage 4
Place/Settle solves. Fresh valid delayed replies can continue through the existing
bounded publisher; stale, invalid and failed replies still fail. Warm start remains
OFF. Simulation demonstrations use the existing viewer and automatic selection;
their failures are retained, and completion after contact loss is not placement
success. No physical robot motion or ROS hardware driver launch was performed.

Baseline HEAD: `b149ef2a883c504589a970bcdf50894b634ed4aa`. The worktree initially
contained only two unrelated untracked task documents, which remain untouched.
The operator subsequently requested committing and pushing this delivery to
`origin/main`, including the two preceding local commits. Generated artifacts are under
`output/simulation/soft_deadline_preview_20261130/` (`E` below).

## Timing and ownership

Only production file `ros_execution/mpc_adapter.py` changes. It retains the original
worker, submit/poll loop, 0.1 s numerical dt and interpolation, nominal 10 Hz solves,
100 Hz publisher, and command bounds. No changes to `shared_stream.py`, global IPC,
worker math, controller/config, contact model, weights, selection, planning or viewer
were necessary. Tests are in `test_dual_mpc_soft_deadline.py`; the existing scheduled
test now expects a fresh Stage 4 duration overrun to succeed. This report is the only
new source documentation.

Before this patch, `HardwareMPC.reference` used `worker.poll(raw=True, timeout=0.1)`
for every solve and separately rejected `solve_duration_s > 0.1`. Planning operations
already used `timeout=None`. `MPCWorker.poll` still defaults to 0.1 s for all other
callers; it checks real monotonic time since submit and uses zero-wait `select`.

The existing result check is `fresh(computed_at, computed_at, now, 0.25)`. In the real
worker, **computed_at is the request's original now**, not solver completion time.
Its solve-duration measurement starts when the worker reads that request. The
250 ms result age therefore includes transport/wait/solve time from the publisher's
snapshot, while solve duration is a separate worker measurement.

Only requests submitted during active scheduled Stage 4 use soft polling. Their
original submission time is checked against that same 250 ms freshness horizon on
every publisher poll, including when no reply arrives. On the first tick exceeding
250 ms (with the unchanged freshness helper's 1e-9 numerical tolerance), an unresolved
request fails through the existing stream-abort/worker-cleanup path. It cannot wait
forever. A returned computed_at is independently checked with the unchanged helper;
no timestamp is replaced with receive time to make a reply appear fresh.

Other existing limits remain: shared feedback default 0.5 s; worker feedback and
tactile estimator maximum age 0.2 s; tactile pose/feedback skew 0.15 s; tactile adapter
stale-after 0.2 s and pose skew 0.15 s. Worker input checks use the request's clock,
as before. A 200 ms reply is eligible only if those original input checks passed and
its result age is still within 250 ms. It is not a guarantee that arbitrary 200 ms
sensor data or replies are usable.

Pending metadata stores request/episode-prefix/operation identity, submission phase,
reference time, original feedback source/receive times and submit interval. Each
Stage 4 request emits at most one soft-miss event. Waiting finishes the previous
100 ms interpolation then holds its goal through the unchanged guards; before a
first goal it holds the current valid command. A new accepted goal starts at the
current applied command. No parallel solve, queue backlog, retry or catch-up burst
is added. The next submission uses current feedback/reference on the existing
cadence; overload reduces the effective solve rate.

Request metadata determines deadline policy even after the publisher changes phase.
Stage 1/2/3 keep both hard checks. Fresh Place replies arriving in Settle are discarded
as obsolete, without rewinding phase clocks. At the timed end of Settle, the existing
handoff freezes the bounded command. Its pending reply is drained/discarded before
`validate_release` is submitted, so solve, release-check and retreat replies cannot
be confused. The existing checked-handoff hold may continue while that operation
finishes; nominal Place/Settle durations are unchanged. Errors or expiry still fail
that handoff. Cancellation closes the owned worker.

Timing events distinguish `on_time_accepted`, `late_accepted`, `obsolete_discarded`,
`stale_discarded`, failure and cancellation, plus one `soft_deadline_miss` marker.
They record receive/observe time, request/result ages, solve duration, submit interval
and reference-hold duration. Acceptance means a worker proposal passed the existing
interface checks; downstream bounds remain authoritative. The existing `MPCProposal`
finite-vector/timing validation is reused before acceptance logging so malformed
replies cannot be logged as accepted. No new numeric limit is introduced. There is
no per-tick log added.

## Deterministic hardware-interface evidence

`mock_acceptance.json` and `{left,right}_{80,120,150,200}_mock.json` contain fake-clock
runs through the real shared publication loop with mocked workers/ROS owners only.
Both sides complete checked release/retreat. All published intervals are 0.01 s
(with floating-point range 0.009999999999999787–0.010000000000001563).

| Reply delay | Outcomes per side in Stage 4 | Soft misses per side | Effective solve rate |
| --- | --- | ---: | ---: |
| 80 ms | 21 on-time accepted; 2 obsolete discarded | 0 | 9.09 Hz |
| 120 ms | 19 late accepted; 2 obsolete discarded | 21 | 8.33 Hz |
| 150 ms | 15 late accepted; 2 obsolete discarded | 17 | 6.67 Hz |
| 200 ms | 11 late accepted; 2 obsolete discarded | 13 | 5.00 Hz |

The 80 ms rate reflects the existing tick/next-solve comparison; nominal scheduling
remains 0.1 s. The two obsolete replies occur at Place/Settle and Settle/Release.
Misses include obsolete pending replies and are unique by request ID. Maximum
recorded hold duration is 80/120/150/200 ms respectively, including the frozen
handoff hold. All cases keep one worker and one pending request, unchanged packet
content and phase durations, current-command interpolation anchors, checked bounds,
one carry check, one release check and one retreat request. The retreat mock takes
250 ms under its existing separate planning policy.

Focused cases also cover no reply, stale returned timestamps, expiry during release
handoff, rejected/degraded worker responses, missing sensing, malformed/nonfinite
commands/timing, wrong episode/operation, cancellation, and delayed native/Stage 3
requests crossing into Place. The real IPC default poll still raises after 100 ms;
Stage 4's explicit nonblocking poll waits only within the original freshness horizon.
These mocks do not measure real worker/tactile/hardware end-to-end performance.

## Operator launch and controls

Run from the repository root, choosing a fresh output path:

```bash
cd /home/hao-fang/hugs-workspace/ada-grasp-ctrl
.conda/bin/python script/run_dual_grasp_pipeline.py \
  --environment simulation --selector hierarchical --arms auto \
  --grasp-model native_multimode --placement-aware --placement-execute \
  --output-root "output/simulation/soft_deadline_preview_$(date +%Y%m%d_%H%M%S)"
```

This exact supported command shape was exercised on `http://localhost:8089`.
The existing server requires port 8089; there is no configurable alternate-port CLI
in this checkout. No unrelated listener was stopped and no production viewer code was changed.
A generated playback-only script was subsequently added under E for viewing the
saved recordings; see the stop-status section below.
Realtime playback is the existing default. Do not add the optional
`--placement-planner rrt_connect` when using active single-arm MPC: that simulation
combination remains unsupported. The default placement path is fully preplanned.

1. In **Object**, select an ID below. Set **X (m)** / **Y (m)**, **Yaw (deg)**,
   **Scale** and **Seed**, then **Confirm Scene**. The existing initial support
   orientation is fixed; there are no roll/pitch controls.
2. Use **Placement candidate** and **Destination X/Y (m)**. P00 preserves orientation.
   **Run UOP-Net once** supplies other directions; select one before
   **Confirm Placement Target**. Source inference and automatic arm/mode selection
   remain unchanged.
3. At **PREVIEW_READY**, inspect the actual arm/mode. Enable **Enable MPC**, keep
   **Target Normal Force [N] = 15**, and use **Phase** / **Playback (%)** to inspect
   the plan. Warm start stays OFF by default. A bimanual selection is nominal,
   never four-stage MPC.
4. Enable **Enable contact forces** for existing arrows/HUD and select
   **Execute Grasp-to-Place**. Observe carry, any reorientation, Place/Settle,
   checked Release and Retreat. A collision or solver failure remains a failure.
5. Use **Reset Scene** for the next object. The same server creates a new
   `attempt_*` and target directory. Reset after a completed run stops its ongoing
   physical hold; the final file may say `canceled` even though the pre-reset
   completion event is preserved in `demo_cases.json`. Do not confuse that cleanup
   with object-placement success.

The automated acceptance used actual WebSocket controls on this same viewer, actual
checkpoint inference and realtime MuJoCo execution. It did not inject candidates or
modify rankings. Initial six scenes use XY (0.45, −0.45) m, yaw 0°, seed 4 and each
catalog's existing default scale. Destination is observed cloud-centroid XY plus
(0.02, 0) m. Exact requested RPY, settled object matrices, target transforms, selected
candidate IDs and paths are in `demo_cases.json` / `demo_metrics.json` and each
attempt's `requested_scene.json`, `settled_state.npz` and `placement_target.json`.

## Recorded cases and stop status

The operator requested ending this task immediately, even with failures. The full
unit suite was stopped before its final result; the new quick gate was not run.
Do not treat either as a pass. At the later commit/push request, canonical compile
and Ruff lint checks passed. The canonical format check reported eight unchanged
files requiring formatting; all three Python files in this delivery passed. No
unrelated files were reformatted.
The original interactive demo viewer was closed for regression testing. After the
operator clarified that the recorded demonstration was still required, a playback-only
viewer was started at **http://localhost:8089**. It loads saved measured robot and
object trajectories; it does not rerun planning, control or physics. The default is
the complete right-hand mug MPC ON reference recording. The dropdown includes OFF
and the other recorded attempts, with failures labeled. Playback can be paused,
looped, sped up or scrubbed. HTTP and WebSocket scene delivery were verified.

The generated replay entry point is `E/watch_replays.py`; its log is
`E/watch_replays.log`. From the repository root, restart it (when port 8089 is free)
with `PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl .conda/bin/python
output/simulation/soft_deadline_preview_20261130/watch_replays.py`. No further
experiment campaigns were run after the stop request.

Baseline focused tests: 26 passed. Final focused tests before the last diagnostic
metadata additions: 37 passed. Relevant regressions on the final code: **81 passed**
(24.573 s). Changed-file Ruff lint and diff whitespace checks had passed.
`checks.json`, `stop_status.json`, `focused_tests.log`, `regression.log` and the
partial `full_suite.log` preserve the exact state. Previous baseline selection
failures and Shadow gate differences remain documented in the preceding reports;
this interrupted run is not a fresh complete-suite/gate result.

The six requested categories use these existing IDs/scales:

| Category | Dataset ID | Scale | Result with MPC ON |
| --- | --- | ---: | --- |
| Mug | core_mug_a3cd44bbd3ba5b019a4cbf5d3b79df06 | 0.14 | Left full; contact loss during carry, then completed cleanup |
| Bottle | core_bottle_15787789482f045d8add95bf56d3d2fa | 0.16 | Right full; native MPC timeout |
| Box | ddg_gd_box_poisson_020 | 0.24 | Left full; live collision in above_object |
| Can | ddg_gd_can_poisson_016 | 0.16 | Right full; native MPC timeout |
| Bowl | core_bowl_b65cbede8f483d51f7de4d28691515e1 | 0.24 | No feasible grasp-to-place endpoint; zero candidates evaluated |
| Detergent (spray-bottle substitute) | sem_Detergent_547fa0085800c5c3846564a8a219239b | 0.22 | Left full; contact loss, then completed cleanup |

The selectable catalog has no spray bottle. No assets, scales or rankings were
altered to hide failures. All initial six scenes use seed 4, XY (0.45, −0.45), yaw
0 and catalog support orientations; exact RPY/settled matrices are in the case audit.

Additional recorded cases: mug UOP P01 requests **86.331435°** reorientation, but
release preparation rejects a left_thumb_DP/table collision (10.8065 mm penetration);
no execution followed. The bottle P02 target rotates only 0.208583° and is explicitly
not counted as a substantive reorientation. Matched mug OFF selects the same left
`c0235` candidate, retains contact through carry, completes release/retreat and
returns within 0.000360 rad; pre-release tilt is 1.520°. A single additional mug
scene at XY (0.45, −0.65), unchanged scale/seed, automatically selects right `c0236`
but also reaches native MPC timeout. All attempted cases remain in the audit.

Exact per-case targets, candidates and artifact paths:

| Case | Selected candidate | Target XY m | Placement candidate | Artifact under E/interactive |
| --- | --- | --- | --- | --- |
| Mug | left:right_full:c0235 | 0.487744746, -0.443824193 | P00 | attempt_0001/placement/target_0002 |
| Bottle | right:right_full:c0272 | 0.469786791, -0.450471895 | P02 | attempt_0003/placement/target_0003 |
| Box | left:right_full:c0225 | 0.470342441, -0.449735023 | P00 | attempt_0005/placement/target_0002 |
| Can | right:right_full:c0272 | 0.469928780, -0.449432663 | P00 | attempt_0007/placement/target_0002 |
| Bowl | none | 0.469905342, -0.450020126 | P00 | attempt_0009/placement/target_0002 |
| Detergent | left:right_full:c0235 | 0.464479692, -0.450494517 | P00 | attempt_0011/placement/target_0002 |
| Mug reorientation | left:right_full:c0235 | 0.487744746, -0.443824193 | P01 | attempt_0013/placement/target_0003 |
| Mug OFF | left:right_full:c0235 | 0.487744746, -0.443824193 | P00 | attempt_0015/placement/target_0002 |
| Mug alternate location | right:right_full:c0236 | 0.487744746, -0.643824193 | P00 | attempt_0017/placement/target_0002 |

`demo_ui.py`, `demo_extras.py` and `demo_alternate.py` record the actual existing-UI
actions. `demo_cases.json` retains pre-reset outcomes; `demo_metrics.json` contains
scene poses, target transforms, per-phase contact retention, selected modes, force
and solver statistics, observed rotation and return errors. UI runs are realtime
functional evidence, not controlled timing benchmarks. Their contact logs do not
retain table-force magnitudes; no such measurements are fabricated.

For the contact-loss mug, Stage 3/4 normal-force means are 3.591/0.835 N and RMS
errors from 15 N are 12.822/14.208 N. Detergent means are 10.994/0.411 N, RMS errors
6.882/14.609 N. Neither is successful placement. Their measured cleanup returns
after the subsequent hold are 0.000777/0.000760 rad. Pre-release tilt is
0.172°/0.810°; these low tilts do not undo the recorded carry contact loss.

The known right-full mug plan was freshly replayed ON and OFF in separate empty
`reference_mug_on` / `reference_mug_off` directories, serially without a viewer or
regression workload, using OMP_NUM_THREADS=1. Both preserve carry/placement contacts
and complete checked release/retreat. Measured return error is 0.006049 / 0.005764 rad
(unchanged 0.01 rad tolerance). The selected saved candidate is
`right:right_full:c0275`; this is the explicitly requested reference replay, not a
new automatic-selection result.

| Settle physics metric | MPC ON | MPC OFF |
| --- | ---: | ---: |
| Mean normal force N | 15.052 | 22.877 |
| RMS force error from 15 N | 0.074 | 7.878 |
| Mean downward hand force N | 1.674 | 4.580 |
| Peak table force N | 2.893 | 6.138 |
| Final support N | 2.863 | 5.368 |
| Pre-release tilt degrees | 8.267 | 4.111 |

These table/force/tilt values come from 250 Hz simulation truth, never fed back to
MPC. ON Stage 3/4 control-sample normal-force means are 14.8916/15.2047 N, RMS errors
0.1613/0.3367 N. Stage 4 solve p50/p95/max is 55.65/138.52/141.62 ms, with 5/54
over 100 ms; Stage 3 has 0/102 misses. MuJoCo's synchronous solves do not validate
hardware soft deadlines. See `metrics.json`, `reference_metrics.log`,
`reference_commands.json`, and the original replay physics/truth/episode records.

Exact validation/replay commands are retained in `checks.json`,
`reference_commands.json` and the generated harnesses. Key reproduction:

```bash
export PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl
E=output/simulation/soft_deadline_preview_20261130
.conda/bin/python -m unittest test_dual_mpc_soft_deadline test_dual_mpc_scheduled test_dual_mpc_integration test_shared_executor test_mpc_retreat test_placement_execution test_timed_trajectory test_mpc_tactile_compatibility -v
.conda/bin/python "$E/mock_acceptance.py"
R=output/simulation/transition_placement_20261130_right_on_v1/session/attempt_0001/placement/target_0002/simulation_plan.json
OMP_NUM_THREADS=1 .conda/bin/python output/simulation/transition_placement_validation_20261130/replay.py "$R" "$E/reference_NEW" --mpc
# Omit --mpc and use another fresh directory for the matched OFF replay.
# The following full-suite invocation was interrupted at the operator's request:
.conda/bin/python -m unittest discover -s tests -v
```

Remaining limitations are the incomplete final validation, unsuccessful automatic
MPC demonstrations, rejected substantive reorientation, existing left collision/
contact loss, residual placement tilt, and unmeasured real worker/hardware latency.
No claim of robust multi-object placement or real-robot readiness is made.
