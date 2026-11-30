# Measured-start alignment for timed hardware placement

A saved placement run aborted before its first publication because the trajectory and
numerical command guard started from different joint vectors. The trajectory used the
reviewed snapshot; `BaselineStream` correctly initialized from fresh feedback. A small
snapshot/feedback difference was therefore included in a single 10 ms command step.

In `approach_retry_20261129_203457`, target 0072, the first rejected joint was
`left_pinky_DIP` (index 27): a 0.000222612 rad command step over 0.010043311 s implied
2.206965525 rad/s², above the existing 0.8 rad/s² limit. No command frames were published.
The executor did not record that precise initial feedback vector. The separately saved
`before_execute/robot_state.json` contains a 0.000239004 rad difference on the same joint
and reproduces the same failure mechanism; it is not the exact executor-start sample.

## Changed behavior

Timed streams still apply the original preview-start tolerance checks first: 0.01 rad
for arm joints and 0.02 rad for fingers. They record both fresh and reviewed positions,
with signed differences. An exact match uses the existing playback immediately.

For a mismatch within those existing tolerances, hardware placement compiles a validator
from the packet-bound robot snapshot and saved object cloud before starting the stream
clock. The original target supplies the table geometry and source object pose. Changed,
missing or ambiguous bound model/cloud files are rejected. The complete synchronized
joint-linear startup connector is checked with the original Pregrasp collision policy,
including both measured and reviewed passive-side geometry.

An accepted connector plays as a transient `start_alignment` phase (frame index -1).
Its shared quintic time law obeys the intersection of project and observed numerical
limits and includes a final stationary tick. The guard starts from real feedback and
is retained through the handoff to the original first stage. It is never reseeded with
fictional feedback, and acceleration checks are never bypassed or relaxed. The reviewed
packet, waypoints, endpoints and their durations are unchanged. Completed-stage counts
continue to count only the original reviewed stages.

A failed connector, stale feedback, cancellation, invalid command, or excessive start
drift stops the combined stream. The common publisher cannot publish a partial paired
frame following a validation failure. A timed stream with mismatched starts and no
explicit collision validator fails with a start-alignment diagnostic; it cannot silently
invent an unchecked connection. The hardware placement executor supplies the validator;
legacy schema-1 streams retain their original behavior.

Logs now include `start_bound`, `start_alignment_checked`, `start_alignment_started`,
and `start_alignment_completed`. A rejected command also records the previous command,
requested command and actual feedback. Execution-state snapshots include their stage index;
the preview holds its original object pose during startup alignment (index -1), rather
than treating it as the final reviewed stage. Collision-scene construction occurs before the
publication clock; the saved-case measurements below are not hardware timing guarantees.

## Offline evidence

[Replay summary](../output/start_alignment_replay_20261129_225122/summary.json) and
[source/input manifest](../output/start_alignment_replay_20261129_225122/manifest.json).

The saved pre-execution feedback was tested against the original preshape-first packet
and the new default-approach packet. Both reproduced a first-step acceleration of about
2.37 rad/s² without alignment. Both completed all 12 reviewed stages with alignment,
using jittered tick intervals and ideal feedback following emitted commands. Every
original-stage command was compared with the original packet sampler; packets remained
unchanged as JSON structures. This checks command transport, not physical tracking.

- Alignment duration: 0.06 s; six emitted alignment frames under the tested jitter.
- Maximum alignment joint acceleration: 0.481783 rad/s².
- Scene setup: 0.119–0.319 s, before the stream clock starts.
- Start validation: about 0.0017–0.0021 s.
- Historical/current complete streams: 3,534 / 3,654 frames, respectively.
- No ROS publisher, actual sensor capture, hardware motion or physics stepping was used.

Focused regressions cover left, right and paired starts, both drift signs, arm and finger
offsets, exact-start compatibility, unchanged original samples, start drift rejection,
missing/rejecting validators, stale feedback, stalls, unsafe commands and cancellation.
The real shared publishing loop is exercised with in-process fake hardware owners,
including zero published frames when the startup connector is rejected.

Live endpoint-selection latency and the separately reported viewer interpolation-range
error are outside this change.

## Validation results

- Focused start/timing/stream/publisher regressions: 32 passed.
- Full suite: 842 tests in 69.205 s; 739 passed, 101 skipped, 2 failures.
  One is the previously reproduced calibrated-model endpoint fixture failure. The other
  launcher test requires a free port 8089; the user's read-only preview was preserved.
  That test passes with only its port-availability probe mocked. Web tests requiring
  that port were skipped by their existing occupancy checks.
- Ruff, compilation, changed-file formatting and diff checks passed.
- The maintained quick gate stopped at Shadow's existing expected-inventory mismatch.
  All 100 fresh classifications exactly match the retained unmodified-HEAD run:
  68 success, 4 failure, 21 invalid, 7 degraded and no execution errors. The remaining
  hands were not reached, and no baseline was modified.

[Validation records](../output/start_alignment_replay_20261129_225122/validation/validation.json).
