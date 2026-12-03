"""Thread-local planning telemetry; readers never inspect mutable solver state."""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import threading
import time
from typing import Iterator


_observer = ContextVar("planning_observer", default=None)


def report_progress(**fields: object) -> None:
    """Publish optional diagnostics without changing selection or solver policy."""
    observer = _observer.get()
    if observer is not None:
        observer.update(fields)


@contextmanager
def observe_planning(observer: "PlanningProgress") -> Iterator[None]:
    """Bind telemetry to this worker only, restoring it even on cancellation."""
    token = _observer.set(observer)
    try:
        yield
    finally:
        _observer.reset(token)


class PlanningProgress:
    """Keep a small locked snapshot for revision-bound UI polling."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.began = self.activity_began = time.monotonic()
        self.fields = dict(phase="waiting", method=None)
        self.candidates = set()

    def update(self, fields: dict) -> None:
        """Merge telemetry, restarting the activity clock at meaningful boundaries."""
        with self.lock:
            boundary = any(
                key in fields and fields[key] != self.fields.get(key)
                for key in ("phase", "method", "candidate_id", "seed_index", "place_seed_index", "offset_mm")
            )
            if boundary:
                self.activity_began = time.monotonic()
                for key in ("waypoint", "waypoints", "budget_s", "method", "cache_hit"):
                    self.fields.pop(key, None)
            if any(key in fields and fields[key] != self.fields.get(key) for key in ("candidate_id", "seed_index")):
                for key in (
                    "seed_index",
                    "place_seed_index",
                    "offset_mm",
                    "pregrasp_goal_q56",
                    "clearance_m",
                    "endpoint_status",
                ):
                    self.fields.pop(key, None)
            self.fields.update(fields)
            if fields.get("candidate_id"):
                self.candidates.add(fields["candidate_id"])

    def snapshot(self) -> dict:
        """Return an independent JSON-ready snapshot with live elapsed times."""
        with self.lock:
            now = time.monotonic()
            return dict(
                schema_version=1,
                **deepcopy(self.fields),
                candidates_seen=len(self.candidates),
                elapsed_s=now - self.began,
                activity_elapsed_s=now - self.activity_began,
            )


def failure_summary(reason: object) -> str:
    """Keep status text short while full structured reasons remain in reports."""
    if isinstance(reason, dict):
        reason = reason.get("reason") or reason.get("failure_reason") or reason.get("status") or str(reason)
    text = str(reason).replace("\n", " ")
    labels = {
        "timeout": "Search time budget exhausted; this does not prove no path exists",
        "default_retreat_exhausted": "No checked approach/pregrasp connection at 0–50 mm backoff",
        "no_continuous_paired_branch": "No continuous collision-checked dual-arm IK branch",
        "invalid_goal": "Approach goal fails collision or joint-limit checks",
        "Paired Cartesian planning deadline": "Cartesian search time budget exhausted",
        "Planning deadline": "Search time budget exhausted",
    }
    return labels.get(text, text)[:220]


def progress_markdown(snapshot: dict) -> str:
    """Describe current work without presenting candidate counts as completion percentages."""
    names = dict(
        waiting="Waiting for the planning worker",
        scene_setup="Preparing robot/object planning scene",
        source_inference="Generating grasp candidates",
        grasp_ik="Checking grasp IK and collisions",
        place_ik="Checking placement IK and collisions",
        hand_preshape="Checking hand preshape",
        approach="Searching approach path",
        pregrasp="Connecting to pregrasp",
        pregrasp_connector="Checking pregrasp connection",
        grasp="Checking grasp motion",
        squeeze="Checking squeeze motion",
        lift="Planning lift",
        reorient="Planning object rotation",
        transport="Planning transport",
        place="Planning placement descent",
        settle="Checking settle pose",
        branch="Preparing grasp-to-place branch",
        retry="Trying another branch",
        complete="Planning complete",
    )
    phase = snapshot.get("phase", "source_inference")
    lines = [f"**Planning: {names.get(phase, phase)}**"]
    if snapshot.get("candidate_id"):
        total = snapshot.get("candidate_total", "?")
        lines.append(f"Candidate `{snapshot['candidate_id']}` · visited {snapshot['candidates_seen']}/{total}")
    branch = []
    for key, label in (("seed_index", "Grasp IK branch"), ("place_seed_index", "Place IK branch")):
        if snapshot.get(key) is not None:
            branch.append(f"{label}: {snapshot[key]}")
    if snapshot.get("offset_mm") is not None:
        branch.append(f"Backoff: {snapshot['offset_mm']} mm")
    if branch:
        lines.append(" · ".join(branch))
    if snapshot.get("active_arms"):
        lines.append(
            f"Active arms: {', '.join(snapshot['active_arms'])} · "
            f"search dimension: {snapshot.get('search_dimension', '?')}"
        )
    if snapshot.get("clearance_m") is not None:
        lines.append(
            f"Pregrasp clearance: {snapshot['clearance_m'] * 1000:.1f} mm · "
            f"endpoint: {snapshot.get('endpoint_status', 'pending')}"
        )
    if snapshot.get("budget_s"):
        lines.append(f"Remaining method budget: {max(0, snapshot['budget_s'] - snapshot['activity_elapsed_s']):.1f} s")
    if snapshot.get("method"):
        method = snapshot["method"]
        budget = f" / {snapshot['budget_s']:.1f} s budget" if snapshot.get("budget_s") else ""
        lines.append(f"{method} · {snapshot['activity_elapsed_s']:.1f} s{budget}")
    else:
        lines.append(f"This step: {snapshot['activity_elapsed_s']:.1f} s")
    if snapshot.get("waypoints"):
        lines.append(f"Cartesian waypoint {snapshot['waypoint']}/{snapshot['waypoints']}")
    lines.append(f"Total elapsed: {snapshot['elapsed_s']:.1f} s")
    if snapshot.get("cache_hit"):
        lines.append("Reusing this evaluation's identical approach result.")
    if snapshot.get("last_failure"):
        lines.append(f"Last retry / fallback: {snapshot['last_failure']}")
    lines.append("Physics paused. Edit target or Reset Scene to cancel.")
    return "\n\n".join(lines)
