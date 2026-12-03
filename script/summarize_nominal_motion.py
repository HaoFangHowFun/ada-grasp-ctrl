"""Summarize every fixed scene, retaining missing data and physical outcome uncertainty."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median


def read(path: Path, default: object = None) -> object:
    """Read optional evidence without inventing absent measurements."""
    return json.loads(path.read_text()) if path.exists() else default


def search_reports(value: object) -> list[dict]:
    """Extract nested search diagnostics without treating contact arrays as searches."""
    if isinstance(value, dict):
        own = [value] if value.get("method") == "rrt_connect" else []
        return own + [report for item in value.values() for report in search_reports(item)]
    if isinstance(value, list):
        return [report for item in value for report in search_reports(item)]
    return []


def scene_report(row: dict, directory: Path, baseline: bool, runtime: Path | None = None) -> dict:
    """Keep planning, motion, cleanup and physical results distinct."""
    result = read(directory / "result.json", {})
    execution = read(directory / "execution_report.json", {})
    if runtime is not None and (runtime / "result.json").exists():
        result.update(read(runtime / "result.json"))
        execution = read(runtime / "execution_report.json", {})
    plan = read(directory / "simulation_plan.json", {})
    selection = read(directory / "placement_selection_report.json", {})
    attempts = read(directory / "planning_attempts.json", {}).get("attempts", [])
    reports = plan.get("planning_reports", [])
    endpoint = [r for r in reports if r.get("segment") == "pregrasp_endpoint"]
    endpoint.extend(a.get("reason", {}).get("pregrasp_endpoint") for a in attempts if isinstance(a.get("reason"), dict))
    endpoint = [r for r in endpoint if r]
    status = result.get("status", "missing_result")
    failure = execution.get("error", result.get("error", result.get("reason")))
    phase = execution.get("failed_phase")
    if phase is None and status == "motion_failed":
        phase = (
            "retreat_planning"
            if str(failure).startswith("retreat:")
            else (execution.get("phase_events", [{}])[-1].get("phase", "unknown_execution"))
        )
    if status == "scene_setup_failed":
        phase = "scene_initialization"
    elif status == "planning_failed":
        phase = attempts[-1]["stage"] if attempts else "candidate_endpoint_selection"
        failure = attempts[-1]["reason"] if attempts else selection.get("rejection_counts", "no_feasible_candidate")
    elif status in ("validation_error", "validation_wall_budget_exhausted", "missing_result"):
        phase = status
    collision = execution.get("collision_failure")
    collided = bool(
        collision
        or execution.get("error", "").startswith(("live_collision", "live_separation", "live_object_collision"))
    )
    retreat = execution.get("runtime_retreat", {})
    retreat_attempted = bool(retreat or str(phase).startswith("retreat"))
    phase_times = defaultdict(float)
    for report in reports:
        if "wall_s" in report:
            phase_times[report.get("segment", "unknown")] += report["wall_s"]
    if execution.get("runtime_release"):
        release_s = execution["runtime_release"].get("planning", {}).get("planning_s")
        if release_s is not None:
            phase_times["runtime_release"] = release_s
    if retreat:
        retreat_s = retreat.get("planning", {}).get("timing_s", {}).get("planning")
        if retreat_s is not None:
            phase_times["runtime_retreat"] = retreat_s
        elif "elapsed_s" in retreat.get("planning", {}):
            phase_times["runtime_retreat_failed_boundary_total"] = retreat["planning"]["elapsed_s"]
    source_passed = any(
        a["stage"]
        in ("grasp", "squeeze", "lift", "reorient", "transport", "place", "settle", "carry", "through_settle")
        for a in attempts
    )
    timing = selection.get("planning_timing_s", {}).get("total", result.get("planning_s"))
    failed_attempt_time = defaultdict(float)
    for attempt in attempts:
        if attempt["status"] != "success":
            failed_attempt_time[attempt["stage"]] += attempt.get("elapsed_s", 0)
    searches = search_reports(reports) + search_reports([a.get("reason") for a in attempts])
    searches += search_reports(retreat.get("planning"))
    retained = execution.get("object_retention")
    acquired = execution.get("physical_grasp_acquisition")
    orientation_error = result.get("final_object_orientation_error_rad")
    actual_pose = result.get("final_object_pose")
    desired_pose = plan.get("target_object_pose")
    if baseline and desired_pose is None:
        # Legacy single-arm plans omit this pose. Only reuse the same hashed target.
        peer = read(directory.parent.parent / "final" / row["id"] / "simulation_plan.json", {})
        if peer.get("target_sha256") and peer.get("target_sha256") == plan.get("target_sha256"):
            desired_pose = peer.get("target_object_pose")
    if orientation_error is None and actual_pose is not None and desired_pose is not None:
        trace = sum(desired_pose[k][i] * actual_pose[k][i] for k in range(3) for i in range(3))
        orientation_error = math.acos(max(-1.0, min(1.0, (trace - 1) / 2)))
    return dict(
        scene_id=row["id"],
        category=row["category"],
        active_arms=row["active_arms"],
        evidence=str(directory),
        runtime_evidence=str(runtime) if runtime is not None and (runtime / "result.json").exists() else None,
        status=status,
        failure_phase=phase,
        failure_reason=failure,
        candidate_id=plan.get("candidate_id"),
        endpoint_search_success=None if baseline else bool(endpoint or source_passed),
        approach_planning_success=bool(plan or source_passed),
        planning_success=bool(result.get("planning_success")),
        retreat_attempted=retreat_attempted,
        retreat_planning_success=bool(retreat.get("stage")),
        full_motion_completed=bool(result.get("pipeline_completed")) and not collided,
        cleanup_completed=bool(result.get("cleanup_completed")),
        unexpected_collision=collided,
        unexplained_termination=bool(
            status == "motion_failed" and (not failure or phase == "unknown_execution" or (collided and not collision))
        ),
        collision_detail_missing=bool(collided and not collision),
        collision_failure=collision,
        planning_s=timing,
        planning_time_by_phase_s=dict(phase_times),
        failed_attempt_total_time_by_terminal_phase_s=dict(failed_attempt_time),
        rrt_search_dimensions=[r["search_dimension"] for r in searches if "search_dimension" in r],
        recorded_rrt_collision_queries=sum(r.get("collision_queries", 0) for r in searches),
        recorded_rrt_status_counts=dict(Counter(r.get("status", "unknown") for r in searches)),
        successful_plan_collision_queries=sum(r.get("collision_queries", 0) for r in reports),
        avoided_duplicate_place_searches=sum(len(a.get("skipped_place_seed_indices", [])) for a in attempts),
        exact_approach_cache_hits=sum(bool(r.get("cache_hit")) for r in reports),
        endpoint_offsets_checked_without_path_search=sum(len(r.get("attempts", [])) for r in endpoint),
        physical_grasp_acquisition=execution.get("physical_grasp_acquisition"),
        object_retention=execution.get("object_retention"),
        object_drop_evidence=(not retained) if acquired and retained is not None else None,
        physical_placement_success=execution.get("physical_placement_success"),
        final_object_pose_error_m=result.get("final_object_pose_error_m"),
        final_object_orientation_error_rad=orientation_error,
        physical_metric_limit=(
            "Acquisition/retention/drop are contact-presence evidence; no new physical placement success threshold."
        ),
        attempt_failure_phases=dict(Counter(a["stage"] for a in attempts if a["status"] != "success")),
    )


def aggregate(rows: list[dict]) -> dict:
    """Report denominators explicitly, including every setup and planning failure."""

    def rate(key: str, eligible: list[dict] | None = None) -> dict:
        values = [r[key] for r in (rows if eligible is None else eligible) if r[key] is not None]
        return dict(
            successes=sum(bool(v) for v in values),
            evaluated=len(values),
            rate=sum(bool(v) for v in values) / len(values) if values else None,
        )

    times = [r["planning_s"] for r in rows if r["planning_s"] is not None]
    errors = [r["final_object_pose_error_m"] for r in rows if r["final_object_pose_error_m"] is not None]
    angles = [
        r["final_object_orientation_error_rad"] for r in rows if r["final_object_orientation_error_rad"] is not None
    ]
    phases = defaultdict(list)
    failed_times = defaultdict(float)
    for row in rows:
        for phase, duration in row["planning_time_by_phase_s"].items():
            phases[phase].append(duration)
        for phase, duration in row["failed_attempt_total_time_by_terminal_phase_s"].items():
            failed_times[phase] += duration
    return dict(
        scenes=len(rows),
        status_counts=dict(Counter(r["status"] for r in rows)),
        endpoint_search=rate("endpoint_search_success"),
        approach_planning=rate("approach_planning_success"),
        complete_preexecution_planning=rate("planning_success"),
        retreat_planning=rate("retreat_planning_success", [r for r in rows if r["retreat_attempted"]]),
        full_motion_completion=rate("full_motion_completed"),
        cleanup_completion=rate("cleanup_completed"),
        unexpected_collision=rate("unexpected_collision"),
        unexplained_termination_count=sum(r["unexplained_termination"] for r in rows),
        missing_collision_detail_count=sum(r["collision_detail_missing"] for r in rows),
        planning_time_s=dict(
            evaluated=len(times), mean=mean(times) if times else None, median=median(times) if times else None
        ),
        planning_time_by_phase_s={p: dict(evaluated=len(v), mean=mean(v), median=median(v)) for p, v in phases.items()},
        failed_attempt_total_time_by_terminal_phase_s=dict(failed_times),
        timing_scope=(
            "Phase times cover saved successful prefixes; failed-attempt totals include their preceding phases."
        ),
        failure_phase_distribution=dict(Counter(r["failure_phase"] for r in rows if r["failure_phase"])),
        rrt_search_dimensions=dict(Counter(d for r in rows for d in r["rrt_search_dimensions"])),
        recorded_rrt_collision_queries=sum(r["recorded_rrt_collision_queries"] for r in rows),
        successful_plan_collision_queries=sum(r["successful_plan_collision_queries"] for r in rows),
        avoided_duplicate_place_searches=sum(r["avoided_duplicate_place_searches"] for r in rows),
        endpoint_offsets_checked_without_path_search=sum(
            r["endpoint_offsets_checked_without_path_search"] for r in rows
        ),
        physical_grasp_acquisition=rate("physical_grasp_acquisition"),
        object_retention=rate("object_retention"),
        physical_placement_success=rate("physical_placement_success"),
        object_drop_evidence=rate("object_drop_evidence"),
        final_object_position_error_m=dict(
            evaluated=len(errors), mean=mean(errors) if errors else None, median=median(errors) if errors else None
        ),
        final_object_orientation_error_rad=dict(
            evaluated=len(angles), mean=mean(angles) if angles else None, median=median(angles) if angles else None
        ),
    )


def main() -> None:
    """Combine serial and isolated baseline scenes; never count exploratory runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--runtime-results", type=Path, help="Explicit optional execution replay directory")
    args = parser.parse_args()
    manifest = read(args.manifest)
    result = dict(schema_version=1, manifest=str(args.manifest), baseline={}, final={})
    for run in ("baseline", "final"):
        rows = []
        for row in manifest["scenes"]:
            path = args.evidence / run / row["id"]
            parallel = args.evidence / "baseline_parallel" / row["id"]
            if run == "baseline" and (parallel / "result.json").exists():
                path = parallel
            runtime = args.runtime_results / row["id"] if run == "final" and args.runtime_results else None
            rows.append(scene_report(row, path, run == "baseline", runtime))
        result[run] = dict(
            scenes=rows,
            aggregate=aggregate(rows),
            single_arm=aggregate([r for r in rows if len(r["active_arms"]) == 1]),
            bimanual=aggregate([r for r in rows if len(r["active_arms"]) == 2]),
        )
    (args.evidence / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for run in ("baseline", "final"):
        print(run, json.dumps(result[run]["aggregate"], allow_nan=False))


if __name__ == "__main__":
    main()
