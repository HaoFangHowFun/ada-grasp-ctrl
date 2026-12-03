"""Index actual validation traces and conservatively label physical placement offline."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation

from ada_grasp_ctrl.paths import resolve_from_root
from ada_grasp_ctrl.pipeline.validation_replay import load_trace

THRESHOLDS = dict(
    position_error_m=0.03,
    orientation_error_rad=float(np.deg2rad(15)),
    stability_interval_s=0.5,
    stability_translation_m=0.005,
    stability_rotation_rad=float(np.deg2rad(3)),
    support_gap_m=0.003,
    minimum_transport_m=0.03,
    minimum_lift_m=0.03,
)


def physical_label(rows: list, metadata: dict, report: dict) -> dict:
    """Require pose, table support, stability and actual acquisition/transport evidence."""
    result = dict(value=None, thresholds=THRESHOLDS, symmetry="full_orientation_no_symmetry_assumed", evidence={})
    if not rows or not metadata.get("target") or not metadata.get("initial_object_pose"):
        result["reason"] = "insufficient_pose_metadata"
        return result
    if report.get("physical_grasp_acquisition") is None:
        result["reason"] = "insufficient_acquisition_evidence"
        return result
    released = [
        event
        for event in report.get("phase_events", [])
        if event["phase"] == "release_2" and event.get("arrival_reached")
    ]
    if not released:
        result["reason"] = "release_completion_not_observed"
        return result
    # The release-completed snapshot can precede a failed Retreat. Stability
    # requires a recorded interval after release completion, regardless of motion result.
    tail = [r for r in rows if r["time_s"] >= released[-1]["end_s"]]
    if len(tail) < 2 or tail[-1]["time_s"] - tail[0]["time_s"] < THRESHOLDS["stability_interval_s"]:
        result["reason"] = "insufficient_post_release_interval"
        return result
    end = tail[-1]["time_s"]
    tail = [r for r in tail if r["time_s"] >= end - THRESHOLDS["stability_interval_s"]]
    initial = np.asarray(metadata["initial_object_pose"])
    target = np.asarray(metadata["target"]["Delta_T"]) @ initial
    poses = np.asarray([r["object_pose"] for r in tail])
    all_poses = np.asarray([r["object_pose"] for r in rows])
    final = poses[-1]
    evidence = result["evidence"]
    evidence.update(
        position_error_m=float(np.linalg.norm(final[:3, 3] - target[:3, 3])),
        orientation_error_rad=float(Rotation.from_matrix(final[:3, :3] @ target[:3, :3].T).magnitude()),
        stability_translation_m=float(np.max(np.linalg.norm(poses[:, :3, 3] - final[:3, 3], axis=1))),
        stability_rotation_rad=float(max(Rotation.from_matrix(p[:3, :3] @ final[:3, :3].T).magnitude() for p in poses)),
        maximum_transport_m=float(np.max(np.linalg.norm(all_poses[:, :3, 3] - initial[:3, 3], axis=1))),
        maximum_lift_m=float(np.max(all_poses[:, 2, 3] - initial[2, 3])),
        acquisition_contact_evidence=report.get("physical_grasp_acquisition"),
    )
    plane = np.asarray(metadata["target"]["table_plane_world"])
    obj = metadata["object"]
    mesh = trimesh.load(resolve_from_root(obj["mesh"]), process=False)
    vertices = np.asarray(mesh.vertices) * obj.get("scale", 1.0)
    evidence["support_gap_m"] = float(np.min((vertices @ final[:3, :3].T + final[:3, 3]) @ plane[:3] + plane[3]))
    from ada_grasp_ctrl.pipeline.simulation_scene import table_frame

    center, rotation, half_extents = table_frame(dict(normal_xyz=plane[:3], d=plane[3]), metadata["target"]["table"])
    support_vertices = (vertices @ final[:3, :3].T + final[:3, 3] - center) @ rotation
    evidence["inside_table_footprint"] = bool(np.all(np.abs(support_vertices[:, :2]) <= half_extents))
    evidence["interval_s"] = float(tail[-1]["time_s"] - tail[0]["time_s"])
    within = all(
        evidence[k] <= THRESHOLDS[k]
        for k in ("position_error_m", "orientation_error_rad", "stability_translation_m", "stability_rotation_rad")
    )
    within &= abs(evidence["support_gap_m"]) <= THRESHOLDS["support_gap_m"]
    moved = (
        evidence["maximum_transport_m"] >= THRESHOLDS["minimum_transport_m"]
        and evidence["maximum_lift_m"] >= THRESHOLDS["minimum_lift_m"]
    )
    result["value"] = bool(
        within and moved and evidence["inside_table_footprint"] and evidence["acquisition_contact_evidence"] is True
    )
    result["reason"] = "conservative_offline_pose_support_stability_and_transport"
    return result


def index_runs(runs: list[tuple[str, Path]], output: Path) -> dict:
    """Keep failures and planning-only cases accessible; never infer success from completion."""
    output.parent.mkdir(parents=True, exist_ok=True)
    cases = []
    for revision, root in runs:
        for directory in sorted(
            {p.parent for name in ("result.json", "execution_report.json") for p in root.glob("*/" + name)}
        ):

            def read(name: str) -> dict:
                path = directory / name
                return json.loads(path.read_text()) if path.exists() else {}

            report = read("execution_report.json")
            result = read("result.json")
            metadata = read("replay_metadata.json")
            plan = read("simulation_plan.json") or read("release_boundary.json").get("plan", {})
            if not metadata:
                scene_path = next(
                    (Path(p) for p in plan.get("references", {}) if Path(p).name == "scene_config.yaml"), None
                )
                if scene_path is not None and scene_path.exists():
                    config = yaml.safe_load(scene_path.read_text())
                    metadata = dict(object=config["object"], target=plan.get("target"))
            trace = directory / "replay.jsonl.gz"
            if trace.exists():
                rows = load_trace(trace)
            elif (directory / "physics.jsonl").exists():
                rows = load_trace(directory / "physics.jsonl")
                # Include the true terminal failure frame; a physics tick can fail
                # before its normal trace row is written.
                failure = read("collision_failure.json")
                if failure and (not rows or failure["time_s"] >= rows[-1]["time_s"]):
                    rows.append(failure)
                trace = output.parent / "legacy_traces" / f"{revision}_{directory.name}.jsonl.gz"
                trace.parent.mkdir(exist_ok=True)
                with gzip.open(trace, "wt") as stream:
                    last = -float("inf")
                    for i, row in enumerate(rows):
                        if row["time_s"] - last >= 1 / 30 or i == len(rows) - 1:
                            kept = {k: row[k] for k in ("time_s", "phase", "q56", "object_pose")}
                            kept.update(forces=None, contacts=row.get("contacts", []))
                            stream.write(json.dumps(kept, separators=(",", ":")) + "\n")
                            last = row["time_s"]
                rows = load_trace(trace)
            else:
                rows = []
            if rows and "initial_object_pose" not in metadata:
                metadata["initial_object_pose"] = plan.get("source_object_pose", rows[0]["object_pose"])
            label = (
                physical_label(rows, metadata, report)
                if metadata.get("object")
                else dict(value=None, reason="missing_asset_metadata")
            )
            cases.append(
                dict(
                    id=f"{revision}/{directory.name}",
                    revision=revision,
                    active_arms=report.get("active_arms", result.get("active_arms", [])),
                    status=report.get("status", result.get("status", "unknown")),
                    motion_completed=(
                        None if report.get("full_pipeline_replay") is False else report.get("pipeline_completed", False)
                    ),
                    replay_scope="retreat_only" if report.get("full_pipeline_replay") is False else "full_pipeline",
                    retreat_completed=(
                        report.get("pipeline_completed", False) if report.get("full_pipeline_replay") is False else None
                    ),
                    physical_placement_success=label["value"],
                    physical_evaluation=label,
                    failure_phase=report.get("failed_phase", result.get("failed_phase")),
                    object=metadata.get("object"),
                    trace=str(trace.resolve()) if rows and metadata.get("object") else None,
                    frames=len(rows),
                    source=str(directory.resolve()),
                )
            )
    result = dict(schema_version=1, thresholds=THRESHOLDS, cases=cases)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, help="revision=directory containing per-case results")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = index_runs([(value.split("=", 1)[0], Path(value.split("=", 1)[1])) for value in args.run], args.output)
    print(f"Indexed {len(result['cases'])} cases")


if __name__ == "__main__":
    main()
