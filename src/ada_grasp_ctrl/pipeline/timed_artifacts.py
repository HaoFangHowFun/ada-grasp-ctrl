"""Adapt existing grasp and nominal placement plans to the shared timed packet."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

from ada_grasp_ctrl.experiments.right_ros_contract import side_names, kinematic_contract
from ada_grasp_ctrl.grasp_selection.adapters.dexlearn import read_json, file_hash
from ada_grasp_ctrl.grasp_selection.cli import write_json
from ada_grasp_ctrl.grasp_selection.contracts import plan_from_candidate, candidate_from_schema1
from ada_grasp_ctrl.ros_execution.trajectory import model_limits, retime
from ada_grasp_ctrl.ros_execution.shared_packet import KIND, validate_shared_packet
from ada_grasp_ctrl.ros_execution.shared_hardware import KIND as HARDWARE_KIND, validate_hardware_packet
from .shared_timing import build_stage_schedule
from .paired_artifacts import named_state, paired_schedule
from .dual_artifacts import single_endpoints


def timed_packet(
    source: dict,
    grasp: dict,
    snapshot: dict,
    description: str,
    *,
    environment: str,
    speed_scale: float = 1.0,
    nominal: dict | None = None,
) -> dict:
    """Project original paths and model limits without authorizing any publication."""
    limits = model_limits(description)
    task = "placement" if nominal is not None else "grasp"
    schedule = retime(
        source, {s: snapshot[s]["positions_rad"] for s in snapshot}, limits, task=task, speed_scale=speed_scale
    )
    identity = {k: deepcopy(grasp[k]) for k in ("schema_version", "candidate_id", "mode", "active_arms", "provenance")}
    identity["available_arms"] = grasp.get("available_arms", grasp["active_arms"]).copy()
    packet = dict(
        schema_version=2,
        kind=HARDWARE_KIND if environment == "hardware" else KIND,
        environment=environment,
        hardware_ready=False,
        plan_identity=identity,
        schedule=schedule,
        snapshot=deepcopy(snapshot),
        model_limits=limits,
        trajectory_source=deepcopy(source),
        scene_kinematics={s: kinematic_contract(description, s) for s in ("left", "right")},
    )
    if nominal is not None:
        packet["nominal_plan"] = deepcopy(nominal)
    return packet


def selection_sources(
    robot: object, state_path: Path, object_root: Path, candidates_path: Path, selection_path: Path
) -> list[Path]:
    """Return the captured geometry and provenance shared by manipulation review and executable export."""
    paths = [
        state_path,
        candidates_path,
        selection_path,
        object_root / "object.json",
        object_root / "object.npz",
        robot.urdf_path,
        robot.directory / "manifest.json",
    ]
    info = read_json(object_root / "object.json")
    if "plane_path" in info:
        paths.append(Path(info["plane_path"]))
    if "path" in info.get("extrinsics", {}):
        paths.append(Path(info["extrinsics"]["path"]))
    for row in read_json(candidates_path)["candidates"]:
        if "predictions" in row["provenance"]:
            paths.append(Path(row["provenance"]["predictions"]))
    return paths


def export_timed_selection(
    robot: object,
    sim: object,
    selection: dict,
    state_path: Path,
    object_root: Path,
    config: dict,
    output: Path,
    candidates_path: Path,
    *,
    nominal: dict | None = None,
    reviewed_sources: dict[str, str] | None = None,
) -> Path:
    """Reuse incumbent endpoints or winner-only nominal planning; bind all review sources."""
    selected = selection["selected"]
    state = read_json(state_path)
    candidate = selected["candidate"]
    mode = candidate.get("mode", candidate.get("execution_mode", selected["selected_side"] + "_full"))
    grasp = plan_from_candidate(candidate_from_schema1(candidate, mode=mode), available_arms=selection["enabled_arms"])
    checks = None
    if nominal is not None:
        source = nominal["schedule"]
    elif selected["required_arms"] == ["left", "right"]:
        source, checks = paired_schedule(robot, sim, selection, state_path, object_root, config)
    else:
        current, _, _, _, _, _, phases, frames = single_endpoints(
            robot, sim, selection, state_path, object_root, config
        )
        side = selected["selected_side"]
        names = sum(side_names(side), ())
        source = build_stage_schedule(
            grasp,
            named_state(current),
            {p: {side: dict(zip(names, q))} for p, q in zip(phases, frames[1:])},
            hold_s=config["hold_s"],
        )
    packet = timed_packet(
        source,
        grasp,
        state["sides"],
        robot.urdf_path.read_text(),
        environment=state["environment"],
        speed_scale=config.get("speed_scale", 1.0),
        nominal=nominal,
    )
    output.mkdir(parents=True, exist_ok=False)
    plan_path = output / "motion_plan.json"
    bound = dict(plan=grasp, **{k: packet[k] for k in ("schedule", "trajectory_source", "model_limits")})
    if nominal is not None:
        bound["nominal_plan"] = nominal
    write_json(plan_path, bound)
    paths = [
        plan_path,
        *selection_sources(robot, state_path, object_root, candidates_path, output.parent / "selection.json"),
    ]
    if checks is not None:
        write_json(output / "path_checks.json", checks)
        paths.append(output / "path_checks.json")
    references = {str(p): file_hash(p) for p in paths}
    if reviewed_sources:
        for name, expected in reviewed_sources.items():
            observed = references[name] if name in references else file_hash(Path(name))
            if observed != expected:
                raise ValueError("Manipulation source changed during refresh; recapture and replan")
            references[name] = observed
    packet.update(
        source=dict(plan_path=str(plan_path), references=references),
        source_schedule_sha256=hashlib.sha256(json.dumps(bound, sort_keys=True, allow_nan=False).encode()).hexdigest(),
        operator_review_required=True,
    )
    validator = validate_hardware_packet if state["environment"] == "hardware" else validate_shared_packet
    validator(packet)
    path = output / "targets.json"
    write_json(path, packet)
    return path
