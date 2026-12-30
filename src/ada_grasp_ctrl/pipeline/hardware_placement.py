"""Offline adapters for captured geometry and the unchanged endpoint selector.

No function in this module captures sensors, initializes ROS, or dispatches motion.
"""

from copy import copy, deepcopy
from collections.abc import Callable

import mujoco
import numpy as np
import yaml

from ada_grasp_ctrl.paths import resolve_from_root
from ada_grasp_ctrl.placement.feasibility import PlacementGate
from ada_grasp_ctrl.placement.observation import ObjectObservation, collision_scene
from ada_grasp_ctrl.placement.target import TargetGeometry
from ada_grasp_ctrl.robot_environment.kinematics import rigid
from .dual_selection import select_live_hierarchical
from .simulation_scene import DEFAULT_LIBRARY


def prepare_geometry(robot: object, state: dict, points: object, plane: dict, config: dict) -> tuple:
    """Use established table bounds and the exact world observation without new offsets."""
    if state["full_joint_names"] != list(robot.joint_names):
        raise ValueError("Hardware snapshot joint order differs")
    observation = ObjectObservation.from_points(points)
    library = yaml.safe_load(resolve_from_root(DEFAULT_LIBRARY).read_text())
    table = config.get("simulation", {}).get("table", library["table"])
    geometry = TargetGeometry.from_observation(observation, plane, table)
    scene = collision_scene(robot, state["full_positions_rad"], observation, plane, table)
    return observation, geometry, scene


def at_object_pose(scene: object, pose: object) -> object:
    """Share immutable compiled assets, with independent nominal FK/contact buffers."""
    result = copy(scene)
    result.data, result.static_data = mujoco.MjData(scene.model), mujoco.MjData(scene.model)
    mujoco.mj_copyData(result.data, scene.model, scene.data)
    pose = rigid(pose)
    adr = int(scene.model.joint("object_free").qposadr[0])
    result.data.qpos[adr : adr + 3] = pose[:3, 3]
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(pose[:3, :3]).ravel())
    result.data.qpos[adr + 3 : adr + 7] = quat
    mujoco.mj_forward(scene.model, result.data)
    return result


def paired_finger_targets(rows: list[dict], ratio: float) -> list[dict]:
    """Scale both hands' grasp-to-squeeze finger motion before endpoint selection."""
    if isinstance(ratio, bool) or not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("paired_finger_squeeze_ratio must be finite and positive")
    if ratio == 1.0:
        return rows
    adjusted = []
    for row in rows:
        if set(row["required_arms"]) == {"left", "right"}:
            row = deepcopy(row)
            for side in row["required_arms"]:
                targets = row["targets"][side]
                grasp = targets["grasp"]["joint_positions_rad"]
                squeeze = targets["squeeze"]["joint_positions_rad"]
                for name, value in squeeze.items():
                    squeeze[name] = grasp[name] + ratio * (value - grasp[name])
            row["provenance"]["paired_finger_squeeze_ratio"] = ratio
        adjusted.append(row)
    return adjusted


def select_endpoints(
    scene: object,
    observation: ObjectObservation,
    state: dict,
    rows: list[dict],
    target: dict,
    config: dict,
    *,
    native_diagnostics: dict | None = None,
    canceled: Callable[[], bool] = lambda: False,
    branch_gate: Callable[[str, dict], bool] | None = None,
) -> tuple[dict, dict, dict]:
    """Check endpoint hulls, optionally retaining each ranked mode for a full-motion gate."""
    from ada_grasp_ctrl.motion_planning.placement_collision import PlanningScene

    if state["full_joint_names"] != list(scene.robot.joint_names) or not np.array_equal(
        scene.configuration(), state["full_positions_rad"]
    ):
        raise ValueError("Selection scene differs from captured robot snapshot")
    if target["support_geometry"].get("observation_sha256") != observation.sha256:
        raise ValueError("Placement target references a different object observation")
    placed = at_object_pose(scene, rigid(target["Delta_T"]) @ observation.source_pose)
    gate = PlacementGate(scene.robot, placed, target, canceled)

    def endpoint(row: dict, side: str, held: np.ndarray) -> dict:
        if canceled():
            raise InterruptedError("Hardware endpoint selection canceled")
        placed.check_static_contacts(held)  # FaceCoverage uses the current held finger FK.
        try:
            result = gate(row, side, held)
        except RuntimeError:
            if canceled():
                raise InterruptedError("Hardware endpoint selection canceled") from None
            raise
        if result["accepted"]:
            # Retain the selector's robot/contact policy and additionally check object
            # support/environment at the chosen placement endpoint with the same hull.
            active = ["left", "right"] if side == "both" else [side]
            checker = PlanningScene(placed, active)
            checker.configure(result["q56"], "squeeze", rigid(target["Delta_T"]) @ observation.source_pose)
            bad = checker.query(result["q56"]).forbidden
            if bad:
                result.update(accepted=False, reason="place_endpoint_collision", hull_collisions=bad)
        return result

    return select_live_hierarchical(
        scene.robot,
        scene,
        paired_finger_targets(rows, config.get("hardware_placement", {}).get("paired_finger_squeeze_ratio", 1.0)),
        config["enabled_arms"],
        state["full_positions_rad"],
        config["hierarchical_selector"],
        native_diagnostics=native_diagnostics,
        grasp_mode=config.get("grasp_mode", "auto"),
        endpoint_gate=endpoint,
        branch_gate=branch_gate,
        canceled=canceled,
    )
