"""Checked measured-to-reviewed startup connection; no ROS or physics stepping."""

from collections.abc import Callable
from copy import deepcopy
import math
from pathlib import Path

from ada_grasp_ctrl.experiments.right_ros_contract import side_names
from .trajectory import DT, bounds, verify_samples


def alignment_stage(actual: dict, expected: dict, sides: list, limits: dict, packet: dict) -> dict:
    """Time a shared quintic connector under both project and observed model limits.

    Args:
        actual: Fresh named-side position vectors after the existing start tolerance check.
        expected: Immutable reviewed start vectors.
        sides: Active sides only; inactive commands retain their existing policy.
        limits: Observed driver limits.
        packet: Validated timed packet, including project limits and motion policies.

    Returns:
        A transient startup stage, with a final stationary tick before reviewed playback.

    Raises:
        ValueError: A position or sampled command violates either model's limits.
    """
    policies = packet["schedule"]["policies_by_arm"]
    required = DT
    for side in sides:
        for model in (limits, packet["model_limits"]):
            if any(not lo <= q <= hi for q, lo, hi in zip(actual[side], model[side]["lower"], model[side]["upper"])):
                raise ValueError(f"{side}: alignment start exceeds model position limits")
            for a, b, speed, accel, step in zip(actual[side], expected[side], *bounds(model[side], policies[side])):
                delta = abs(b - a)
                required = max(
                    required, 1.875 * delta / speed, math.sqrt(5.774 * delta / accel), 1.875 * delta * DT / step
                )
    ticks = max(1, math.ceil(required / DT))
    duration = (ticks + 1) * DT
    if duration > 300:
        raise ValueError("Start alignment exceeds the existing stage duration bound")
    stage = dict(
        phase="start_alignment",
        time_law="shared_quintic_progress",
        duration_s=duration,
        dwell_s=0.0,
        completion="timed",
        segment_ticks=[ticks],
        arms={
            s: dict(
                joint_names=list(sum(side_names(s), ())),
                start_positions_rad=list(actual[s]),
                positions_rad=list(expected[s]),
            )
            for s in sides
        },
        waypoints_rad=[{s: list(expected[s]) for s in sides}],
    )
    schedule = dict(stages=[stage], active_arms=sides, policies_by_arm=deepcopy(policies))
    for model in (limits, packet["model_limits"]):
        verify_samples(schedule, actual, model)
    return stage


def placement_start_validator(packet: dict, canceled: Callable[[], bool]) -> Callable[[dict, dict], dict]:
    """Compile the packet-bound placement scene before starting the publication clock.

    Returns:
        A validator for the full shared startup segment under the original Pregrasp policy.

    Raises:
        ValueError: Bound geometry is missing, changed, ambiguous or inconsistent.
        InterruptedError: Preparation or validation was canceled.
    """
    import numpy as np
    from ada_grasp_ctrl.pipeline.rrt_placement import transition
    from ada_grasp_ctrl.robot_environment.model import side_slice

    robot, scene, observation, options = placement_scene(packet, canceled)
    nominal = packet["nominal_plan"]

    def validate(actual: dict, expected: dict) -> dict:
        """Check the shared connector with both measured and commanded passive geometry."""
        before = scene.queries
        start = robot.configuration(np.concatenate([actual[s] for s in ("left", "right")]))
        goal = robot.configuration(np.concatenate([expected[s] for s in ("left", "right")]))
        if not np.array_equal(goal, nominal["initial_q56"]):
            raise ValueError("Start alignment target differs from reviewed initial state")
        for passive_measured in (True, False):
            a, b = start.copy(), goal.copy()
            for side in ("left", "right"):
                if side not in scene.sides:
                    a[side_slice(side)] = b[side_slice(side)] = (start if passive_measured else goal)[side_slice(side)]
            scene.configure(a, "pregrasp", observation.source_pose)
            transition(scene, a, b, options, canceled)
        return dict(
            status="success",
            method="sampled_full_configuration_transition",
            collision_queries=scene.queries - before,
            passive_geometry_checked=["measured", "reviewed"],
            object_sha256=observation.sha256,
        )

    return validate


def placement_scene(packet: dict, canceled: Callable[[], bool]) -> tuple:
    """Load the same packet-bound collision geometry for startup and MPC handoff checks."""
    import numpy as np

    from ada_grasp_ctrl.grasp_selection.adapters.dexlearn import file_hash
    from ada_grasp_ctrl.motion_planning.placement_collision import PlanningScene
    from ada_grasp_ctrl.pipeline.observation import read_observation
    from ada_grasp_ctrl.placement.observation import ObjectObservation, collision_scene
    from ada_grasp_ctrl.robot_environment import DualArmModel

    if canceled():
        raise InterruptedError("Start alignment canceled")
    nominal = packet["nominal_plan"]
    references = packet["source"]["references"]

    def bound_path(name: str) -> Path:
        matches = [Path(p) for p in references if Path(p).name == name]
        if len(matches) != 1:
            raise ValueError(f"Start alignment needs one bound {name}")
        path = matches[0]
        if file_hash(path) != references[str(path)]:
            raise ValueError(f"Start alignment source changed: {path}")
        return path

    model_path = bound_path("model.urdf")
    manifest = bound_path("manifest.json")
    if manifest.parent != model_path.parent:
        raise ValueError("Start alignment robot manifest differs from model source")
    object_path = bound_path("object.json")
    if bound_path("object.npz").parent != object_path.parent:
        raise ValueError("Start alignment object sources differ")
    _, points, _ = read_observation(object_path.parent)
    observation = ObjectObservation.from_points(points)
    target = nominal["target"]
    if observation.sha256 != target["support_geometry"]["observation_sha256"] or not np.array_equal(
        observation.source_pose, nominal["source_object_pose"]
    ):
        raise ValueError("Start alignment observation differs from reviewed geometry")
    robot = DualArmModel.load(model_path.parent)
    if list(robot.joint_names) != nominal["full_joint_names"]:
        raise ValueError("Start alignment robot joint names differ")
    plane = dict(normal_xyz=target["table_plane_world"][:3], d=target["table_plane_world"][3])
    sim = collision_scene(robot, nominal["initial_q56"], observation, plane, target["table"])
    scene = PlanningScene(sim, packet["plan_identity"]["active_arms"])
    options = nominal["planner_settings"]
    if canceled():
        raise InterruptedError("Start alignment canceled")

    return robot, scene, observation, options


def isolated_validator(packet: dict, python: str, log_path: Path, canceled: Callable[[], bool]) -> tuple:
    """Preload collision geometry outside ROS Python before obtaining the live start sample."""
    import time
    from ada_grasp_ctrl.mpc.ipc import WorkerMailbox

    worker = WorkerMailbox(python, packet, log_path, module="ada_grasp_ctrl.ros_execution.start_alignment")

    def validate(actual: dict, expected: dict) -> dict:
        worker.submit_state(dict(actual=actual, expected=expected))
        while not canceled():
            result = worker.poll(raw=True, timeout=None)
            if result is not None:
                if "error" in result:
                    raise ValueError(result["error"])
                return result
            time.sleep(0.001)
        raise InterruptedError("Start alignment canceled")

    return worker, validate


def _geometry_worker() -> None:
    """Serve the packet-bound startup check without importing ROS or creating a controller."""
    import json
    import sys
    from contextlib import redirect_stdout

    try:
        with redirect_stdout(sys.stderr):
            validate = placement_start_validator(json.loads(sys.stdin.readline()), lambda: False)
    except Exception as error:
        print(json.dumps(dict(error=str(error))), flush=True)
        return
    print(json.dumps(dict(ready=True, schema_version=1)), flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with redirect_stdout(sys.stderr):
                result = validate(request["actual"], request["expected"])
        except Exception as error:
            result = dict(error=str(error))
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    _geometry_worker()
