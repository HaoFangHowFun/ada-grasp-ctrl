"""Direct-first release with bounded arm search and one forward-only opening progress."""

import time
from typing import Callable, Iterator

import numpy as np

from ada_grasp_ctrl.motion_planning.failure import CandidatePlanningFailure
from ada_grasp_ctrl.motion_planning.placement_collision import EdgePolicy
from ada_grasp_ctrl.motion_planning.simulation_tail_collision import SimulationTailScene
from ada_grasp_ctrl.robot_environment.model import side_slice
from ada_grasp_ctrl.ros_execution.settings import DEFAULTS
from .placement_schedule import planned_stage
from .rrt_placement import settings, transition
from .simulation_planning_state import planning_state


class ReleaseGuide:
    """Decode active arm joints and common progress along the original two finger targets."""

    def __init__(self, scene: object, start: np.ndarray, grasp: np.ndarray) -> None:
        self.scene = scene
        self.start = scene.robot.configuration(start)
        self.arm = np.concatenate([np.arange(56)[side_slice(s, True)] for s in scene.sides])
        self.fingers = np.concatenate([np.arange(56)[side_slice(s)][6:] for s in scene.sides])
        self.middle = np.asarray(grasp, dtype=float)
        if self.middle.shape != (len(self.fingers),) or not np.isfinite(self.middle).all():
            raise ValueError("Expected finite Release 1 joints for every active hand")
        for alpha in (0.0, 0.5, 1.0):
            self.decode(np.r_[self.start[self.arm], alpha])
        travel = np.abs(self.middle - self.start[self.fingers]) + np.abs(self.middle)
        self.scale = max(1.0, float(np.max(travel)))

    def decode(self, x: np.ndarray) -> np.ndarray:
        """Retain exact endpoints and all passive joints; reject malformed reduced states."""
        x = np.asarray(x, dtype=float)
        if x.shape != (len(self.arm) + 1,) or not np.isfinite(x).all() or not 0 <= x[-1] <= 1:
            raise ValueError("Invalid reduced release state")
        q, alpha = self.start.copy(), float(x[-1])
        q[self.arm] = x[:-1]
        q[self.fingers] = (
            (1 - 2 * alpha) * self.start[self.fingers] + 2 * alpha * self.middle
            if alpha <= 0.5
            else (2 - 2 * alpha) * self.middle
        )
        return self.scene.robot.configuration(q)

    @staticmethod
    def split(a: np.ndarray, b: np.ndarray) -> list[np.ndarray]:
        """Insert the exact guide breakpoint in both validation and executed waypoints."""
        if b[-1] < a[-1]:
            raise ValueError("Release progress must not decrease")
        if a[-1] < 0.5 < b[-1]:
            mid = a + (b - a) * ((0.5 - a[-1]) / (b[-1] - a[-1]))
            mid[-1] = 0.5
            return [a, mid, b]
        return [a, b]

    def edge(self, a: np.ndarray, b: np.ndarray, policy: EdgePolicy) -> bool:
        """Check decoded arm and hand motion, not distance in the reduced metric."""
        if b[-1] < a[-1]:
            return False
        points = [self.decode(x) for x in self.split(a, b)]
        return all(policy(p, q) for p, q in zip(points, points[1:]))


def reduced_search(
    guide: ReleaseGuide, normal: np.ndarray, options: dict, canceled: Callable[[], bool], report: dict
) -> list[np.ndarray]:
    """Use nearby full-open IK goals and a forward tree with increasing alpha.

    All goal attempts, directed edges and shortcuts share one timeout. Alpha is
    scaled by maximum accumulated finger travel (at least one radian) in the
    nearest-neighbor and extension metric. Edge resolution is decoded joint motion.
    """
    began = time.monotonic()
    deadline = began + options["timeout_s"]
    scene = guide.scene
    start = np.r_[guide.start[guide.arm], 0.0]
    policy = EdgePolicy(
        scene,
        guide.start,
        guide.start,
        full=True,
        resolution=min(options["resolution"], DEFAULTS["arm_step"], DEFAULTS["hand_step"]),
        deadline=deadline,
        canceled=canceled,
    )
    report.update(
        method=f"forward_directed_rrt_{len(guide.arm) + 1}d",
        alpha_metric_scale=guide.scale,
        goal_attempts=[],
        iterations=0,
    )
    wrist = scene.robot.fk(guide.start, scene.sides[0])
    normal = np.asarray(normal, dtype=float)
    if normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-10:
        raise ValueError("Invalid release table normal")
    normal /= np.linalg.norm(normal)
    outward = wrist[:3, 3] - scene.pose[:3, 3]
    directions = [normal]
    if np.linalg.norm(outward) > 1e-10:
        directions.append(outward / np.linalg.norm(outward))
    goals, solution = [], None

    def nearby() -> Iterator[tuple[float, int, np.ndarray]]:
        yield 0.0, 0, guide.decode(np.r_[start[:-1], 1.0])
        for mm in range(10, 51, 10):
            for index, direction in enumerate(directions):
                policy.guard()
                seed = guide.decode(np.r_[start[:-1], 1.0])
                poses = {}
                for side in scene.sides:
                    pose = scene.robot.fk(guide.start, side)
                    vector = direction
                    if index:
                        outward_side = pose[:3, 3] - scene.pose[:3, 3]
                        vector = (
                            outward_side / np.linalg.norm(outward_side)
                            if np.linalg.norm(outward_side) > 1e-10
                            else normal
                        )
                    pose[:3, 3] += mm / 1000 * vector
                    poses[side] = pose
                if len(scene.sides) == 1:
                    q, ik = scene.robot.solve_arm_ik(seed, scene.sides[0], poses[scene.sides[0]])
                else:
                    from .bimanual_placement import solve_waypoint

                    try:
                        q, diagnostics = solve_waypoint(
                            scene.robot, seed, poses, canceled, deadline=deadline, propagate_errors=True
                        )
                    except CandidatePlanningFailure as error:
                        report["goal_attempts"].append(dict(offset_mm=mm, direction_index=index, reason=error.reason))
                        continue
                    ik = dict(accepted=True, arms=diagnostics)
                policy.guard()
                record = dict(offset_mm=mm, direction_index=index, ik=ik, accepted=False)
                report["goal_attempts"].append(record)
                q = scene.robot.configuration(q)
                frozen = np.ones(56, dtype=bool)
                frozen[guide.arm] = False
                if not np.array_equal(q[frozen], seed[frozen]):
                    raise ValueError("Release IK changed fixed joints")
                if ik["accepted"]:
                    yield float(mm), index, q

    try:
        for mm, index, q in nearby():
            policy.guard()
            goal = np.r_[q[guide.arm], 1.0]
            observation = scene.query(q)
            record = dict(
                offset_mm=mm,
                direction_index=index,
                accepted=not observation.forbidden,
                forbidden=observation.forbidden,
                goal=goal.tolist(),
            )
            report["goal_attempts"].append(record)
            if observation.forbidden:
                continue
            goals.append(goal)
            if guide.edge(start, goal, policy):
                solution = [start, goal]
                report["method"] = f"direct_coordinated_{len(guide.arm) + 1}d"
                break
        if solution is None and goals:
            rng = np.random.default_rng(options["seed"])
            nodes, parents = [start], [-1]
            scale = np.r_[np.ones(len(guide.arm)), guide.scale]
            bounds = scene.robot.limits[guide.arm]
            for iteration in range(options["max_iterations"]):
                policy.guard()
                report["iterations"] = iteration + 1
                target = (
                    goals[int(rng.integers(len(goals)))]
                    if rng.random() < 0.2
                    else np.r_[rng.uniform(bounds[:, 0], bounds[:, 1]), rng.uniform(0, 1)]
                )
                possible = [i for i, node in enumerate(nodes) if node[-1] <= target[-1]]
                if not possible:
                    continue
                parent = min(possible, key=lambda i: np.linalg.norm((nodes[i] - target) * scale))
                delta = target - nodes[parent]
                distance = np.linalg.norm(delta * scale)
                trial = nodes[parent] + delta * min(1.0, options["extension"] / max(distance, 1e-15))
                if not guide.edge(nodes[parent], trial, policy):
                    continue
                nodes.append(trial)
                parents.append(parent)
                goal = min(goals, key=lambda g: np.linalg.norm((g - trial) * scale))
                if not guide.edge(trial, goal, policy):
                    continue
                chain, current = [goal], len(nodes) - 1
                while current >= 0:
                    chain.append(nodes[current])
                    current = parents[current]
                solution = chain[::-1]
                break
        if solution is None:
            raise CandidatePlanningFailure("release", dict(reason="bounded_search_exhausted", **report))
        shortcut_end = min(deadline, time.monotonic() + options["shortcut_s"])
        # Deterministic forward shortcuts retain guide monotonicity and the same edge policy.
        i = 0
        while i + 2 < len(solution) and time.monotonic() < shortcut_end:
            for j in range(len(solution) - 1, i + 1, -1):
                if time.monotonic() >= shortcut_end:
                    break
                if guide.edge(solution[i], solution[j], policy):
                    solution[i + 1 : j] = []
                    break
            i += 1
        expanded = [solution[0]]
        for a, b in zip(solution, solution[1:]):
            expanded.extend(guide.split(a, b)[1:])
        report.update(
            status="success", reduced_path=[x.tolist() for x in expanded], alpha=[float(x[-1]) for x in expanded]
        )
        return [guide.decode(x) for x in expanded]
    finally:
        report.update(
            elapsed_s=time.monotonic() - began, collision_queries=scene.queries, last_collision=policy.last_failure
        )


def runtime_release(
    scene: object,
    measured: np.ndarray,
    commanded: np.ndarray,
    grasp: np.ndarray,
    destination: np.ndarray,
    normal: np.ndarray,
    options: dict,
    values: dict,
    canceled: Callable[[], bool],
    report: dict,
) -> list[dict]:
    """Validate the actual boundary and both old transitions before considering a search."""
    began = time.monotonic()
    robot, sides = scene.robot, scene.sides
    measured, commanded = map(robot.configuration, (measured, commanded))
    block = np.concatenate([np.arange(56)[side_slice(s)] for s in sides])
    # Retain the last bounded command as the executable boundary, checking the
    # measured-to-command connector under both passive geometries first.
    start = measured.copy()
    start[block] = commanded[block]
    guide = ReleaseGuide(scene, start, grasp)
    middle = guide.decode(np.r_[start[guide.arm], 0.5])
    goal = guide.decode(np.r_[start[guide.arm], 1.0])
    scene.configure(start, "release", destination)
    # Validate reconciliation separately: a bad boundary is never a fallback trigger.
    for passive in (measured, commanded):
        a, b = passive.copy(), passive.copy()
        a[block], b[block] = measured[block], commanded[block]
        transition(scene, a, b, options, canceled)
    report.update(
        measured_start_q56=measured.tolist(),
        planning_start_q56=start.tolist(),
        commanded_start_q56=commanded.tolist(),
        object_pose=destination.tolist(),
        method="fixed_arm_direct",
        fallback=None,
    )
    try:
        if isinstance(scene, SimulationTailScene):
            scene.require_clear_goal(goal)
        transition(scene, start, middle, options, canceled)
        transition(scene, middle, goal, options, canceled)
    except CandidatePlanningFailure as error:
        report["direct_failure"] = str(error)
        report["fallback"] = {}
        path = reduced_search(guide, normal, options, canceled, report["fallback"])
        report["method"] = report["fallback"]["method"]
        alphas = report["fallback"]["alpha"]
    else:
        path, alphas = [start, middle, goal], [0.0, 0.5, 1.0]
    split = alphas.index(0.5)
    stages, cursor = [], 0.0
    for phase, points in (("release_1", path[: split + 1]), ("release_2", path[split:])):
        execution = []
        for point in points:
            full = commanded.copy()
            full[block] = point[block]
            execution.append(full)
        if phase == "release_1" and not np.array_equal(commanded, execution[0]):
            execution.insert(0, commanded.copy())
        # Check every executable connector under measured and commanded passive geometry.
        for passive in (measured, commanded):
            checked = []
            for point in execution:
                full = passive.copy()
                full[block] = point[block]
                checked.append(full)
            for a, b in zip(checked, checked[1:]):
                transition(scene, a, b, options, canceled)
        stage = planned_stage(
            sides,
            phase,
            execution,
            cursor,
            fixed_duration=values[phase + "_s"] if len(execution) == 2 and report["fallback"] is None else None,
        )
        if phase == "release_2":
            stage.update(hand_arrival_required=True, completion="arrival")
        stages.append(stage)
        cursor = stage["settled_time"]
    report.update(
        status="success", alpha=alphas, path_q56=[q.tolist() for q in path], planning_s=time.monotonic() - began
    )
    return stages


def simulation_release(executor: object, *, opening_only: bool = False) -> list[dict]:
    """Use actual placed-object geometry in isolated buffers, without changing physics."""
    scene = SimulationTailScene(executor.sim, executor.plan["active_arms"])
    measured = planning_state(
        executor.scene.robot,
        executor.sim.configuration(),
        phase="release",
        caller="simulation_release",
        records=executor.result.setdefault("planning_state_adjustments", []),
    )
    report = dict(
        object_pose_source="actual_simulation_body_pose",
        attachment="static_actual_placed_object",
        hand_table_policy=scene.policy_report(),
    )
    executor.result["runtime_release"] = dict(planning=report)
    stages = runtime_release(
        scene,
        measured,
        executor.sim.targets,
        executor.sim.targets[executor.trial.block][6:]
        if opening_only
        else np.asarray(executor.plan["release_grasp_fingers"]),
        scene.pose.copy(),
        np.asarray(executor.plan["target"]["table_plane_world"][:3]),
        settings(executor.config),
        executor.plan["schedule"]["parameters"],
        executor.cancel.is_set,
        report,
    )
    if opening_only:
        # With the actual grip as the midpoint, the first direct edge is stationary.
        # Preserve checked approach edges if the release planner used its fallback.
        if report.get("fallback") is None:
            stages = stages[1:]
        else:
            stages[0]["phase"] = "release_2"
    executor.result["runtime_release"]["stages"] = stages
    return stages


def runtime_stages(executor: object) -> Iterator[dict]:
    """Yield the reviewed prefix, then plan each tail once under the sole owner clock."""
    if executor.plan.get("me231a"):
        q = np.array(executor.plan["initial_q56"])
        yield planned_stage(executor.plan["active_arms"], "pregrasp", [q, q], 0.0, fixed_duration=0.4)
    for stage in executor.plan["schedule"]["stages"]:
        if stage["phase"] == "settle" and getattr(executor, "trial", None):
            continue
        yield stage
    if executor.cancel.is_set():
        return
    trial = getattr(executor, "trial", None)
    if trial and trial.method == "load_adaptive":
        q = executor.sim.targets
        goal = q.copy()
        goal[trial.block][6:] = executor.plan["release_grasp_fingers"]
        stage = planned_stage(
            trial.side, "release_1", [q, goal], 0.0, fixed_duration=trial.options["align_s"] + trial.options["ramp_s"]
        )
        yield stage
        if executor.cancel.is_set():
            return
    if executor.mpc is not None and not executor.mpc.completed:
        block = side_slice(executor.mpc.side)
        executor.mpc.finish_placement(
            float(executor.sim.data.time), executor.sim.targets[block], executor.sim.configuration()[block]
        )
        executor.mpc_info.update(executor.mpc.info)
        executor.mpc_running = False
        executor.mpc_held = executor.sim.targets[block][6:].copy()
    if trial and trial.method == "load_adaptive":
        # Plan opening from the actual corrected wrist and finger deflections.
        opening = simulation_release(executor, opening_only=True)
        trial.meta["pre_open"] = dict(angle_deg=trial.angle(), grip=trial.grip)
        yield from opening
    else:
        yield from simulation_release(executor)
    if executor.cancel.is_set() or executor.plan.get("pipeline_mode") == "simplified":
        return
    from .mpc_retreat import simulation_retreat

    yield simulation_retreat(executor)
