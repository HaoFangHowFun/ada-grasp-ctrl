"""Deterministic common time law for the shared executor; no ROS or planner imports."""

from copy import deepcopy
import math
import xml.etree.ElementTree as ET

from ada_grasp_ctrl.experiments.right_ros_contract import finite_vector, side_names, PHASE_SEQUENCES
from .settings import DEFAULTS
from .motion import smoothstep
from .rounded_path import geometry, sample_path, required_duration

DT = 1.0 / DEFAULTS["rate_hz"]
PLACEMENT_PHASES = (
    "hand_preshape",
    "approach",
    "pregrasp",
    "grasp",
    "squeeze",
    "lift",
    "transport",
    "place",
    "settle",
    "release_1",
    "release_2",
    "retreat",
)
ORIENTED_PHASES = (*PLACEMENT_PHASES[:6], "reorient", *PLACEMENT_PHASES[6:])
SIMPLIFIED_PHASES = (
    "hand_preshape",
    "short_approach",
    *ORIENTED_PHASES[2:-1],
    "post_release_observation",
)
LEGACY_PLACEMENT_PHASES = PLACEMENT_PHASES[1:]


def model_limits(description: str) -> dict:
    """Read the same canonical URDF limits as the existing receiver Model."""
    root = ET.fromstring(description)
    result = {}
    for side in ("left", "right"):
        names = list(sum(side_names(side), ()))
        rows = []
        for name in names:
            joint = root.find(f"joint[@name='{name}']")
            if joint is None or joint.get("type") != "revolute" or joint.find("limit") is None:
                raise ValueError(f"Missing revolute joint limits: {name}")
            rows.append([float(joint.find("limit").get(k, "nan")) for k in ("lower", "upper", "velocity")])
        result[side] = dict(joint_names=names, **dict(zip(("lower", "upper", "velocity"), map(list, zip(*rows)))))
    return result


def bounds(limits: dict, policy: dict) -> tuple[list, list, list]:
    """Use configured limits capped by the actual model, without changing physical limits."""
    speed, acceleration, step = [], [], []
    for i, model_speed in enumerate(finite_vector(limits["velocity"], 28, "model velocity")):
        group = "arm" if i < 6 else "hand"
        if model_speed <= 0:
            raise ValueError("Invalid model velocity")
        for key in (group + "_speed", group + "_acceleration"):
            value = policy.get(key, DEFAULTS[key])
            if isinstance(value, bool) or not math.isfinite(value) or not 0 < value <= DEFAULTS[key]:
                raise ValueError("Cannot relax existing speed/acceleration limits")
        speed.append(min(model_speed, policy.get(group + "_speed", DEFAULTS[group + "_speed"])))
        acceleration.append(policy.get(group + "_acceleration", DEFAULTS[group + "_acceleration"]))
        step.append(DEFAULTS[group + "_step"])
    return speed, acceleration, step


def check_step(
    q: list, previous: list, velocity: list, dt: float, cap: tuple, *, previous_dt: float | None = None
) -> list:
    """Validate an exact command instead of independently clipping joint coordinates."""
    speeds, accelerations, steps = cap
    # Finite-difference velocities describe interval midpoints. Their separation
    # is the mean of adjacent intervals, not only the newest interval.
    acceleration_dt = dt if previous_dt is None else (previous_dt + dt) / 2
    result = [(a - b) / dt for a, b in zip(q, previous)]
    for index, (v, old, a, b, speed, acceleration, step) in enumerate(
        zip(result, velocity, q, previous, speeds, accelerations, steps)
    ):
        if abs(v) > speed + 1e-8 or abs(v - old) > acceleration * acceleration_dt + 1e-8 or abs(a - b) > step + 1e-8:
            raise ValueError(
                "Reviewed command violates speed/acceleration/step limits: "
                f"joint_index={index}, dt={dt:.9f}s, acceleration_dt={acceleration_dt:.9f}s, "
                f"speed={abs(v):.9f}/{speed:.9f}rad/s, "
                f"acceleration={abs(v - old) / acceleration_dt:.9f}/{acceleration:.9f}rad/s^2, "
                f"step={abs(a - b):.9f}/{step:.9f}rad"
            )
    return result


def sample(stage: dict, side: str, tick: float) -> list:
    """Sample checked rounded geometry or stop at each retained polyline corner."""
    if "rounded_path" in stage:
        progress = min(1.0, max(0.0, tick) / stage["segment_ticks"][0])
        return sample_path(stage["rounded_path"], side, smoothstep(progress))
    cursor = max(0.0, tick)
    previous = stage["arms"][side]["start_positions_rad"]
    for point, ticks in zip(stage["waypoints_rad"], stage["segment_ticks"]):
        if cursor <= ticks:
            if cursor == 0:
                return previous.copy()
            if cursor == ticks:
                return point[side].copy()
            progress = smoothstep(cursor / ticks)
            return [a + progress * (b - a) for a, b in zip(previous, point[side])]
        previous = point[side]
        cursor -= ticks
    return previous.copy()


def retime(source: dict, initial: dict, limits: dict, *, task: str, speed_scale: float = 1.0) -> dict:
    """Time checked polylines or rounded free-arm paths with continuous limit bounds.

    Args:
        source: Original nominal schedule with every waypoint and stage policy.
        initial: Captured canonical positions for both sides.
        limits: Both models' lower, upper and velocity limits.
        task: grasp or placement; policy belongs to this export layer.
        speed_scale: One global motion speed multiplier in (0, 1].

    Returns:
        Complete sampled-limit-checked schedule using only source-bound geometry.

    Raises:
        ValueError: On malformed geometry, discontinuity or invalid limits/timing.
    """
    if isinstance(speed_scale, bool) or not math.isfinite(speed_scale) or not 0 < speed_scale <= 1:
        raise ValueError("speed_scale must satisfy 0 < scale <= 1")
    sides = source["active_arms"]
    if sides not in (["left"], ["right"], ["left", "right"]):
        raise ValueError("Noncanonical active arms")
    phases = tuple(s["phase"] for s in source["stages"])
    placement_sequences = (
        (SIMPLIFIED_PHASES,)
        if source.get("pipeline_mode") == "simplified"
        else (PLACEMENT_PHASES, ORIENTED_PHASES, LEGACY_PLACEMENT_PHASES)
    )
    if task not in ("grasp", "placement") or (
        phases not in placement_sequences if task == "placement" else phases not in PHASE_SEQUENCES
    ):
        raise ValueError("Incorrect trajectory phase sequence")
    return retime_stages(source, initial, limits, task=task, speed_scale=speed_scale)


def retime_stages(source: dict, initial: dict, limits: dict, *, task: str, speed_scale: float = 1.0) -> dict:
    """Retime checked runtime segments with the same bounds and sampling as a full schedule.

    The caller owns segment selection and collision validation. Full reviewed
    schedules must still enter through ``retime`` for phase-sequence validation.
    """
    sides = source["active_arms"]
    phases = tuple(s["phase"] for s in source["stages"])
    policies = source.get(
        "policies_by_arm",
        {
            s: {k: DEFAULTS[k] for k in ("arm_speed", "hand_speed", "arm_acceleration", "hand_acceleration")}
            for s in sides
        },
    )
    caps = {s: bounds(limits[s], policies[s]) for s in sides}
    previous = {s: finite_vector(initial[s], 28, s) for s in sides}
    stages, cursor = [], 0
    for original in source["stages"]:
        stage = deepcopy(original)
        phase = stage["phase"]
        if "hand_arrival_required" in stage and (
            stage["hand_arrival_required"] is not True
            or task != "placement"
            or phase != "release_2"
            or any(any(stage["arms"][s]["positions_rad"][6:]) for s in sides)
        ):
            raise ValueError("Stage hand arrival is only for default-position release")
        if set(stage["arms"]) != set(sides):
            raise ValueError("Stage active arms differ")
        for side in sides:
            data = stage["arms"][side]
            if data["joint_names"] != list(sum(side_names(side), ())):
                raise ValueError("Noncanonical trajectory joints")
            if data["start_positions_rad"] != previous[side]:
                raise ValueError("Trajectory start is discontinuous")
        points = stage.get("waypoints_rad", [{s: stage["arms"][s]["positions_rad"] for s in sides}])
        if not points:
            raise ValueError("Empty trajectory")
        durations = []
        start = previous
        stationary = all(point == start for point in points)
        for point in points:
            if set(point) != set(sides):
                raise ValueError("Waypoint active arms differ")
            required = DT
            for side in sides:
                end = finite_vector(point[side], 28, "waypoint")
                if any(not lo <= q <= hi for q, lo, hi in zip(end, limits[side]["lower"], limits[side]["upper"])):
                    raise ValueError("Waypoint exceeds model position limits")
                for q, old, speed, accel, step in zip(end, start[side], *caps[side]):
                    delta = abs(q - old)
                    required = max(
                        required, 1.875 * delta / speed, math.sqrt(5.774 * delta / accel), 1.875 * delta * DT / step
                    )
            durations.append(required)
            start = point
        if points[-1] != {s: stage["arms"][s]["positions_rad"] for s in sides}:
            raise ValueError("Waypoint endpoint differs")
        if "rounded_path" in stage:
            raise ValueError("Rounded geometry must be derived from checked source waypoints")
        if "rounding_radius_rad" in stage:
            if task != "placement" or phase not in ("approach", "retreat"):
                raise ValueError("Corner rounding is restricted to free arm approach/retreat")
            if any(point[s][6:] != previous[s][6:] for point in points for s in sides):
                raise ValueError("Corner rounding changed held fingers")
            primitives = geometry([previous, *points], stage["rounding_radius_rad"])
            durations = [max(required_duration(primitives, s, caps[s], DT) for s in sides)]
            stage["rounded_path"] = primitives
            points = [points[-1]]
        # Legacy minimums apply to stages, never to every dense IK sample.
        minimum = original["duration_s"] if task == "grasp" or phase in ("settle", "release_1", "release_2") else 2.0
        if phase == "post_release_observation" and (
            not stationary or original["duration_s"] != 2.0 or len(points) != 1
        ):
            raise ValueError("Observation must hold Release 2 for two seconds")
        if (
            task == "placement"
            and phases in (PLACEMENT_PHASES, ORIENTED_PHASES, SIMPLIFIED_PHASES)
            and phase == "pregrasp"
            and stationary
        ):
            minimum = DT
        total = sum(durations)
        factor = max(1.0, minimum / total) / (1.0 if stationary else speed_scale)
        ticks = [max(1, math.ceil(t * factor / DT)) for t in durations]
        if stationary:
            ticks = [max(1, math.ceil(minimum / DT))] + [1] * (len(points) - 1)
        motion_ticks = sum(ticks) + (0 if stationary else 1)
        duration = motion_ticks * DT
        # Preserve the existing stage duration ceiling, without a waypoint-count cap.
        if duration > 300:
            raise ValueError(f"{phase}: exceeds existing 300 second stage duration bound")
        dwell = (
            source.get("settle_time_s", DEFAULTS["settle_time"])
            if task == "grasp"
            else (DEFAULTS["settle_time"] if phase in ("approach", "pregrasp", "grasp", "squeeze") else 0.0)
        )
        if task == "placement" and phases in (PLACEMENT_PHASES, ORIENTED_PHASES) and phase == "approach":
            # The retained Pregrasp endpoint owns the dwell after the arm arrives.
            dwell = 0.0
        completion = (
            "arrival"
            if task == "grasp" or phase not in ("lift", "reorient", "transport", "settle", "post_release_observation")
            else "timed"
        )
        stage.update(
            waypoints_rad=deepcopy(points),
            segment_ticks=ticks,
            ticks=motion_ticks,
            segment_durations_s=[n * DT for n in ticks],
            duration_s=duration,
            required_durations_s={s: duration for s in sides},
            stage_start_time=cursor * DT,
            stage_end_time=(cursor + motion_ticks) * DT,
            settled_time=(cursor + motion_ticks + round(dwell / DT)) * DT,
            completion=completion,
            dwell_s=dwell,
            time_law="rounded_shared_quintic_progress" if "rounded_path" in stage else "shared_quintic_progress",
        )
        stages.append(stage)
        cursor += motion_ticks + round(dwell / DT)
        previous = deepcopy(points[-1])
    result = dict(
        schema_version=2,
        kind="ada_shared_timed_schedule",
        task=task,
        active_arms=sides,
        reference="rounded" if any("rounded_path" in stage for stage in stages) else "linear",
        time_law="shared_quintic_progress",
        rate_hz=DEFAULTS["rate_hz"],
        speed_scale=speed_scale,
        joint_unit="rad",
        policies_by_arm=deepcopy(policies),
        settle_time_s=source.get("settle_time_s", DEFAULTS["settle_time"]),
        stage_start_time=0.0,
        end_time=cursor * DT,
        stages=stages,
    )
    verify_samples(result, initial, limits)
    return result


def verify_samples(schedule: dict, initial: dict, limits: dict) -> None:
    """Check all actual 100 Hz commands, including starts, vertices, stops and dwell."""
    sides = schedule["active_arms"]
    previous = {s: initial[s].copy() for s in sides}
    velocities = {s: [0.0] * 28 for s in sides}
    caps = {s: bounds(limits[s], schedule["policies_by_arm"][s]) for s in sides}
    for stage in schedule["stages"]:
        for tick in range(1, sum(stage["segment_ticks"]) + 2):
            for side in sides:
                q = sample(stage, side, tick)
                if any(
                    not lo - 1e-9 <= v <= hi + 1e-9
                    for v, lo, hi in zip(q, limits[side]["lower"], limits[side]["upper"])
                ):
                    raise ValueError("Trajectory exceeds model position limits")
                velocities[side] = check_step(q, previous[side], velocities[side], DT, caps[side])
                previous[side] = q


def validate_packet(packet: dict, *, environment: str, kind: str) -> dict:
    """Rebuild timed transport from bound geometry and limits, preserving explicit scope."""
    from .shared_packet import arm_list

    try:
        if (
            type(packet["schema_version"]) is not int
            or packet["schema_version"] != 2
            or packet["kind"] != kind
            or packet["environment"] != environment
            or packet["hardware_ready"] is not False
        ):
            raise ValueError("Expected explicitly scoped schema-2 shared trajectory")
        identity = packet["plan_identity"]
        sides = arm_list(identity["active_arms"], "active_arms")
        if not set(sides) <= set(arm_list(identity["available_arms"], "available_arms")):
            raise ValueError("Unavailable active arm")
        if identity["schema_version"] != 1 or not isinstance(identity["provenance"], dict):
            raise ValueError("Missing candidate provenance")
        if any(not isinstance(identity[k], str) or not identity[k].strip() for k in ("candidate_id", "mode")):
            raise ValueError("Missing candidate identity")
        initial = {}
        for side in ("left", "right"):
            names = list(sum(side_names(side), ()))
            if packet["snapshot"][side]["joint_names"] != names or packet["model_limits"][side]["joint_names"] != names:
                raise ValueError("Snapshot/model joint ordering differs")
            initial[side] = finite_vector(packet["snapshot"][side]["positions_rad"], 28, "snapshot")
            lo, hi = (finite_vector(packet["model_limits"][side][k], 28, k) for k in ("lower", "upper"))
            if any(a >= b or not a <= q <= b for a, b, q in zip(lo, hi, initial[side])):
                raise ValueError("Invalid snapshot/model limits")
            if not packet["scene_kinematics"][side]:
                raise ValueError("Missing scene kinematics")
        source = packet["trajectory_source"]
        schedule = packet["schedule"]
        if source["active_arms"] != sides or schedule["active_arms"] != sides:
            raise ValueError("Trajectory active arms differ")
        expected = retime(
            source, initial, packet["model_limits"], task=schedule["task"], speed_scale=schedule["speed_scale"]
        )
        if schedule != expected:
            raise ValueError("Timed trajectory differs from original path or common time law")
        if schedule["task"] == "placement":
            nominal = packet["nominal_plan"]
            if (source.get("pipeline_mode") == "simplified") != (nominal.get("pipeline_mode") == "simplified"):
                raise ValueError("Simplified trajectory and nominal plan mode differ")
            if source.get("pipeline_mode") == "simplified" and environment != "hardware":
                raise ValueError("Manual positioning requires a hardware placement packet")
            from hashlib import sha256
            import json

            digest = sha256(
                json.dumps(
                    {k: v for k, v in nominal.items() if k != "plan_sha256"}, sort_keys=True, allow_nan=False
                ).encode()
            ).hexdigest()
            if nominal["plan_sha256"] != digest:
                raise ValueError("Nominal placement identity changed")
            if (
                nominal["schedule"] != source
                or nominal["candidate_id"] != identity["candidate_id"]
                or nominal["active_arms"] != sides
                or nominal["execution_ready"] is not False
            ):
                raise ValueError("Placement source differs from timed packet")
        import json

        json.dumps(packet, allow_nan=False)
    except (KeyError, TypeError, AttributeError, OverflowError) as error:
        raise ValueError(f"Malformed timed packet: {error}") from error
    return deepcopy(packet)
