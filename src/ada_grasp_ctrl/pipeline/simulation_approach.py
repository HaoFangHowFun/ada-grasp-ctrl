"""Optional continuous approach prefix for frozen simulation-only grasp episodes."""

import json
from typing import Callable, TextIO
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation

from ada_grasp_ctrl.motion_planning.palm_approach import ARM, DT, Geometry, check, violation


from .simulation_weld import WristWeld


def validate_prefix(e, ref):
    """Recheck the exact command grid against the current mass before any motion."""
    if not (
        e.grasp_only
        and e.simplified
        and e.plan["active_arms"] == ["right"]
        and e.trial
        and e.recording
        and e.mpc_info["active"]
        and e.config["environment"] == "simulation"
        and not e.config["controller"]["hardware_enable"]
        and e.dt == DT
        and e.reference_hz == 50
        and e.substeps == 5
    ):
        raise ValueError("Expected recorded right-side 250/50 Hz simulated grasp")
    e.scene.check_support()
    if ref.get("a1", False):
        from ada_grasp_ctrl.motion_planning.continuous_approach import certify

        certify(Geometry(e.scene), ref)
    else:
        check(Geometry(e.scene), ref["q"], int(ref["bound"]), int(ref["outer"]))
    if not np.array_equal(ref["q"][-1], e.plan["initial_q56"]):
        raise ValueError("Approach does not end at the reviewed Pregrasp")


def stable(errors, velocities):
    """Trial thresholds in degrees and degrees per second for the active side."""
    values = np.degrees([max(abs(x)) for x in (errors[:6], errors[6:], velocities[:6], velocities[6:])])
    return bool(np.all(values < [0.5, 2, 2, 5]))


def project_arm(sim: object, ref: dict, index: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Prescribe only the right arm at this tick, including arrival, never during PD hold.

    Returns the measured position and velocity immediately before projection.
    The first sample is the settled initial state, not an integrated step.
    """
    if index >= len(ref["q"]):
        return None
    d = sim.data
    pos, vel = sim.qpos[ARM], sim.qvel[ARM]
    before = d.qpos[pos].copy(), d.qvel[vel].copy()
    d.qpos[pos] = ref["q"][index, ARM]
    d.qvel[vel] = ref["dq"][index]
    return before


def execute_prefix(
    e: object,
    ref: dict,
    stream: TextIO,
    pace: Callable[[], None],
    *,
    ideal: bool = False,
    weld: WristWeld | None = None,
    observe: Callable | None = None,
) -> None:
    """Run once on the existing clock, leaving measured state intact for Grasp."""
    sim = e.sim
    d = sim.data
    g = Geometry(e.scene)
    if weld is not None and (ideal or weld.sim is not sim or weld.ref is not ref):
        raise ValueError("Weld requires its own executor and cannot use projection")
    if ideal and (
        not ref.get("a1", False) or ref["dq"].shape != (len(ref["q"]), 6) or not np.isfinite(ref["dq"]).all()
    ):
        raise ValueError("Ideal tracking requires a certified A1 velocity grid")
    start = float(d.time)
    q = ref["q"]
    bound = int(ref["bound"])
    end = len(q) - 1
    since = None
    stats = e.result["approach"] = dict(peak_mm=0.0, peak_deg=0.0, first_violation=None, handoff=False)
    event = None
    for i in range(end + 1 + round(0.4 / DT)):
        if e.cancel.is_set():
            raise InterruptedError("Approach canceled")
        phase = "approach" if i <= bound else "connector" if i <= end else "stabilize"
        if not event or event["phase"] != phase:
            if event:
                event.update(end_s=float(d.time), actual_duration_s=float(d.time) - event["start_s"])
            event = dict(phase=phase, start_s=float(d.time))
            e.result["phase_events"].append(event)
        cmd = q[min(i, end)]
        with e.lock:
            if weld is not None:
                weld.drive(i)
            if i:
                sim.set_target(cmd[28:], side="right")
                if not np.array_equal(sim.targets[:28], e.initial_targets[:28]):
                    raise ValueError("Passive command changed")
                e.scene.apply_forces()
                e.trial.step(phase)
                if weld is not None:
                    weld.integrated(i)
            # Step from the previous constrained sample with normal contacts and PD.
            # Apply the next sample only after integration, before recording or FK.
            before = project_arm(sim, ref, i) if ideal else None
            if i:
                e.recording.capture(phase, cmd)
                if i % 5 == 0:
                    e.trial.forward()
                    e.trial.sample(phase, 0.0)
            if np.any(d.warning.number != e.warning_start) or abs(d.time - start - i * DT) > 1e-9:
                raise FloatingPointError("Unexpected physics clock or numerical warning")
            actual = sim.configuration()
            limits = e.scene.robot.limits
            excess = np.max(np.maximum(limits[:, 0] - actual, actual - limits[:, 1]))
            # Reconstruct contacts at the post-step state without advancing live physics.
            mj.mj_copyData(g.d, g.m, d)
            depth, wrist = g.sample(actual)
            if observe is not None:
                observe(i, phase, g, depth, before)
            if excess > np.deg2rad(5):
                raise ValueError("live_joint_limit_overshoot")
            issue = violation(depth, i > bound)
            if issue and not stats["first_violation"]:
                stats["first_violation"] = dict(phase=phase, time_s=float(d.time), error=issue)
            delta = 1000 * np.linalg.norm(d.qpos[56:59] - e.scene.pose[:3])
            angle = np.degrees(
                (
                    Rotation.from_quat(d.qpos[59:63], scalar_first=True)
                    * Rotation.from_quat(e.scene.pose[3:], scalar_first=True).inv()
                ).magnitude()
            )
            stats.update(peak_mm=max(delta, stats["peak_mm"]), peak_deg=max(angle, stats["peak_deg"]))
            e.latest = dict(
                phase=phase,
                time_s=float(d.time),
                reference_q56=cmd.tolist(),
                q56=actual.tolist(),
                depth_mm=(depth * 1000).tolist(),
                wrist=wrist.tolist(),
                delta_mm=delta,
                angle_deg=angle,
            )
            stream.write(json.dumps(e.latest, allow_nan=False) + "\n")
            if i >= end:
                if not stable(actual[28:] - q[-1, 28:], d.qvel[sim.qvel[28:]]):
                    since = None
                elif since is None:
                    since = float(d.time)
                if since is not None and d.time - since >= 0.05 - 1e-10:
                    if i % 5:
                        e.trial.forward()
                        e.trial.sample(phase, 0.0)
                    event.update(end_s=float(d.time), actual_duration_s=float(d.time) - event["start_s"])
                    stats.update(
                        handoff=True, wait_s=float(d.time - start - end * DT), handoff_mm=delta, handoff_deg=angle
                    )
                    return
        if i % 5 == 0:
            pace()
    stats["wait_s"] = float(d.time - start - end * DT)
    raise TimeoutError("approach_handoff_timeout")
