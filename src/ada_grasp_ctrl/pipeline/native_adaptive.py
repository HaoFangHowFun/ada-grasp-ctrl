"""Single-arm simulated WR-REF-NATIVE feedback and accepted-command handoff."""

from collections import deque
from dataclasses import dataclass
import time
import numpy as np
from ada_grasp_ctrl.dual_mpc.native_force import joint_solve
from ada_grasp_ctrl.tasks.control_eval_func.episode_runner import StepControl
from .mpc_episode import DEFAULT_LIFT_POSTURE_GROUP
from .placement_schedule import planned_stage
from .simulation_placement import vertical_path, VERTICAL_CLOCK


@dataclass
class State:
    """Stage and desired force at the most recent 10 Hz boundary."""

    stage: int = 1
    desired: float = 0.2
    goal: float = 5.0
    last: int = -1
    info: dict | None = None

    def ramp(
        self,
        index: int,
        length: int,
        ns: int,
        metric: float,
        obs: float,
        has: bool,
        after: bool = True,
        free: bool = True,
    ) -> dict:
        """Apply the balance/path switch once, including returns to Stage 1."""
        if self.last == index:
            return self.info
        prev, old = self.desired, self.stage
        reason = (
            "balance" if has and metric < 0.2 else "path" if after and index > length else "free" if free else "keep"
        )
        if reason in ("balance", "path"):
            self.stage = 2
        elif free:
            self.stage = 1
        inc = self.goal / ns
        self.desired = max(0.2, obs - inc) if self.stage == 1 else min(self.goal + 0.2, max(obs, prev) + inc)
        self.last = index
        self.info = dict(
            stage=self.stage,
            reason=reason,
            back=old > self.stage,
            desired=self.desired,
            previous_d=prev,
            ns=ns,
            inc=inc,
            index=index,
            metric=metric,
            obs=obs,
            mode=("<=" if self.stage == 1 else "=") if has else None,
        )
        return self.info


def target(load: float, memory: float | None, slip: float, goal: float = 5.0) -> float:
    """Return whole-hand demand in N using only estimated load and slip."""
    return max(goal, 1.2 * max(abs(load), memory or 0.0) / 0.5) + slip


class Memory:
    """Latch pre-slip load and consume events once per control boundary."""

    def __init__(self, goal: float = 5.0) -> None:
        self.goal = goal
        self.history = deque(maxlen=100)
        self.snapshot = None
        self.active = False
        self.slip = 0.0
        self.last_active = None
        self.last_raise = None
        self.events = []
        self.last = None

    def sample(self, now: float, tracks: list, load: float) -> None:
        """Update load history only at physical samples during carry."""
        sliding = [t for t in tracks if t.fired]
        if sliding:
            if not self.active:
                onset = now - max(t.duration for t in sliding) + 0.004
                obs = [v for t, v in self.history if onset - 0.1 - 1e-9 <= t < onset - 1e-9]
                self.snapshot = float(np.median(obs)) if obs else None
                self.events.append(
                    dict(
                        kind="confirm",
                        onset=onset,
                        time_s=now,
                        pre=self.snapshot,
                        count=len(obs),
                        missing=None if obs else "no valid non-sliding sample",
                    )
                )
            self.active = True
            self.last_active = now
        elif self.active and now - self.last_active >= 0.5 - 1e-9:
            self.active = False
            self.snapshot = None
            self.events.append(dict(kind="release", time_s=now))
        if tracks and not any(t.duration for t in tracks):
            self.history.append((now, abs(load)))

    def decision(self, now: float, tracks: list, fz: float) -> dict:
        """Merge simultaneous sliding contacts into one bounded increase."""
        if self.last is not None and abs(now - self.last) < 1e-9:
            return self.info
        self.last = now
        valid = [t.key for t in tracks if t.pending or t.fired]
        pending = sum(len(t.pending) for t in tracks)
        for t in tracks:
            for event in t.pending:
                event.update(seen_s=now, action_s=now)
            t.pending.clear()
        raised = bool(valid and self.slip < 20)
        if raised:
            self.slip += 2
            self.last_raise = now
        if valid:
            self.events.append(
                dict(kind="raise" if raised else "capped", time_s=now, tracks=valid, merged=pending, slip=self.slip)
            )
        self.info = dict(
            memory=self.snapshot,
            memory_active=self.active,
            load_ref=max(abs(fz), self.snapshot or 0.0),
            base=target(fz, self.snapshot, 0.0, self.goal),
            slip_n=self.slip,
            raised=raised,
            last_raise=self.last_raise,
            cap_hit=self.slip == 20,
            valid_events=valid,
            merged=pending,
            sliding=any(t.fired for t in tracks),
        )
        return self.info


class NativeAdaptive:
    """Share applied increments and force ramp across both grasp samplers."""

    def __init__(self, goal: float = 5.0, lift_posture_group: str = DEFAULT_LIFT_POSTURE_GROUP) -> None:
        self.lift_posture_group = lift_posture_group
        self.ramp = State(goal=goal)
        self.memory = Memory(goal)
        self.last_qd = None

    def reanchor(self, executor: object) -> None:
        """Replace only the executor's private Lift and Hold waypoints."""
        side = executor.mpc.side
        q = executor.sim.targets.copy()
        path = vertical_path(executor.sim.robot, side, q, False, executor.cancel.is_set, lift_only=True)
        for stage in executor.plan["schedule"]["stages"]:
            phase = stage["phase"]
            if phase not in ("lift", "hold"):
                continue
            stage.update(
                planned_stage(
                    side,
                    phase,
                    path[phase],
                    stage["stage_start_time"],
                    continuous_motion=True,
                    fixed_duration=VERTICAL_CLOCK[phase],
                )
            )

    def approach(self, ep: object, step: object) -> StepControl:
        """Grasp uses the native geometric contact observation."""
        qd = step.current_qpos_a
        cmd, diag = self.solve(
            ep, qd, step.current_qpos_f, step.contacts, None, step.target_qpos_f, qd, "grasp", 0.0, {}
        )
        ep.controller.policy.last_delta_qpos_a = cmd - qd
        return StepControl(cmd, diagnostics=diag)

    def solve(
        self,
        ep: object,
        qd: np.ndarray,
        q: np.ndarray,
        contacts: list,
        com: np.ndarray | None,
        ref: np.ndarray,
        current: np.ndarray,
        phase: str,
        floor: float,
        options: dict,
    ) -> tuple:
        """Run S1 or joint force control with the last physically applied increment."""
        start = time.monotonic()
        runner, policy = ep.runner, ep.controller.policy
        ctrl = runner.grasp_ctrl
        previous = np.zeros_like(qd) if self.last_qd is None else qd - self.last_qd
        self.last_qd = qd.copy()
        info = dict(stage=3)
        if phase in ("grasp", "squeeze"):
            matrix = ctrl.compute_grasp_matrix(contacts)
            metric, _ = ctrl.check_wrench_balance(matrix, b_print_opt_details=False)
            cfg = policy.control_config
            obs = sum(float(c["contact_force"][0]) for c in contacts)
            info = self.ramp.ramp(
                ep.index,
                len(runner.qpos_path),
                len(runner.path_squeeze),
                metric,
                obs,
                bool(contacts),
                cfg.stage2_after_full_path,
                cfg.free_stage_switch,
            )
            policy.stage, policy.desired_sum_force = self.ramp.stage, self.ramp.desired
            info = dict(info, balance_metric=metric, desired_sum_force=self.ramp.desired)
            floor = self.ramp.desired if contacts else 0.0
        if info["stage"] == 1:
            result = ctrl.ctrl_opt(
                stage=1,
                dt=0.1,
                curr_q_a=qd,
                curr_q_f=q,
                target_q_f=ref,
                desired_sum_force=self.ramp.desired,
                last_dq_a=previous,
                ho_contacts=contacts,
                grasp_matrix=matrix,
                b_use_arm_motion=True,
                b_print_opt_details=False,
            )
        else:
            if info["stage"] == 2:
                ref = ref.copy()
                ref[:6] = qd[:6]
            measured_entry = None
            if phase in ("lift", "place") and self.lift_posture_group == "E":
                measured_entry = ep.hand_posture_reference
                if measured_entry is None:
                    raise ValueError("Group E requires the measured Lift-entry posture")
            result, audit = joint_solve(
                ctrl, qd, q, contacts, com, ref, current, previous, phase, floor, options, measured_entry=measured_entry
            )
            info.update(audit)
        solver = ctrl.r_data["solver_diagnostics"][-1]
        info.update(
            phase=phase,
            nominal_reference=ref,
            solver=solver,
            previous_increment=previous,
            predicted=result["cf"] if solver["accepted"] and contacts else None,
            t_ctrl_opt=time.monotonic() - start,
        )
        return result["q_a"], info


def descent_from_hold(robot: object, side: str, command: np.ndarray, reviewed: dict) -> dict:
    """Join the applied Hold command to the reviewed tilted endpoint on the original clock.

    Preserve vertical speed until the endpoint. Blend the transverse and rotational
    offset away over the original two-second roll, without moving below the goal.
    """
    from scipy.spatial.transform import Rotation
    from ada_grasp_ctrl.robot_environment.model import side_slice

    arm = side_slice(side, arm_only=True)
    q = command.copy()
    start = robot.fk(q, side)
    goal = q.copy()
    goal[arm] = reviewed["arms"][side]["positions_rad"][:6]
    end = robot.fk(goal, side)
    turn = Rotation.from_matrix(end[:3, :3] @ start[:3, :3].T).as_rotvec()
    path = [q]
    elapsed = 0.0
    for dt in reviewed["segment_durations_s"]:
        elapsed += dt
        fraction = min(elapsed / 2.0, 1.0)
        target = start.copy()
        target[:2, 3] += fraction * (end[:2, 3] - start[:2, 3])
        target[2, 3] = max(end[2, 3], start[2, 3] - 0.02 * elapsed)
        target[:3, :3] = Rotation.from_rotvec(fraction * turn).as_matrix() @ start[:3, :3]
        if fraction == 1 and target[2, 3] == end[2, 3]:
            q = goal.copy()
        else:
            q, report = robot.solve_arm_ik(q, side, target)
            if not report["accepted"]:
                raise ValueError(f"Adaptive descent IK failed at {elapsed:.3f} s: {report}")
        path.append(q)
    return planned_stage(
        side, "place", path, reviewed["stage_start_time"], continuous_motion=True, fixed_duration=reviewed["duration_s"]
    )
