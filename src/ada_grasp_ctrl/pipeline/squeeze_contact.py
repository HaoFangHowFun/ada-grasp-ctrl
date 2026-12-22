"""Simulation-only post-path contact decisions and bounded digit references."""

from dataclasses import asdict, dataclass
from math import isfinite

import numpy as np

from .mpc_episode import object_contact_fingers, required_contact_fingers


@dataclass(frozen=True)
class Decision:
    """One immutable whole-hand observation at a control boundary."""

    reason: str
    full: bool
    legacy: bool
    force_ok: bool
    missing_thumb: bool
    too_few: bool
    expired: bool

    @property
    def lift(self) -> bool:
        return self.reason in ("full", "partial_timeout")


def decide(
    required: frozenset[str], contacting: frozenset[str], side: str, grip: float, target: float, elapsed: float | None
) -> Decision:
    """Test simultaneous digit identities before considering the old count at the deadline."""
    if not all(map(isfinite, [grip, target, elapsed if elapsed is not None else 0])):
        raise ValueError("Invalid squeeze observation")
    full = required <= contacting
    thumb = f"{side}_thumb" not in contacting
    few = len(contacting) < min(3, len(required))
    legacy = not (thumb or few)
    force = grip >= target - 0.25
    expired = elapsed is not None and elapsed >= 2.0 - 1e-9
    if elapsed is None:
        reason = "path"
    elif full and force:
        reason = "full"
    elif expired:
        reason = "partial_timeout" if legacy and force else "failed"
    else:
        reason = "wait"
    return Decision(reason, full, legacy, force, thumb, few, expired)


class SqueezeSearch:
    """One search per episode. All angles use the selected hand's independent joint coordinates."""

    def __init__(
        self,
        strategy: str,
        side: str,
        mode: str,
        names: tuple[str, ...],
        grasp: np.ndarray,
        endpoint: np.ndarray,
        base: np.ndarray,
        ratio: float,
        limits: np.ndarray,
    ) -> None:
        self.strategy = strategy
        self.side = side
        self.required = required_contact_fingers(mode, side)
        self.groups = {
            d: np.array([i for i, n in enumerate(names) if i >= 6 and n.startswith(d + "_")], dtype=int)
            for d in sorted(self.required)
        }
        if not isfinite(ratio) or ratio <= 0 or any(not len(ix) for ix in self.groups.values()):
            raise ValueError("ratio_unresolved")
        self.names = names
        self.limits = limits.copy()
        self.base = base.copy()
        self.ref = base.copy()
        self.direction = (endpoint - grasp) / ratio
        self.initial = {}
        for d, ix in self.groups.items():
            delta = self.direction[ix]
            displacement = base[ix] - grasp[ix]
            r = float(delta @ displacement / (delta @ delta)) if np.linalg.norm(delta) > 1e-12 else ratio
            if not np.allclose(r * delta, displacement, atol=1e-10, rtol=0):
                raise ValueError(f"ratio_unresolved: {d}")
            self.initial[d] = round(r, 12)
        self.ratios = self.initial.copy()
        self.done = None
        self.last_time = None
        self.previous = frozenset()
        self.rows = []
        self.decision = None
        self.rejected = False

    def advance(
        self,
        now: float,
        contacting: frozenset[str],
        grip: float,
        target: float,
        q: np.ndarray,
        torque: np.ndarray,
        caps: np.ndarray,
    ) -> Decision:
        """Inspect the last applied reference and propose at most one update per control tick."""
        if self.last_time is not None and abs(now - self.last_time) < 1e-9:
            return self.decision
        if self.done is None:
            self.done = now
        elapsed = now - self.done
        decision = decide(self.required, contacting, self.side, grip, target, elapsed)
        details = {}
        for digit, ix in self.groups.items():
            old = self.ratios[digit]
            requested = old
            reason = decision.reason
            limit_joint = None
            if digit in contacting:
                reason = "contact"
            elif decision.reason == "wait" and self.strategy == "C":
                requested = old + 0.05
                new = min(2.0, requested)
                direction = self.direction[ix]
                if old > 2.0 + 1e-10:
                    reason = "existing_conflict"
                elif old >= 2.0 - 1e-10:
                    reason = "cap"
                elif np.linalg.norm(direction) <= 1e-12:
                    reason = "zero_direction"
                elif self.rejected:
                    reason = "rejected"
                else:
                    reason = "resume" if digit in self.previous else "advance"
                    for j, step in zip(ix, direction):
                        if abs(step) <= 1e-12:
                            continue
                        bound = self.limits[j, int(step > 0)]
                        if (q[j] - bound) * np.sign(step) >= -1e-10:
                            reason, limit_joint, new = "joint_limit", self.names[j], old
                            break
                        if torque[j] * np.sign(step) >= caps[j] - 1e-8:
                            reason, limit_joint, new = "torque_limit", self.names[j], old
                            break
                        possible = self.initial[digit] + (bound - self.base[j]) / step
                        if possible < new:
                            reason, limit_joint, new = "reference_limit", self.names[j], max(old, possible)
                    if new > old + 1e-12:
                        self.ratios[digit] = new
                        self.ref[ix] = self.base[ix] + (new - self.initial[digit]) * direction
            details[digit] = dict(
                initial=self.initial[digit],
                before=old,
                requested=requested,
                effective=self.ratios[digit],
                status=reason,
                joint=limit_joint,
            )
        self.rows.append(
            dict(
                time_s=now,
                t_done=self.done,
                elapsed=elapsed,
                deadline=self.done + 2,
                required=sorted(self.required),
                contacting=sorted(contacting),
                missing=sorted(self.required - contacting),
                grip_n=grip,
                target_n=target,
                ratios=details,
                reference=self.ref.tolist(),
                **asdict(decision),
            )
        )
        self.last_time = now
        self.previous = contacting
        self.decision = decision
        return decision


def observe_end(executor: object, observation: object, now: float) -> Decision:
    """Read the same validated adapter observation later used by Episode.step."""
    ep = executor.mpc
    trial = executor.trial
    sim = executor.sim
    side = ep.side
    block = trial.block
    contacts = observation.controller_contacts(now)
    if any(c["hand_side"] != side for c in contacts):
        raise ValueError("MPC contact side differs from selected side")
    if ep.search is None:
        cfg = executor.mpc_settings
        ratio = cfg.get("squeeze_reference_ratio", (ep.pose_adjustment or {}).get("squeeze_extrapolate_ratio"))
        if ratio is None and cfg["squeeze_strategy"] == "C":
            raise ValueError("ratio_unresolved: require verified squeeze_reference_ratio")
        if tuple(sim.robot.joint_names[block]) != tuple(ep.names):
            raise ValueError("Adaptive squeeze joint order mismatch")
        if not np.array_equal(ep.runner.robot_adaptor.doa2dof_matrix, np.eye(len(ep.names))):
            raise ValueError("Adaptive squeeze requires independent coordinates")
        base = executor.mpc_records[-1]["diagnostics"]["nominal_reference"]
        ep.search = SqueezeSearch(
            cfg["squeeze_strategy"],
            side,
            ep.completion_mode,
            ep.names,
            ep.runner.path_approach[-1],
            ep.runner.path_squeeze[-1],
            np.asarray(base),
            float(1 if ratio is None else ratio),
            sim.robot.limits[block],
        )
        ep.info["squeeze_search"] = ep.search.rows
    model = sim.model
    act = sim.actuators[block]
    joints = model.actuator_trnid[act, 0]
    caps = np.minimum(
        np.where(model.actuator_forcelimited[act], model.actuator_forcerange[act, 1], np.inf),
        np.where(model.jnt_actfrclimited[joints], model.jnt_actfrcrange[joints, 1], np.inf),
    )
    ep.search.rejected = bool(executor.mpc_records[-1]["diagnostics"].get("solver", {}).get("accepted") is False)
    decision = ep.search.advance(
        now,
        object_contact_fingers(contacts, side),
        float(np.sum([c["contact_force"][0] for c in contacts])),
        ep.controller.policy.final_sum_force,
        sim.configuration()[block],
        sim.data.qfrc_actuator[sim.qvel[block]],
        caps,
    )
    ep.search.rows[-1].update(
        contact_timestamp=observation.timestamp,
        index=ep.index,
        path_length=len(ep.runner.qpos_path),
        applied=sim.targets[block].tolist(),
    )
    return decision
