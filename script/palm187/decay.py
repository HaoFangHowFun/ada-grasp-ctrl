"""Opt-in Palm187 simulation experiment. Native sensing and load memory are inherited."""

from ada_grasp_ctrl.pipeline.mpc_episode import object_contact_fingers
from ada_grasp_ctrl.pipeline.native_adaptive import Memory, target

DESIGN = dict(
    tolerance_n=0.25,
    dwell_s=0.5,
    decrement_n=0.5,
    slip_increment_n=2.0,
    slip_cap_n=20.0,
    contact="loaded right thumb plus at least two other loaded digits",
    sample="250 Hz against held demand, 10 Hz against current pre-update demand",
    reset="any pending or fired track, invalid opposition or force shortfall beyond tolerance",
)


class DecayMemory(Memory):
    """Keep native event handling intact and reduce only S after continuous stability."""

    def __init__(self, feedback: object, goal: float, mu: float) -> None:
        super().__init__(goal, mu=mu)
        self.feedback = feedback
        self.since = None
        self.held = None
        self.breaks = 0

    def observe_gate(self, now: float, tracks: list, demand: float) -> tuple:
        """Evaluate the same opposition and force checks as adaptive grasp readiness."""
        fingers = object_contact_fingers(self.feedback.last, "right")
        valid = "right_thumb" in fingers and len(fingers) >= 3
        sufficient = bool(self.feedback.grip >= demand - DESIGN["tolerance_n"])
        signal = any(t.pending or t.fired for t in tracks)
        if signal or not valid or not sufficient:
            self.breaks += int(self.since is not None)
            self.since = None
        elif self.since is None:
            self.since = now
        return valid, sufficient, signal

    def sample(self, now: float, tracks: list, load: float) -> None:
        """Also reset on brief faults between controller decisions."""
        super().sample(now, tracks, load)
        if self.held is not None:
            self.observe_gate(now, tracks, self.held)

    def decision(self, now: float, tracks: list, fz: float) -> dict:
        """Use the pre-decay target for eligibility. A signal blocks decay even at the cap."""
        if self.last is not None and abs(now - self.last) < 1e-9:
            return self.info
        previous = self.slip
        demand = target(fz, self.snapshot, previous, self.goal, mu=self.mu)
        valid, sufficient, signal = self.observe_gate(now, tracks, demand)
        elapsed = now - self.since if self.since is not None else 0.0
        info = super().decision(now, tracks, fz)
        eligible = not signal and elapsed >= DESIGN["dwell_s"] - 1e-9
        if signal:
            # Native Memory only guards the pre-increment value. Decay permits fractional S.
            self.slip = min(previous + DESIGN["slip_increment_n"], DESIGN["slip_cap_n"])
            self.events[-1]["slip"] = self.slip
        elif eligible:
            self.slip = max(0.0, self.slip - DESIGN["decrement_n"])
        mode = "retain"
        if signal:
            mode = "raise" if info["raised"] else "cap"
        elif eligible:
            mode = "decay" if previous > 0 else "zero"
        self.held = info["base"] + self.slip
        info.update(
            slip_n=self.slip,
            cap_hit=self.slip == 20.0,
            decay_mode=mode,
            decay_eligible=eligible,
            stable_s=elapsed,
            stable_resets=self.breaks,
            opposed=valid,
            grip_ok=sufficient,
            pre_update_target=demand,
            previous_slip_n=previous,
        )
        return info
