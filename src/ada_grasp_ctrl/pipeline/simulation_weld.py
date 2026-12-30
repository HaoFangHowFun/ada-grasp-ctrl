"""Scope a mocap weld to a single simulated approach, without editing live robot state."""

from contextlib import contextmanager
from typing import Iterator

import mujoco as mj
import numpy as np

from ada_grasp_ctrl.motion_planning.palm_approach import ARM


class WristWeld:
    """Drive a private model's flange equality with independently evaluated FK samples."""

    def __init__(self, sim: object, ref: dict) -> None:
        self.sim = sim
        m = sim.model
        self.eq = m.equality("approach_weld").id
        self.target = m.body("approach_mocap").id
        self.wrist = m.body("right_hand_flange").id
        self.mid = m.body_mocapid[self.target]
        if (
            self.mid < 0
            or m.eq_type[self.eq] != mj.mjtEq.mjEQ_WELD
            or (m.eq_obj1id[self.eq], m.eq_obj2id[self.eq]) != (self.target, self.wrist)
            or sim.data.eq_active[self.eq]
        ):
            raise ValueError("Expected an inactive mocap-to-flange weld")
        self.act = sim.actuators[ARM]
        self.gain = m.actuator_gainprm[self.act].copy()
        self.bias = m.actuator_biasprm[self.act].copy()
        self.fk = mj.MjData(m)
        self.end = len(ref["q"]) - 1
        self.ref = ref
        self.release = None
        self.active = False
        self.step_info = {}

    def drive(self, i: int) -> None:
        """Send the target at the end of the upcoming 4 ms interval before step1."""
        if i > self.end:
            return
        m, d = self.sim.model, self.sim.data
        self.fk.qpos[self.sim.qpos] = self.ref["q"][i]
        mj.mj_kinematics(m, self.fk)
        d.mocap_pos[self.mid] = self.fk.xpos[self.wrist]
        d.mocap_quat[self.mid] = self.fk.xquat[self.wrist]
        if i == 0:
            self.active = True
            m.actuator_gainprm[self.act] = 0
            m.actuator_biasprm[self.act] = 0
            d.eq_active[self.eq] = True

    def restore(self) -> None:
        """Re-enable only the reviewed right-arm PD and drop the equality."""
        m, d = self.sim.model, self.sim.data
        d.eq_active[self.eq] = False
        m.actuator_gainprm[self.act] = self.gain
        m.actuator_biasprm[self.act] = self.bias
        self.active = False

    def integrated(self, i: int) -> None:
        """Capture solver diagnostics before any forward refresh or change of mode."""
        m, d = self.sim.model, self.sim.data
        eq = (d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == self.eq)
        forces = d.efc_force[eq].copy()
        if len(forces) != (6 if i <= self.end else 0) or not np.isfinite(forces).all():
            raise FloatingPointError("Unexpected weld constraint rows")
        self.step_info = dict(
            weld_step=bool(d.eq_active[self.eq]),
            arm_force=d.actuator_force[self.act].copy(),
            iterations=int(d.solver_niter.max()),
            eq_force=forces if len(forces) else np.zeros(6),
            qacc=d.qacc.copy(),
            warning_count=int(sum(d.warning.number)),
        )
        if i == self.end:
            # set_target has already written the terminal command for this interval.
            np.testing.assert_array_equal(d.ctrl[self.act], self.ref["q"][-1, ARM])

            def snapshot() -> dict:
                return dict(
                    qpos=d.qpos.copy(),
                    qvel=d.qvel.copy(),
                    ctrl=d.ctrl.copy(),
                    time=d.time,
                    contact_geom=d.contact.geom.copy(),
                    contact_dist=d.contact.dist.copy(),
                    warmstart=d.qacc_warmstart.copy(),
                )

            before = snapshot()
            self.restore()
            after = snapshot()
            for k in before:
                np.testing.assert_array_equal(before[k], after[k])
            self.release = dict(
                before=before,
                after=after,
                weld_before=self.step_info["weld_step"],
                weld_after=bool(d.eq_active[self.eq]),
                pd_restored=bool(
                    np.array_equal(m.actuator_gainprm[self.act], self.gain)
                    and np.array_equal(m.actuator_biasprm[self.act], self.bias)
                ),
            )

    @contextmanager
    def scoped(self) -> Iterator["WristWeld"]:
        """Restore actuator parameters even on cancellation or an early joint stop."""
        try:
            yield self
        finally:
            if self.active:
                self.restore()
