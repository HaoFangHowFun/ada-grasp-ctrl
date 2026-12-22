"""Copy state only. Never invoke dynamics or collision detection."""

from collections import defaultdict
import numpy as np
import mujoco as mj
from ada_grasp_ctrl.pipeline.load_feedback import material_velocity


class Probe:
    def __init__(self):
        self.frames = defaultdict(list)
        self.points = defaultdict(list)
        self.offsets = [0]
        self.pre = None

    def begin(self, d):
        self.pre = dict(start=d.time, q0=d.qpos.copy(), v0=d.qvel.copy(), u0=d.ctrl.copy())

    def capture(self, t):
        d, m = t.sim.data, t.sim.model
        if self.pre is None:
            self.begin(d)
        row = dict(
            self.pre, end=d.time, nefc=d.nefc, warnings=d.warning.number.copy(), lastinfo=d.warning.lastinfo.copy()
        )
        for k in (
            "geom_xpos geom_xmat xpos xmat xipos qpos qvel ctrl actuator_force qfrc_actuator "
            "qfrc_constraint solver_niter qacc xfrc_applied qfrc_applied"
        ).split():
            row[k] = getattr(d, k).copy()
        for k, v in row.items():
            self.frames[k].append(v)
        tracks = {c["contact_id"]: c["track"].key for c in t.last}
        for i in range(d.ncon):
            c = d.contact[i]
            a = c.efc_address
            w = np.zeros(6)
            if a >= 0:
                mj.mj_contactForce(m, d, i, w)
            v1, v2 = [material_velocity(m, d, int(b), c.pos) for b in m.geom_bodyid[c.geom]]
            point = dict(cid=i, track=tracks.get(i, -1), wrench=w, v1=v1, v2=v2, rel=c.frame.reshape(3, 3) @ (v2 - v1))
            for k in (
                "geom pos frame dist includemargin exclude efc_address dim friction solref solimp solreffriction"
            ).split():
                v = getattr(c, k)
                point[k] = v.copy() if isinstance(v, np.ndarray) else v
            for k in "efc_vel efc_aref efc_pos efc_state efc_force efc_R".split():
                point[k] = getattr(d, k)[a] if 0 <= a < d.nefc else np.nan
            for k, v in point.items():
                self.points[k].append(v)
        self.offsets.append(self.offsets[-1] + d.ncon)

    def save(self, path):
        np.savez_compressed(path, offsets=self.offsets, **self.frames, **self.points)
