"""Confirm fixed hand-object overlaps using compiled vertices and convex geometry alone."""

import csv
from concurrent.futures import ProcessPoolExecutor
import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull

from .batch import table
from .frozen import BY_ID, OUT, FrozenScene


def verify(row):
    s = FrozenScene(BY_ID[row["candidate"] + "_" + row["mass_g"]])
    d = mj.MjData(s.sim.model)
    m = s.sim.model
    d.qpos[:56] = s.goal
    d.qpos[56:] = s.pose
    mj.mj_forward(m, d)
    u = d.body("right_hand_flange").xpos - s.pose[:3]
    u /= np.linalg.norm(u)
    # For a terminal violation use an interior point, even if the maximum is at the boundary.
    offset = 30.0 if row["failure"] == "entry" else min(float(row["at_mm"]), 29.9)
    d.qpos[56:59] -= u * offset * 0.001
    # This rigid witness needs collision detection only, with no constraint solve.
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    mj.mj_collision(m, d)
    assert not d.warning.number.any()
    pairs = []
    for c in d.contact:
        a, b = map(int, c.geom)
        if m.geom_bodyid[a] == m.body("object").id:
            a, b = b, a
        if (
            m.geom_bodyid[b] == m.body("object").id
            and m.geom_bodyid[a] in s.sim.hand_body_ids
            and m.body(m.geom_bodyid[a]).name.startswith("right_")
        ):
            pairs.append((-1000 * c.dist, a, b))
    measured, a, b = max(pairs)

    def vertices(g):
        assert m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH
        mesh = m.geom_dataid[g]
        start = m.mesh_vertadr[mesh]
        world = m.mesh_vert[start : start + m.mesh_vertnum[mesh]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        return world[ConvexHull(world).vertices]

    # The least translation that separates two overlapping convex sets is the
    # distance from zero to the boundary of their Minkowski difference.
    x, y = vertices(a), vertices(b)
    hull = ConvexHull((x[:, None, :] - y[None, :, :]).reshape(-1, 3))
    normal = hull.equations[:, :3]
    depth = -1000 * np.max(hull.equations[:, 3] / np.linalg.norm(normal, axis=1))
    cap = 0 if row["failure"] == "entry" else 2
    return dict(
        candidate=row["candidate"],
        mass_g=row["mass_g"],
        at_mm=offset,
        hand_geom=a,
        object_geom=b,
        body=m.body(m.geom_bodyid[a]).name,
        contact_mm=measured,
        hull_mm=depth,
        limit_mm=cap,
        confirmed=depth > cap + 1e-6,
    )


if __name__ == "__main__":
    with (OUT / "rigid_sweep.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["failure"]]
    with ProcessPoolExecutor(4) as pool:
        data = list(pool.map(verify, rows))
    table("hull_check.csv", data)
    print(len(rows), sum(x["confirmed"] for x in data))
