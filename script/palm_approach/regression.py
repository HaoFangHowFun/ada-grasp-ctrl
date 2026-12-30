"""Reproduce the archived support queries and inject real overlap in private planning data."""

import csv
import mujoco as mj
import numpy as np
from .batch import table
from .frozen import AUDIT, BY_ID, FrozenScene


def inspect(row):
    s = FrozenScene(BY_ID[row["id"].removesuffix("_C")])
    q = s.checker
    m, d = s.sim.model, s.sim.data
    obj = int(row["geom"])
    floor = m.geom("simulation_table_surface").id
    pair = tuple(sorted([obj, floor]))
    allowed = bool(
        (m.geom_contype[obj] & m.geom_conaffinity[floor]) or (m.geom_contype[floor] & m.geom_conaffinity[obj])
    )
    assert allowed == bool(int(row["mask_match"])) == (pair in q.table_pairs)
    raw = mj.mj_geomDistance(m, d, *pair, 0.01, None) * 1000
    mesh = m.geom_dataid[obj]
    start = m.mesh_vertadr[mesh]
    vertices = m.mesh_vert[start : start + m.mesh_vertnum[mesh]] @ d.geom_xmat[obj].reshape(3, 3).T + d.geom_xpos[obj]
    normal = d.geom_xmat[floor].reshape(3, 3)[:, 2]
    gap = ((vertices - d.geom_xpos[floor]) @ normal - m.geom_size[floor, 2]).min() * 1000
    assert raw < -2 and gap > 0 and not any(tuple(sorted(c.geom)) == pair for c in d.contact)
    np.testing.assert_allclose(
        [raw, gap], [float(row["raw_geom_distance_mm"]), float(row["lowest_vertex_mm"])], atol=1e-8
    )
    s.check_support()
    before = q.query(s.start)
    if allowed:
        np.testing.assert_allclose(before.support[pair] * 1000, gap, atol=1e-8)
    pose = q.pose.copy()
    pose[:3, 3] -= 0.006 * normal
    q.configure(s.start, "approach", pose)
    after = q.query(s.start)
    real = [c for c in q.data.contact if tuple(sorted(c.geom)) in q.table_pairs and c.dist < -0.002]
    assert real and any(r["category"] == "object_table" for r in after.forbidden)
    np.testing.assert_array_equal(s.pose, d.qpos[56:])
    return dict(
        id=row["id"],
        mask=allowed,
        old_mm=raw,
        vertex_gap_mm=gap,
        contacts=0,
        support_mm=-1000 * min(before.support.values()),
        rejected_reference=bool(before.forbidden),
        injected_depth_mm=-1000 * min(c.dist for c in real),
        rejected_overlap=True,
    )


if __name__ == "__main__":
    with (AUDIT / "support_check.csv").open() as f:
        rows = [inspect(r) for r in csv.DictReader(f)]
    assert len(rows) == 10
    table("support_regression.csv", rows)
    print("10/10 archived false rejections resolved, 10/10 injected real penetrations rejected")
