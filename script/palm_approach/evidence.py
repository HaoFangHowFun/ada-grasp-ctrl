"""Independent rigid translation witnesses and reverse-IK convergence diagnostics."""

from concurrent.futures import ProcessPoolExecutor
import mujoco as mj
import numpy as np
from .batch import table
from .frozen import ROWS, FrozenScene, OUT, read


def witness(row):
    s = FrozenScene(row)
    m = s.sim.model
    d = mj.MjData(m)
    d.qpos[:56] = s.goal
    d.qpos[56:] = s.pose
    mj.mj_forward(m, d)
    direction = d.body("right_hand_flange").xpos - s.pose[:3]
    direction /= np.linalg.norm(direction)
    obj = m.body("object").id

    # Only the relative hand-object transform is used. Never edit a source reset or reference.
    def measure(mm):
        d.qpos[56:59] = s.pose[:3] - direction * (mm / 1000)
        # This rigid witness needs collision detection only, with no constraint solve.
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_collision(m, d)
        assert not d.warning.number.any()
        deepest = (0.0, "", "", "")
        for c in d.contact:
            a, b = map(int, c.geom)
            if m.geom_bodyid[a] == obj:
                a, b = b, a
            if m.geom_bodyid[b] != obj or m.geom_bodyid[a] not in s.sim.hand_body_ids:
                continue
            body = m.body(m.geom_bodyid[a]).name
            if body.startswith("right_") and -c.dist * 1000 > deepest[0]:
                deepest = (-c.dist * 1000, body, a, b)
        return deepest

    peak, mm = max(((measure(mm), mm) for mm in np.linspace(0, 30, 301)), key=lambda x: x[0][0])
    result = dict(
        candidate=row["candidate"],
        mass_g=row["mass_g"],
        peak_mm=peak[0],
        at_mm=mm,
        body=peak[1],
        hand_geom=peak[2],
        object_geom=peak[3],
    )
    for offset in [0, 29.9, 30, 30.001, 30.01, 31, 40, 50]:
        result[f"d_{offset}"] = measure(offset)[0]
    result["failure"] = "terminal" if peak[0] > 2.000001 else "entry" if result["d_30"] > 0.000001 else ""
    return result


def retry(row):
    s = FrozenScene(row)
    target = s.robot.fk(s.goal, "right")
    axis = target[:3, 3] - s.pose[:3]
    axis /= np.linalg.norm(axis)
    q = s.goal.copy()
    results = []
    for step in [0.25, 0.1]:
        q = s.goal.copy()
        for i in range(1, round(30 / step) + 1):
            t = target.copy()
            t[:3, 3] += axis * i * step / 1000
            n, info = s.robot.solve_arm_ik(q, "right", t, max_nfev=1000)
            if not info["accepted"] or np.max(abs(n[28:34] - q[28:34])) > 0.5 or i == round(30 / step):
                results.append(
                    dict(
                        candidate=row["candidate"],
                        mass_g=row["mass_g"],
                        step=step,
                        offset=i * step,
                        accepted=info["accepted"],
                        position_mm=info["position_m"] * 1000,
                        angle_rad=info["orientation_rad"],
                    )
                )
                break
            q = n
    for i in [30, 40, 50]:
        t = target.copy()
        t[:3, 3] += axis * i / 1000
        rng = np.random.default_rng(187)
        starts = [s.goal, q, s.start]
        for j in range(12):
            seed = s.goal.copy()
            seed[28:34] = rng.uniform(*s.robot.limits[28:34].T)
            starts.append(seed)
        diag = [s.robot.solve_arm_ik(seed, "right", t, max_nfev=1000)[1] for seed in starts]
        best = min(diag, key=lambda r: np.hypot(10 * r["position_m"], r["orientation_rad"]))
        results.append(
            dict(
                candidate=row["candidate"],
                mass_g=row["mass_g"],
                step="15 seeds",
                offset=i,
                accepted=sum(d["accepted"] for d in diag),
                position_mm=best["position_m"] * 1000,
                angle_rad=best["orientation_rad"],
            )
        )
    return results


if __name__ == "__main__":
    with ProcessPoolExecutor(7) as pool:
        rows = list(pool.map(witness, ROWS))
        table("rigid_sweep.csv", rows)
        for r in rows:
            if r["mass_g"] == "100" and r["failure"]:
                print(r, flush=True)
        ik = [r for r in ROWS if "reverse IK" in read(OUT / "plans" / r["candidate"] / "result.json")["plan"]["error"]]
        results = sum(pool.map(retry, ik), [])
        table("ik_retry.csv", results)
        print(len(rows), len(results))


def reach(row):
    """Necessary reach bound from fixed J2, constant J2-J3 and J3-J6 lengths."""
    s = FrozenScene(row)
    m = s.sim.model
    d = mj.MjData(m)
    indices = [m.joint(f"right_J{i}").id for i in (2, 3, 4, 5, 6)]

    def dimensions(q):
        d.qpos[:56] = q
        mj.mj_kinematics(m, d)
        a, b, h, c, e = d.xanchor[indices]
        np.testing.assert_allclose(b, h, atol=1e-12)
        # J4 is collinear with J3-J5. J5 rotates around J5-J6.
        np.testing.assert_allclose(np.cross(c - b, d.xaxis[indices[2]]), 0, atol=1e-10)
        np.testing.assert_allclose(np.cross(e - c, d.xaxis[indices[3]]), 0, atol=1e-10)
        np.testing.assert_allclose((c - b) @ (e - c), 0, atol=1e-10)
        return np.r_[a, np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(e - c)]

    ref = dimensions(s.start)
    np.testing.assert_allclose(dimensions(s.goal), ref, atol=1e-10)
    limit = ref[3] + np.hypot(ref[4], ref[5])
    vec = d.xanchor[indices[-1]] - ref[:3]
    direction = d.body("right_hand_flange").xpos - s.pose[:3]
    direction /= np.linalg.norm(direction)
    projection = vec @ direction
    max_offset = np.sqrt(projection**2 + limit**2 - vec @ vec) - projection
    return dict(
        candidate=row["candidate"],
        mass_g=row["mass_g"],
        limit_mm=1000 * limit,
        max_offset_bound_mm=1000 * max_offset,
        **{f"excess_{mm}_mm": 1000 * (np.linalg.norm(vec + direction * mm / 1000) - limit) for mm in (30, 40, 50)},
    )


if __name__ == "__main__":
    table("reach.csv", [reach(r) for r in ik])
