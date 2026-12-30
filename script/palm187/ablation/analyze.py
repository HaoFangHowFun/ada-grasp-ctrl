"""Read-only processing of recorded trajectories, no simulated steps."""

import sys
import csv
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "output/rotation_ablation_01"
out = D / "analysis"
prior = ROOT.parent / "palm187_overgrip/output/palm187_liftoff_diagnosis_01"
sys.path.insert(0, str(prior))
from check import models, sha, read, finger, digits, mj  # noqa: E402


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def write(name, rs):
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rs[0]))
        w.writeheader()
        for r in rs:
            w.writerow({k: round(float(x), 9) if isinstance(x, (float, np.floating)) else x for k, x in r.items()})


def norm(x):
    return np.linalg.norm(x, axis=-1)


def mat(q):
    return Rotation.from_quat(q[..., [1, 2, 3, 0]]).as_matrix()


def dot(x, y):
    return np.sum(x * y, axis=-1)


def mv(m, x):
    return np.einsum("...ij,...j->...i", m, x)


def tr(m):
    return m.swapaxes(-2, -1)


def rv(m):
    return Rotation.from_matrix(m).as_rotvec()


def track(rec):
    root = Path(rec["path"])
    group = rec["group"]
    name = rec["pair"]
    p = dict(object=name.split("_")[0], mass_g=int(name.split("_")[-1]))
    trl = read(root / "trial.json")
    done = read(root / "done.json")
    case = read(root / "case.json")
    assert case["fingerprint"] == done["fingerprint"] == trl["fingerprint"]
    for f, h in done["sha256"].items():
        assert sha(root / f) == h
    model = models / (p["object"] + ".mjb")
    assert sha(model) == case["model"]
    m = mj.MjModel.from_binary_path(str(model))
    b = m.body("object")
    z = dict(np.load(root / "replay.npz"))
    c = dict(np.load(root / "contacts.npz"))
    i = np.flatnonzero(z["phase"] == "lift")[0] - 1
    s = np.flatnonzero(z["phase"] == "squeeze")[0] - 1
    n = len(z["phase"])
    off = rec["transition"]["first"] if rec["transition"] else i
    t = np.arange(-i, n - i) / 250
    rel = z["relative_palm"]
    r = rel[:, :3, :3]
    x = 1000 * rel[:, :3, 3]
    ro = mat(z["object_q"][:, 3:])
    rp = ro @ tr(r)
    com = z["object_q"][:, :3] + mv(ro, b.ipos)
    vel = np.vstack((np.zeros(3), rv(r[1:] @ tr(r[:-1])) * 250))
    speed = np.degrees(norm(vel))
    # contacts at step j are evaluated before integration of frame j
    bodies = m.geom_bodyid[c["geom"]]
    ids = np.repeat(np.arange(n), np.diff(c["offsets"]))
    mask = (bodies == b.id).any(1) & (ids >= s) & (c["wrench"][:, 0] > 0)
    j = ids[mask]
    pair = bodies[mask]
    other = pair.sum(1) - b.id
    nam = [m.body(k).name for k in range(m.nbody)]
    lut = np.array([finger(k) if k.startswith("right_") else 6 if k == "simulation_table" else -1 for k in nam])
    f = lut[other]
    assert min(f) >= 0
    wrench = c["wrench"][mask] * np.where(pair[:, 1:] == b.id, 1, -1)
    frame = c["frame"][mask].reshape(-1, 3, 3)
    fn = frame[:, 0] * wrench[:, 0, None]
    ft = mv(tr(frame[:, 1:]), wrench[:, 1:3])
    twist = mv(tr(frame), wrench[:, 3:])
    arm = c["position"][mask] - com[j - 1]
    torque = np.zeros((n, 7, 3, 3))
    forces = np.zeros((n, 7, 2))
    fc = np.zeros((n, 7, 3))
    np.add.at(torque, (j, f), 1000 * np.stack((np.cross(arm, fn), np.cross(arm, ft), twist), axis=1))
    np.add.at(forces, (j, f), np.stack((norm(fn), norm(ft)), axis=1))
    np.add.at(fc, (j, f), fn + ft)
    np.testing.assert_allclose(forces[s:, :6, 0], z["normal_n"][s:], atol=1e-5)
    np.testing.assert_allclose(fc[s:, :6, 2].sum(1), z["hand_fz"][s:], atol=1e-5)
    net = torque.sum((1, 2))
    forceonly = torque[:, :6, :2].sum((1, 2))
    # Euler equation in body coordinates, with inertia scaled as in the archived trials
    M = mat(b.iquat)
    mass = p["mass_g"] / 1000
    inertia = M @ np.diag(b.inertia * mass / b.mass[0]) @ M.T
    w = z["qvel"][:-1, -3:]
    alpha = z["qacc"][1:, -3:]
    expected = 1000 * mv(ro[:-1], mv(inertia, alpha) + np.cross(w, mv(inertia, w)))
    err = norm(expected[s - 1 :] - net[s:])
    assert err.max() < 1e-3, (p["pair"], group, np.percentile(err, [50, 95, 100]), net[off], expected[off - 1])
    t0 = z["time_s"][i]
    ts = rec["transition"]
    k = ts["index"] if ts else i

    def frame(sec):
        return round((sec - t0) * 250) + i

    # Include all hand-object contact depths, even unloaded contacts.
    ho = (bodies == b.id).any(1) & ((lut[bodies] >= 0) & (lut[bodies] < 6)).any(1)
    depth = np.max(-1000 * c["dist"][ho], initial=0.0)
    limited = m.jnt_limited.astype(bool)
    pos = z["qpos"][:, m.jnt_qposadr[limited]]
    lo, hi = m.jnt_range[limited].T
    over = np.degrees(np.maximum(pos - hi, lo - pos))
    ij = np.unravel_index(np.argmax(over), over.shape)
    status = dict(
        pair=name,
        group=group,
        source=group,
        confirmed=int(bool(ts)),
        first_s=t[off] if ts else None,
        switch_s=t[k] if ts else None,
        switch_S=ts["S"] if ts else None,
        lift=trl["lift_ok"],
        hold=trl["hold_ok"],
        strict=trl["v5_clean"],
        reason=trl["reason"],
        end=t[-1],
        drop=int(trl["reason"] in ("drop", "drop_after_liftoff") or trl["drop_after_30mm"]),
        loss=trl["grip_loss"],
        collision=int("collision" in trl["reason"]),
        joint=int("joint_limit" in trl["reason"]),
        overshoot_deg=max(0.0, over.max()),
        max_joint=m.joint(int(np.flatnonzero(limited)[ij[1]])).name if over.max() > 0 else "",
        penetration_mm=depth,
        deep=int(depth > 10),
        solver=trl["solver_degraded"],
        checked_frames=rec["checked"],
        arm_match_frames=rec["common"],
        max_torque_error=err.max(),
        path=str(root),
    )
    assert ts or not status["strict"]
    if not ts:
        return status
    assert k == off + 24
    np.testing.assert_array_equal(z["table_contacts"][off : k + 1], np.zeros(25))
    dc = np.vstack((np.zeros(22), np.degrees(np.diff(z["command"][:, 34:], axis=0))))
    dr = np.vstack((np.zeros(22), np.degrees(np.diff(z["qpos"][:, 34:56], axis=0))))
    if group == "B":
        assert not dc[k + 1 :].any()
    vals = {key: np.full(n, np.nan) for key in ["target", "base", "slip", "pred", "predtau"]}
    dec = [v["diagnostics"] for v in read(root / "mpc_episode.json")["steps"] if "load_ref" in v["diagnostics"]]
    for v in dec:
        left = frame(v["time_s"])
        assert v["wrench_origin"] == "COM"
        if left >= n - 1:
            continue
        assert v["predicted"] is not None
        for key, value in zip(
            vals,
            [
                v["fmin"],
                v["base"],
                v["slip_n"],
                sum(v["predicted"][::3]),
                norm(np.array(v["predicted_wrench"][3:])) * 10,
            ],
        ):
            vals[key][left + 1 : left + 26] = value
    assert all(np.isfinite(v[i + 1 :]).all() for v in vals.values())
    assert vals["slip"][k] == ts["S"]
    if group == "C":
        assert (vals["slip"][k:] == ts["S"]).all()
    np.testing.assert_allclose(vals["target"][i + 1 :], (vals["base"] + vals["slip"])[i + 1 :])
    angles = np.degrees(norm(rv(r @ r[k].T)))
    distances = norm(x - x[k])
    vertical = np.r_[0, -np.cumsum(dot(np.diff(x, axis=0), 0.5 * (rp[1:, 2] + rp[:-1, 2])))]
    vertical -= vertical[k]
    slips = np.array([frame(h["time_s"]) for h in read(root / "events.json") if h["kind"] == "slip"])
    raises = np.flatnonzero(np.diff(vals["slip"]) > 0)
    gc = norm(dc)
    status.update(
        final_S=vals["slip"][-1],
        post_slips=int(sum(slips > k)),
        post_raises=int(sum(raises >= k)),
        peak_angle=angles[k:].max(),
        peak_down=vertical[k:].max(),
        end_angle=angles[-1],
        end_grip=z["grip"][-1],
        end_down=vertical[-1],
        command_after=gc[k + 1 :].sum(),
        post_grip_min=z["grip"][k + 1 :].min(),
    )
    # Preserve all time samples, including failed trajectories.
    np.savez_compressed(
        out / (rec["id"] + ".npz"),
        i=i,
        k=k,
        t=t,
        first=off,
        angles=angles,
        dist=distances,
        down=vertical,
        speed=speed,
        fn=forces[:, :6, 0],
        ft=forces[:, :6, 1],
        finger_torque=torque[:, :6].sum(2),
        net=norm(net),
        actual=z["grip"],
        slips=slips,
        raises=raises,
        command=z["command"][:, 34:],
        **vals,
    )
    bounds = [("switch", k, k + 1), ("post", k + 1, n), ("first500", k + 1, min(n, k + 126))]
    if trl["lift_frames"] == 1250:
        bounds.extend([("lift", k + 1, i + 1251), ("lift_end", i + 1126, i + 1251)])
    if trl["hold_frames"] == 500:
        bounds.extend([("hold", i + 1251, i + 1751), ("hold_end", i + 1626, i + 1751)])
    for stage, left, h in bounds:
        sl = slice(left, h)
        key = dict(pair=name, group=group, stage=stage, common=int(name in shared), strict=status["strict"])

        def mean(a: np.ndarray) -> float:
            return float(np.mean(a[sl]))

        stat = dict(
            **key,
            seconds=(h - left) / 250,
            angle=mean(angles),
            peak=angles[sl].max(),
            rotation_path=speed[sl].sum() / 250,
            omega=mean(speed),
            displacement=mean(distances),
            peak_dist=distances[sl].max(),
            down=mean(vertical),
            max_down=vertical[sl].max(),
            actual=mean(z["grip"]),
            **{kk: mean(v) for kk, v in vals.items()},
            excess=mean(z["grip"] - vals["target"]),
            command_path=gc[sl].sum(),
            joint_path=norm(dr[sl]).sum(),
            net=mean(norm(net)),
            point=mean(norm(forceonly)),
            direct=mean(norm(torque[:, :6, 2].sum(1))),
            slips=sum((slips >= left) & (slips < h)),
        )
        stats.append(stat)
        for u, slot in enumerate([slice(0, 5), slice(5, 9), slice(9, 13), slice(13, 17), slice(17, 22)]):
            total = torque[:, u].sum(1)
            fingers.append(
                dict(
                    **key,
                    digit=digits[u],
                    normal=mean(forces[:, u, 0]),
                    tangent=mean(forces[:, u, 1]),
                    cmd=norm(dc[sl, slot]).sum(),
                    joint=norm(dr[sl, slot]).sum(),
                    tau=mean(norm(total)),
                    tauN=mean(norm(torque[:, u, 0])),
                    tauT=mean(norm(torque[:, u, 1])),
                    direct=mean(norm(torque[:, u, 2])),
                    tx=mean(total[:, 0]),
                    ty=mean(total[:, 1]),
                    tz=mean(total[:, 2]),
                )
            )
    return status


def safe_write(name, rs):
    keys = {k: None for r in rs for k in r}
    write(name, [dict(keys, **r) for r in rs])


if __name__ == "__main__":
    rep = read(D / "run_report.json")["results"]
    names = sorted(set(v["pair"] for v in rep))
    shared = {name for name in names if sum(r["strict"] for r in rep if r["pair"] == name) == 3}
    fingers = []
    stats = []
    summ = []
    assert len(names) == 25
    for r in rep:
        row = track(r)
        summ.append(row)
        if not row["confirmed"]:
            assert r["group"] == "A"
            for g in "BC":
                summ.append(dict(row, group=g))
    assert len(summ) == 75
    for r in summ:
        r["common"] = int(r["pair"] in shared)
    safe_write("outcomes", summ)
    write("windows", stats)
    write("fingers", fingers)
    print("common", len(shared), "strict", [(g, sum(x["strict"] for x in summ if x["group"] == g)) for g in "ABC"])
    print("excluded", set(names) - shared)
