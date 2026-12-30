"""Read-only processing of recorded trajectories, no simulated steps."""

import sys
import csv
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "output/palm187_hold200_01"
out = D / "analysis"
prior = ROOT.parent / "palm187_overgrip/output/palm187_liftoff_diagnosis_01"
sys.path.insert(0, str(prior))
from check import models, sha, read, finger, digits, mj, fk, motion  # noqa: E402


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
    p = dict(object=rec["key"], mass_g=int(name.split("_")[-1]))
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
    status.update(mass=rec["mass"], obj=rec["key"], mode=rec["mode"], common=int(name in shared))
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
        for key, value in zip(
            vals,
            [
                v["fmin"],
                v["base"],
                v["slip_n"],
                sum(v["predicted"][::3]) if v["predicted"] is not None else np.nan,
                norm(np.array(v["predicted_wrench"][3:])) * 10 if v["predicted"] is not None else np.nan,
            ],
        ):
            vals[key][left + 1 : left + 26] = value
    assert all(np.isfinite(v[i + 1 :]).all() for v in list(vals.values())[:3]), name
    assert vals["slip"][k] == ts["S"]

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
    events = read(root / "events.json")
    slip_diag(m, z, c, i, events, k, status, frame)
    status.update(delta_S=vals["slip"][-1] - vals["slip"][k], post_duration=(n - k - 1) / 250)
    cmd = np.full(n, np.nan)
    costs = {int(v["index"]): v for v in rows(root / "objectives.csv")}
    intervals = {frame(float(v["time_s"])): v for v in rows(root / "decisions.csv") if v["phase"] in ["lift", "hold"]}
    for v in dec:
        j = frame(v["time_s"])
        h = intervals[j]
        if j >= n:
            continue
        if v["predicted"] is None:
            status["no_prediction"] = status.get("no_prediction", 0) + 1
            continue
        opt = np.array(v["bounded_command"])[6:]
        req = np.degrees(opt - z["command"][j, 34:])
        cmd[j] = norm(req)
        if j < k:
            continue
        row = costs[int(h["solve_end"]) - 1]
        assert row["solver"] == "load_adaptive"

        def value(key):
            return float(row.get(key) or 0)

        fn = norm(np.array(v["predicted_wrench"][:2])) ** 2 + norm(np.array(v["predicted_wrench"][3:])) ** 2
        prev = slice(max(k, j - 24), j + 1)
        da = np.degrees(norm(rv(r[prev] @ r[j].T))).max()
        dx = norm(x[prev] - x[j]).max()
        stable = int(j - k >= 25 and da <= 0.1 and dx <= 0.1)
        diag = dict(
            pair=name,
            group=group,
            mass=rec["mass"],
            obj=rec["key"],
            common=int(name in shared),
            strict=trl["v5_clean"],
            time=t[j],
            phase=v["phase"],
            stable=stable,
            prev_angle=da,
            prev_mm=dx,
            proposed=norm(req),
            executed=norm(np.degrees(z["command"][min(n - 1, j + 25), 34:] - z["command"][j, 34:])),
            T=v["fmin"],
            F=z["grip"][j],
            S=v["slip_n"],
            P=sum(v["predicted"][::3]),
            deficit=max(0, v["fmin"] - z["grip"][j]),
            solve_id=int(h["solve_end"]) - 1,
            objective=value("objective"),
            wrench=fn,
            equal=value("force_combined") - fn,
            arm=value("arm"),
            increment=value("increment"),
            smooth=value("smooth"),
            grip=value("grip"),
            tangential=value("tangential"),
            posture=value("posture_actual"),
            hand=value("hand"),
            accepted=int(row["accepted"]),
        )
        assert (
            abs(
                sum(
                    diag[a]
                    for a in ["wrench", "equal", "arm", "increment", "smooth", "grip", "tangential", "posture", "hand"]
                )
                - diag["objective"]
            )
            < 1e-5
        )
        for u, slot in enumerate([slice(0, 5), slice(5, 9), slice(9, 13), slice(13, 17), slice(17, 22)]):
            diag[digits[u]] = norm(req[slot])
        commands.append(diag)
    status["mpc_sum"] = np.nansum(cmd[k:])
    status["mpc_avg"] = np.nanmean(cmd[k:]) if np.isfinite(cmd[k:]).any() else None
    status["osc100"] = np.degrees(norm(rv(r[k + 25 :] @ tr(r[k:-25])))).mean() * 10 if n > k + 25 else None
    frames = np.arange(k, n - 1)
    if len(frames) > 100:
        from scipy.signal import periodogram

        freq, ps = periodogram(vel[k + 1 :], fs=250, axis=0)
        powers = ps.sum(1)
        status["peak_hz"] = freq[np.argmax(powers)]
        status["high_fraction"] = powers[freq >= 20].sum() / max(1e-20, powers.sum())
        status["high_rms"] = np.degrees(np.sqrt(powers[freq >= 20].sum() * 250 / len(frames)))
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
        proposal=cmd,
        slips=slips,
        raises=raises,
        command=z["command"][:, 34:],
        **vals,
    )
    bounds = [("switch", k, k + 1), ("post", k + 1, n), ("first500", k + 1, min(n, k + 126))]
    if trl["lift_frames"] == 1250:
        bounds.extend([("lift", i + 1, i + 1251), ("air_lift", k + 1, i + 1251), ("lift_end", i + 1126, i + 1251)])
    if trl["hold_frames"] == 500:
        bounds.extend([("hold", i + 1251, i + 1751), ("hold_end", i + 1626, i + 1751)])
    if trl["hold_frames"] == 500:
        bounds.append(("carry", i + 1, i + 1751))
    for stage, left, h in bounds:
        if h <= left:
            continue
        sl = slice(left, h)
        key = dict(
            pair=name,
            group=group,
            mass=rec["mass"],
            obj=rec["key"],
            stage=stage,
            common=int(name in shared),
            strict=status["strict"],
        )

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
            peak_force=z["grip"][sl].max(),
            integral=z["grip"][sl].sum() / 250,
            **{kk: mean(v) if np.isfinite(v[sl]).all() else None for kk, v in vals.items()},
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


def contacts(m, z, c, i):
    d = mj.MjData(m)
    obj = m.body("object").id
    bodies = m.geom_bodyid[c["geom"]]
    j = np.repeat(np.arange(len(z["time_s"])), np.diff(c["offsets"])) - i
    mask = (bodies == obj).any(1) & (j >= 0) & (c["wrench"][:, 0] > 1e-6)
    j = j[mask]
    b = bodies[mask].sum(1) - obj
    names = [m.body(k).name for k in range(m.nbody)]
    lut = np.array([finger(s) if s.startswith("right_") else -1 for s in names])
    sel = lut[b] >= 0
    j, b = j[sel], b[sel]
    f = lut[b]
    n = c["wrench"][mask, 0][sel]
    pt = c["position"][mask][sel]
    frame = c["frame"][mask][sel].reshape(-1, 3, 3)
    palm = m.body("right_hand_C_MC").id
    links, idx = np.unique(np.r_[b, palm, obj], return_inverse=True)
    vel = np.empty(((len(z["time_s"]) - i), len(links), 6))
    origin = vel[:, :, :3].copy()
    for h in range((len(z["time_s"]) - i)):
        fk(m, d, z, i + h - 1)
        vel[h] = d.cvel[links]
        origin[h] = d.subtree_com[m.body_rootid[links]]

    def v(k):
        a = vel[j, k]
        return a[:, 3:] + np.cross(a[:, :3], pt - origin[j, k])

    vf, vp, vo = v(idx[:-2]), v(idx[-2]), v(idx[-1])
    diff = vf - vo
    tan = diff - (diff * frame[:, 0]).sum(1)[:, None] * frame[:, 0]
    sp = np.linalg.norm(tan, axis=1) * 1000
    direction = tan / np.maximum(sp[:, None] * 1e-3, 1e-14)
    center = z["object_q"][i + j - 1, :3]
    trans = vp - vo - np.cross(vel[j, idx[-2], :3] - vel[j, idx[-1], :3], pt - center)

    def proj(u):
        return (u * direction).sum(1) * 1000

    # Check the vectorized expression against the original material velocity formula.
    for ll in np.arange(0, len(j), 73):
        fk(m, d, z, i + j[ll] - 1)
        direct = motion(m, d, b[ll], pt[ll]) - motion(m, d, obj, pt[ll])
        np.testing.assert_allclose(diff[ll], direct, atol=1e-10)
        np.testing.assert_allclose(sp[ll], np.linalg.norm(frame[ll, 1:] @ direct) * 1000, atol=1e-8)
    parts = np.column_stack(
        [sp, proj(vf - vp), proj(trans), proj(vp - vo - trans), trans[:, 2] * direction[:, 2] * 1000, n]
    )
    np.testing.assert_allclose(parts[:, 0], parts[:, 1:4].sum(1), atol=1e-7)
    from collections import defaultdict

    lookup = defaultdict(list)
    for jj, pair, val in zip(j, c["geom"][mask][sel], parts):
        lookup[jj, tuple(sorted(pair))].append(val)
    N = np.zeros(((len(z["time_s"]) - i), 6))
    V = N.copy()
    C = N.astype(int)
    np.add.at(N, (j, f), n)
    np.add.at(C, (j, f), 1)
    np.maximum.at(V, (j, f), sp)
    np.testing.assert_allclose(N, z["normal_n"][i:], atol=1e-8)
    V[C == 0] = np.nan
    return V, N, C, lookup


def slip_diag(m, z, c, i, events, k, status, frame):
    """Compare recorded threshold crossings to material velocities at the archived contacts."""
    V, N, C, lookup = contacts(m, z, c, i)
    geom = {item["track"]: tuple(sorted(item["pair"])) for item in events if item["kind"] == "new_contact"}
    loss = {item["track"]: frame(item["time_s"]) for item in events if item["kind"] == "lost_contact"}
    # Take the union of qualifying 4 ms samples, including the debounce portion.
    exposure = np.zeros((len(z["time_s"]), 6), bool)
    for h in events:
        if h["kind"] != "slip":
            continue
        j = frame(h["time_s"])
        if j < i + 8:
            continue
        pair = geom[h["track"]]
        link = next(m.body(v).name for v in m.geom_bodyid[list(pair)] if m.body(v).name.startswith("right_"))
        digit = finger(link)

        def eligible(u):
            return [v for v in lookup[u - i, pair] if v[0] > 5]

        matches = [eligible(u) for u in range(j - 7, j + 1)]
        assert all(matches), (status["pair"], j, h)
        unique = all(len(v) == 1 for v in matches)
        end = j + 1
        while end < min(len(V) + i, loss.get(h["track"], len(V) + i)) and eligible(end):
            end += 1
        exposure[j - 7 : end, digit] = True
        if j <= k:
            continue
        means = np.mean([v[0] for v in matches], 0)
        ev = dict(
            pair=status["pair"],
            group=status["group"],
            common=status["common"],
            digit=digits[digit],
            id=h["track"],
            time=(j - i) / 250,
            full_air=int(j - 8 >= k),
            unique=int(unique),
            duration=(end - j + 7) * 0.004,
            source=["finger", "translation", "rotation"][np.argmax(means[1:4])] if unique else "ambiguous",
        )
        for colname, value in zip(["speed", "finger", "translation", "rotation", "vertical", "normal"], means):
            ev[colname] = value if unique else None
        detections.append(ev)
    status["above_duration"] = exposure[k + 1 :].any(1).sum() * 0.004
    status["fast_duration"] = (V[k + 1 - i :] > 5).any(1).sum() * 0.004
    for u, key in enumerate(digits):
        status[key + "_events"] = sum(r["digit"] == key for r in detections)
        status[key + "_seconds"] = exposure[k + 1 :, u].sum() * 0.004


def reduce_one(r):
    global commands, fingers, stats, detections, shared
    shared = {r["pair"]} if r["A_ok"] and r["B_ok"] else set()
    result = []
    for g in "AB" if r["switch"] else "A":
        commands = []
        fingers = []
        stats = []
        detections = []
        rec = dict(
            r,
            path=r[g],
            id=r["pair"] + "_" + g,
            group=g,
            checked=r.get("checked", 0),
            common=r.get("common_arm", 0),
            transition=dict(first=r["switch"] - 24, index=r["switch"], S=r["S"]) if r["switch"] else None,
        )
        try:
            status = track(rec)
        except Exception as ex:
            raise RuntimeError(rec["id"]) from ex
        assert status["strict"] == r[g + "_ok"]
        result.append((status, stats, fingers, detections, commands))
        if not r["switch"]:
            result.append((dict(status, group="B"), [], [], [], []))
    return result


if __name__ == "__main__":
    from multiprocessing import get_context
    import json

    verified = read(D / "verified.json") if (D / "verified.json").exists() else read(D / "smoke.json")
    assert len(verified) in (4, 200)
    if len(verified) == 4:
        out = D / "pilot_analysis"
        out.mkdir(exist_ok=True)
    cache = out / "cache"
    cache.mkdir(exist_ok=True)

    def path(r):
        return cache / (r["pair"] + ".json")

    code = sha(Path(__file__))

    def ready(r):
        return path(r).exists() and read(path(r))["code"] == code and read(path(r))["id"] == r["B_id"]

    with get_context("fork").Pool(7) as pool:
        for ix, values in enumerate(pool.imap_unordered(reduce_one, [r for r in verified if not ready(r)])):
            name = values[0][0]["pair"]
            rec = next(r for r in verified if r["pair"] == name)
            payload = dict(code=code, id=rec["B_id"], data=values)
            temp = path(rec).with_suffix(".tmp")
            temp.write_text(json.dumps(payload, allow_nan=False, default=lambda x: x.item()))
            temp.replace(path(rec))
            if ix % 10 == 0:
                print(ix + 1, name, flush=True)
    allrows = [v for r in verified for v in read(path(r))["data"]]
    for ix, key in enumerate(["outcomes", "windows", "fingers", "events", "decisions"]):
        rs = [v[0] for v in allrows] if not ix else [row for v in allrows for row in v[ix]]
        safe_write(key, rs)
        print(key, len(rs))
