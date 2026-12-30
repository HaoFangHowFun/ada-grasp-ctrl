"""Read-only benchmark reduction. All force windows correspond to physical intervals."""

import os
import csv
import hashlib
import json
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from batch import ROOT, D, R, B, M, Z, A, F, check, read, sha, signature, case, mj
from provenance import verify_files
from measure import demand_audit
from position_speed import verify_position
from evaluation import csvfile

out = Path(os.environ.get("PALM187_ANALYSIS_DIR", D / "analysis"))
cache = out / "cache"
cache.mkdir(exist_ok=True)
digits = ["thumb", "index", "middle", "ring", "pinky", "palm"]


def index(p):
    return list(csv.DictReader(open(p)))


def inventory():
    records = {}
    for folder, labels in [
        (Z, {"P100x3": "P", "P200x3": "P2"}),
        (A, {"C": "A"}),
        (M, {"CG19": "C1"}),
        (D, {"CG19x3": "C"}),
    ]:
        ix = (
            {x["fingerprint"]: x for x in index(folder / "analysis/raw_index.csv") if x["group"] in labels}
            if folder != D
            else {}
        )
        for j in read(folder / "matrix.json"):
            if j["group"] not in labels:
                continue
            g = labels[j["group"]]
            key = j["candidate"] + "_" + str(j["mass_g"])
            p = case(folder, j)
            if folder != D:
                rec = ix[j["fingerprint"]]
                assert rec["path"] == str(p) and rec["initial_sha256"] == j["initial_sha256"]
                check(p / "done.json", rec["done_sha256"])
            assert signature(j) == j["fingerprint"]
            records.setdefault(key, {})[g] = (p, j["fingerprint"])
    for r in read(F / "verified.json"):
        rec = records[r["pair"]]
        assert rec["A"] == (Path(r["A"]), r["A_id"])
        rec["F"] = (Path(r["B"]), r["B_id"]) if r["switch"] else rec["A"]
    assert len(records) == 200 and all(len(r) == 6 for r in records.values())
    for folder in [Z, A, M, F, F.parent / "rotation_ablation_01"]:
        src = read(folder / "source.json")
        for name in ["pipeline/load_feedback.py", "contact/mujoco_adapter.py", "pipeline/me231a_recording.py"]:
            k = "src/ada_grasp_ctrl/" + name
            check(ROOT / k, src[k])
    return records


@lru_cache(None)
def masks(key, h):
    p = B / "models" / (key + ".mjb")
    check(p, h)
    m = mj.MjModel.from_binary_path(str(p))

    def tree(name):
        ids = {m.body(name).id}
        for i in range(1, m.nbody):
            if m.body_parentid[i] in ids:
                ids.add(i)
        return np.isin(m.geom_bodyid, list(ids))

    names = [m.body(i).name.split("_")[1:2] for i in m.geom_bodyid]
    return (
        tree("right_hand_flange"),
        tree("object"),
        np.array([digits.index(n[0]) if n and n[0] in digits else 5 for n in names]),
    )


def avg(x):
    return float(np.mean(x)) if len(x) else None


def angle(m):
    return np.rad2deg(Rotation.from_matrix(m).magnitude())


def ary(q):
    return Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()


def vec(x):
    return np.linalg.norm(x, axis=-1)


def one(key, g, path, fp, ref):
    j = read(path / "case.json")
    j.pop("started")
    tr = read(path / "trial.json")
    done = read(path / "done.json")
    assert signature(j) == fp == done["fingerprint"] == tr["fingerprint"]
    verify_files(path, done)
    ex = read(path / "execution_report.json")
    for k in (
        "candidate key mass_g original pre reset initial_sha256 asset model table gains versions baseline seed protocol"
    ).split():
        assert j[k] == ref[k], (key, g, k)
    check(Path(j["plan_path"]), j["plan"])
    check(R / j["reset_path"], j["reset"])
    plan = read(Path(j["plan_path"]))
    check(R / plan["reset_by_mass"][str(j["mass_g"])]["pregrasp"], j["pre"])
    assert [s["phase"] for s in plan["schedule"]["stages"]] == ["pregrasp", "grasp", "squeeze", "lift", "hold"]
    assert (
        round(sum(plan["schedule"]["stages"][3]["segment_durations_s"]), 5) == 5
        and plan["schedule"]["stages"][4]["duration_s"] == 2
    )
    assert (
        ex["experiment"]["gains"] == j["gains"]
        and ex["timestep_s"] == 0.004
        and ex["reference_hz"] == 50
        and ex["substeps"] == 5
    )
    assert j["exp"]["physical_mu"] == 0.6 and j["exp"]["ratio"] == (2 if g == "P2" else 1)
    assert j["config"]["environment"] == "simulation" and not j["config"]["controller"]["hardware_enable"]
    assert tr["initial_sha256"] == ref["initial_sha256"]
    if g.startswith("P"):
        assert j["position_clock"]["speed"] == 3 and j["method"] == "position"
        verify_position(path, j, 3)
    else:
        assert j["plan"] == ref["plan"] and j["kp"] == ref["kp"]
        mu = 0.3 if g.startswith("C") else 0.6
        assert j["exp"]["mpc_mu"] == j["control"]["friction_cone_mu"] == done["runtime_mu"] == mu
        if g != "C1":
            assert j["closing"]["speed"] == 3
        if mu == 0.6:
            assert not j.get("decay") and not j.get("excess_ratio") and j["settings"]["lift_posture_group"] == "E"
            demand_audit(path, j)
        else:
            assert j["control"]["final_sum_force"] == 19 and j["method"] == "coorgrasp"
    with np.load(path / "replay.npz") as f:
        z = {
            k: f[k]
            for k in (
                "phase time_s qpos qvel ctrl_full warmstart object_q relative_palm normal_n "
                "grip command table_contacts object_force_n height_m slips"
            ).split()
        }
    assert (
        hashlib.sha256(
            b"".join(z[k][0].tobytes() for k in ["time_s", "qpos", "qvel", "ctrl_full", "warmstart"])
        ).hexdigest()
        == j["initial_sha256"]
    )
    ph = z["phase"]
    n = len(ph)
    assert n == done["frames"] and np.allclose(np.diff(z["time_s"]), 0.004, atol=1e-10, rtol=0)
    assert (z["object_force_n"] == [0, 0, -j["mass_g"] / 100]).all()
    hand, obj, digit = masks(j["key"], j["model"])
    with np.load(path / "contacts.npz") as c:
        geom = c["geom"]
        mask = hand[geom].any(1) & obj[geom].any(1)
        assert (c["friction"] == [0.6, 0.6, 0.02, 0.0001, 0.0001]).all()
        depth = max(0.0, np.max(-1000 * c["dist"][mask], initial=0.0))
        ids = np.repeat(np.arange(n), np.diff(c["offsets"]))[mask]
        w = c["wrench"][mask]
        f = digit[np.where(hand[geom[mask, 0]], geom[mask, 0], geom[mask, 1])]
    fn = np.zeros((n, 6))
    ft = fn.copy()
    np.add.at(fn, (ids, f), w[:, 0].clip(min=0))
    np.add.at(ft, (ids, f), vec(w[:, 1:3]) * (w[:, 0] > 0))
    np.testing.assert_allclose(fn, z["normal_n"], atol=1e-5)
    grip = fn.sum(1)
    np.testing.assert_allclose(grip, z["grip"], atol=1e-5)
    raw = read(path / "events.json")
    slips = np.array([round(250 * (r["time_s"] - z["time_s"][0])) for r in raw if r["kind"] == "slip"], int)
    assert len(slips) == tr["slip_events"] == int(z["slips"][-1])
    np.testing.assert_array_equal(np.bincount(slips, minlength=n).cumsum(), z["slips"])
    lift = np.where(ph == "lift")[0]
    hold = np.where(ph == "hold")[0]
    carry = np.r_[lift, hold]
    base = ex["pre_lift_pose"][2][3] if ex["pre_lift_pose"] else np.inf
    air = (z["height_m"] >= base + 0.03) & (z["grip"] > 0) & (z["table_contacts"] == 0)
    raised = len(lift) == 1250 and air[lift[-1]]
    held = len(hold) == 500 and air[hold].all()
    loss = bool(len(carry) and min(z["grip"][carry]) <= 0)
    samples = [json.loads(s) for s in open(path / "measurements.jsonl")]
    ll = [x for x in samples if x["phase"] == "lift"]
    hh = [x for x in samples if x["phase"] == "hold"]
    times = {p["phase"]: p["actual_duration_s"] for p in ex["phase_events"]}
    v3 = bool(
        ll
        and hh
        and times.get("hold", 0) >= 2 - 1e-8
        and all(x["grip"] > 0 and not x["supported"] and x["lift"] >= 0.03 for x in [ll[-1], *hh])
    )
    gate = ex["mpc"].get("native_termination", "nominal" if g.startswith("P") else "not_reached")
    ok = int(
        v3
        and held
        and ex["pipeline_completed"]
        and not loss
        and not tr["solver_degraded"]
        and ex["status"] == "completed"
        and gate in ("native_complete", "nominal")
    )
    assert ok == tr["v5_clean"] == done["clean"] and raised == tr["lift_ok"] and held == tr["hold_ok"]
    bounds = np.array(read(path / "replay.json")["original_rad"])
    q = z["qpos"][:, :56]
    over = np.degrees(np.maximum(q - bounds[:, 1], bounds[:, 0] - q).max()).clip(min=0)
    reason = tr["reason"]
    m = dict(
        strict=ok,
        lift_ok=int(raised),
        hold_ok=int(held),
        safe=int(ok and depth <= 10),
        deep=int(depth > 10),
        depth=depth,
        over_deg=over,
        joint=int("joint_limit" in reason),
        any_joint=int(over > 1e-8),
        collision=int("collision" in reason),
        drop=int(reason in ("drop", "drop_after_liftoff") or tr["drop_after_30mm"]),
        loss=int(loss),
        degraded=tr["solver_degraded"],
        duration=(n - 1) / 250,
        entered=int(bool(len(lift))),
    )
    stages = {s: np.where(ph == s)[0] for s in ["grasp", "squeeze", "lift", "hold"]}
    windows = {**stages, "carry": carry, "total": np.arange(1, n)}
    for s in ["squeeze", "lift", "hold"]:
        windows[s + "_end"] = stages[s][-125:]
    trace = []
    for s, u in windows.items():
        if not len(u):
            continue
        x = grip[u]
        m.update(
            {
                s + "_s": len(u) / 250,
                s + "_N": avg(x),
                s + "_peak": max(x),
                s + "_p95": np.percentile(x, 95),
                s + "_Ns": x.sum() / 250,
            }
        )
        for a, k in [(fn, "fn"), (ft, "ft")]:
            m.update({f"{s}_{d}_{k}": v for d, v in zip(digits, a[u].mean(0))})
        if s in stages:
            trace.extend(np.interp(np.linspace(0, len(u) - 1, 101), np.arange(len(u)), x))
    m["peak100"] = int(m["total_peak"] > 100)
    object_q = z["object_q"]
    shift = 1000 * vec(object_q[:, :3] - object_q[0, :3])
    rot = ary(object_q[:, 3:])
    turn = angle(rot @ rot[0].T)
    for s, nextstage in [("grasp", "squeeze"), ("squeeze", "lift")]:
        u = stages[s]
        if len(u) and (
            len(stages[nextstage]) or s == "squeeze" and gate in ("native_complete", "nominal") and len(u) >= 200
        ):
            m[s + "_mm"] = shift[u[-1]]
            m[s + "_deg"] = turn[u[-1]]
    for s in ["grasp", "squeeze"]:
        u = stages[s]
        if len(u):
            nactive = (fn[u, :5] > 1e-6).sum(1)
            m[s + "_digits"] = nactive[-1]
            hit = np.flatnonzero(nactive >= 3)
            if len(hit):
                m[s + "_3digits_s"] = (hit[0] + 1) / 250
    m["wait_s"] = max(0, m.get("squeeze_s", 0) - (2.2 if g == "C1" else 0.8)) if len(stages["squeeze"]) else None
    if g.startswith("C"):
        a = ex["mpc"].get("native_completion", {})
        if a:
            m.update(
                gate_force=a["current_sum_force"],
                gate_fingers=int(a["fingers_complete"]),
                gate_target=int(a["force_complete"]),
            )
    commands = (
        [float(r["elapsed_ms"]) for r in index(path / "objectives.csv") if r["solver"] != "wrench_balance"]
        if (path / "objectives.csv").is_file()
        else []
    )
    assert len(commands) == tr["command_solves"]
    if commands:
        m["solve_ms"] = avg(commands)
        m["solve_p95"] = np.percentile(commands, 95)
    stop = lift[0] if len(lift) else n
    m.update(pre_observed_mm=max(shift[:stop]), pre_observed_deg=max(turn[:stop]))
    m["confirmed"] = 0
    if len(lift):
        i = lift[0] - 1
        m.update(
            pre_mm=max(shift[: i + 1]), pre_deg=max(turn[: i + 1]), pre_N=grip[i], pre_digits=(fn[i, :5] > 1e-6).sum()
        )
        r = z["relative_palm"][:, :3, :3]
        x = z["relative_palm"][:, :3, 3] * 1000
        rp = rot @ r.transpose(0, 2, 1)
        down = np.r_[0, -np.cumsum((np.diff(x, axis=0) * 0.5 * (rp[1:, 2] + rp[:-1, 2])).sum(1))]
        travel = np.r_[0, angle(r[1:] @ r[:-1].transpose(0, 2, 1))]
        free = np.flatnonzero(np.convolve((z["table_contacts"][carry] == 0).astype(int), np.ones(25), "valid") == 25)
        refs = {"lift": i}
        if len(free):
            k = carry[free[0]] + 24
            refs["air"] = k
            m.update(confirmed=1, first_s=(k - i - 24) / 250, confirm_s=(k - i) / 250)
            if g == "F":
                assert (z["command"][k:, 34:] == z["command"][k, 34:]).all()
        if g.startswith("C"):
            assert abs(z["command"][i:, 34:] - z["command"][i, 34:]).max() < 1e-12
        for name, b in refs.items():
            if b >= n - 1:
                continue
            dist = vec(x - x[b])
            ang = angle(r @ r[b].T)
            ds = down - down[b]
            u = np.arange(b + 1, n)
            t = len(u) / 250
            vals = dict(
                obs_s=t,
                max_mm=max(dist[u]),
                max_deg=max(ang[u]),
                path_deg=travel[u].sum(),
                omega=travel[u].sum() / t,
                down_mm=ds[-1],
                maxdown_mm=max(0, max(ds[u])),
                slips=sum(slips > b),
                rate=sum(slips > b) / t,
            )
            for stage, wnd, full in [("L", lift, 1250), ("H", hold, 500)]:
                observed = wnd[wnd > b][-125:]
                if len(observed):
                    vals[stage + "_observed_s"] = len(observed) / 250
                    for lab, arr in [("mm", dist), ("deg", ang), ("down", ds)]:
                        vals[stage + "_observed_" + lab] = avg(arr[observed])
                if len(wnd) == full and wnd[-125] > b:
                    for lab, arr in [("mm", dist), ("deg", ang), ("down", ds)]:
                        vals[stage + "_" + lab] = avg(arr[wnd[-125:]])
            m.update({name + "_" + k: v for k, v in vals.items()})
    info = dict(
        pair=key,
        group=g,
        obj=j["key"],
        mass=j["mass_g"],
        candidate=j["candidate"],
        reason=reason,
        gate=gate,
        fp=fp,
        initial=j["initial_sha256"],
        plan=j["plan"],
        source=j["source"],
        path=str(path),
        done=sha(path / "done.json"),
    )
    return dict(info=info, m=m, trace=trace, commands=commands)


def reduce(item):
    key, records = item
    file = cache / (key + ".json")
    if file.exists() and read(file)["code"] == version:
        return
    ref = read(records["A"][0] / "case.json")
    rows = []
    for g, (p, fp) in records.items():
        try:
            rows.append(one(key, g, p, fp, ref))
        except Exception as exc:
            raise ValueError((key, g)) from exc
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(code=version, rows=rows), allow_nan=False, default=lambda v: v.item()))
    tmp.replace(file)


if __name__ == "__main__":
    rec = inventory()
    version = sha(Path(__file__))
    with get_context("fork").Pool(7) as pool:
        for i, _ in enumerate(pool.imap_unordered(reduce, rec.items())):
            if i % 20 == 0:
                print(i, flush=True)
    rows = [v for key in rec for v in read(cache / (key + ".json"))["rows"]]
    assert len(rows) == 1200
    csvfile(out / "trials.csv", [{**v["info"], **v["m"]} for v in rows if v["info"]["group"] != "C1"])
    csvfile(out / "cg1.csv", [{**v["info"], **v["m"]} for v in rows if v["info"]["group"] == "C1"])
    print("done", len(rows))
