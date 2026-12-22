"""Augment the frozen summary with native contacts and digit events."""

import numpy as np
import mujoco as mj
from frames import Run, DIGITS, first


def geometry(r: Run) -> dict:
    cache = r.path / "geometry_stats.npz"
    if cache.exists():
        with np.load(cache) as f:
            return dict(f)
    assert r.group != "I"
    m = mj.MjModel.from_binary_path(str(r.path / "scene.mjb"))
    obj = m.body("object").id
    with np.load(r.path / "native.npz") as z:
        names = [m.body(int(j)).name for j in m.geom_bodyid]
        a, b = z["geom"].T
        hand = np.array([s.startswith("right_") for s in names])
        table = np.array(["table" in s for s in names])
        cup = m.geom_bodyid == obj
        mask = hand[a] & cup[b] | hand[b] & cup[a]
        self_hit = hand[a] & hand[b]
        table_hit = hand[a] & table[b] | hand[b] & table[a]
        ids = np.repeat(np.arange(r.end + 1), np.diff(z["offsets"]))
        depth = np.maximum(-1000 * z["dist"], 0.0)
        torque = z["wrench"][:, :3]
        direction = np.where(cup[b], 1, -1)
        force = np.einsum("ij,ijk->ik", torque, z["frame"].reshape(-1, 3, 3)) * direction[:, None]
        valid = mask & (torque[:, 0] > 1e-6)
        net = np.zeros((r.end + 1, 3))
        np.add.at(net, ids[valid], force[valid])
        np.testing.assert_allclose(net[:, 2], r.f["hand_fz"], atol=1e-9)
        np.testing.assert_allclose(z["xfrc_applied"][:, obj, 2], -r.info["mass"] * 0.01, atol=1e-10)
        assert m.opt.disableflags & mj.mjtDisableBit.mjDSBL_GRAVITY
        assert np.isclose(m.body_mass[obj], r.info["mass"] * 0.001)
        stats = dict(acc_z=z["qacc"][:, m.jnt_dofadr[m.body_jntadr[obj]] + 2], net=net)
        for key, which in [
            ("hand", mask),
            ("self", self_hit),
            ("table", table_hit),
            ("zero", mask & ~valid),
            ("middle", mask & np.array(["middle" in names[i] for i in np.where(cup[b], a, b)])),
        ]:
            peak = np.zeros(r.end + 1)
            np.maximum.at(peak, ids[which], depth[which])
            stats[key] = peak
            stats[key + "_count"] = np.bincount(ids[which], minlength=r.end + 1)
            if key == "hand":
                pair = np.full((r.end + 1, 2), -1)
                ix = which & (depth == peak[ids])
                pair[ids[ix]] = np.stack([a[ix], b[ix]], axis=1)
                stats["pair"] = pair
        stats["step_start"] = z["start"]
        np.savez_compressed(cache, **stats)
        np.savez_compressed(
            r.path / "native_force.npz",
            contact_index=np.flatnonzero(mask),
            frame_id=ids[mask],
            force=force[mask],
            normal=z["frame"][mask, :3] * direction[mask, None],
            Fn=torque[mask, 0],
            geom=z["geom"][mask],
            pos=z["pos"][mask],
            dist=z["dist"][mask],
        )
        return stats


def losses(r: Run) -> tuple:
    events = []
    digit_log = []
    for j, name in enumerate(DIGITS[:5]):
        k = name.lower()
        idx = [i for i, n in enumerate(r.md["names"][34:]) if n.split("_")[1] == k]
        v = (np.array(r.md["squeeze"])[6:] - r.md["grasp"][6:])[idx] / 2
        opened = None
        for i, t in zip(r.starts, r.ticks):
            if "digits" not in t:
                continue
            row = t["digits"][k].copy()
            followed = float(v @ (r.angles[min(i + 25, r.end), idx] - r.angles[i, idx]))
            row.update(
                run_id=r.info["run_id"],
                finger=k,
                tick=t["tick_id"],
                frame=i,
                sim_s=t["time_s"],
                lift_s=r.rel(i),
                measured_projection=followed,
            )
            digit_log.append(row)
            if row["lost"]:
                if opened is None:
                    opened = dict(
                        run_id=r.info["run_id"],
                        pose=r.info["pose"],
                        mass=r.info["mass"],
                        group=r.group,
                        digit=k,
                        start=i,
                        lift_s=r.rel(i),
                        ratio_base=row["ratio_base"],
                        initial_room=row["remaining"],
                        triggered=0,
                        would=0,
                        available=0,
                        accepted=0,
                        closing=0,
                        followed=0,
                        cap=0,
                        blocked=[],
                        first_trigger=None,
                        reacquired=None,
                        sustained=None,
                        latency_ms=None,
                        censored=True,
                        lost_again=False,
                    )
                    events.append(opened)
                opened["would"] += int(row["would_trigger"])
                opened["available"] += int(row["would_trigger"] and not row["blocked_reason"])
                reason = row["blocked_reason"]
                if reason:
                    opened["blocked"].append(reason)
                    opened["cap"] += int("cap" in reason)
                if row["triggered"]:
                    opened["triggered"] += 1
                    if opened["first_trigger"] is None:
                        opened["first_trigger"] = i
                    opened["accepted"] += int(row["accepted"])
                    moved = row["accepted"] and row["closing_projection"] > 1e-12
                    opened["closing"] += int(moved)
                    opened["followed"] += int(moved and followed > 1e-12)
                opened["remaining"] = row["remaining"]
                opened["ratio_cmd"] = row["ratio_cmd"]
            elif opened is not None:
                opened = None
        # Use physics samples for endpoint persistence, independently of command eligibility.
        for e in [ev for ev in events if ev["digit"] == k]:
            hit = r.f["normal_n"][:, j] > 1e-6
            end = next((int(ev["start"]) for ev in events if ev["digit"] == k and ev["start"] > e["start"]), r.end + 1)

            def outcome(start: int, prefix: str) -> None:
                ix = np.flatnonzero(hit[start + 1 : end]) + start + 1
                if len(ix):
                    a = int(ix[0])
                    off = first(~hit[a:end])
                    n = off if off is not None else end - a
                    censored = bool(n < 25 and off is None)
                    e.update(
                        {
                            prefix + "reacquired": a,
                            prefix + "latency_ms": (a - start) * 4,
                            prefix + "sustained": None if censored else bool(n >= 25),
                            prefix + "censored": censored,
                            prefix + "lost_again": off is not None or end <= r.end,
                            prefix + "span_ms": n * 4,
                        }
                    )

            outcome(int(e["start"]), "")
            if e["first_trigger"] is not None:
                outcome(int(e["first_trigger"]), "post_")
            e["blocked"] = " ".join(sorted(set(e["blocked"]))) or None
    return events, digit_log


def enrich(r: Run, ds: list, trial: dict, trace: list, out: dict) -> None:
    g = geometry(r)
    es, dl = losses(r)
    out["digits"].extend(dl)
    out["recontact"].extend(es)
    f = r.f
    n = r.end + 1
    err = np.abs(r.angles - f["command"][:, 34:])
    per = np.zeros((n, 6, 3))
    np.add.at(per, (np.repeat(np.arange(n), np.diff(r.offsets)), r.points[:, 1].astype(int)), r.points[:, 9:12])
    for i, row in enumerate(trace):
        t = r.tick(i) or {}
        row.update(
            geometry_s=g["step_start"][i],
            acc_z=g["acc_z"][i],
            pair=g["pair"][i],
            error_rad=err[i].max(),
            margin_rad=-r.excess[i].max(),
            saturated=f["saturated"][i].sum(),
            loaded=(f["normal_n"][i, :5] > 0).sum(),
            net_n=np.linalg.norm(g["net"][i]),
            base=t.get("base"),
            slip_n=t.get("slip_n"),
            memory=t.get("memory"),
            **{k + "_mm": g[k][i] for k in ["hand", "self", "table", "zero", "middle"]},
            **{k + "_count": g[k + "_count"][i] for k in ["hand", "self", "table", "zero", "middle"]},
            **{k.lower() + "_net_n": v for k, v in zip(DIGITS, np.linalg.norm(per[i], axis=1))},
        )
    for d, t in zip(ds, r.ticks):
        d.update(
            {
                k: t.get(k)
                for k in (
                    "base slip_n memory memory_active load_ref wf raised last_raise merged "
                    "sliding mask total active_ineq equality_count required loaded"
                ).split()
            }
        )
        d.update({"cost_" + k: v for k, v in t.get("costs", {}).items()})
        if t["predicted_n"] is not None and t["mode"] == "Soft":
            diff = t["target"] - t["predicted_n"]
            d.update(deficit=max(0, diff), excess=max(0, -diff))
        if t["mode"] == "Soft":
            np.testing.assert_allclose(t["target"], max(5.0, 2.4 * max(abs(t["fz"]), t["memory"] or 0)) + t["slip_n"])
        if t["solver"]["accepted"] and t["predicted_n"] is not None and d["tick"] + 1 < len(ds):
            d["next_obs"] = ds[d["tick"] + 1]["obs"]
            d["next_actual"] = ds[d["tick"] + 1]["actual"]
    trial.update(
        clear=r.clear is not None,
        collision=str(trial["reason"]).startswith("live_collision"),
        peak_mm=max(g["hand"]),
        initial_mm=g["hand"][0],
        pre_mm=max(g["hand"][: r.home + 1]),
        after_mm=max(g["hand"][r.home + 1 :], default=None),
        peak_frame=int(g["hand"].argmax()),
        peak_pair=g["pair"][g["hand"].argmax()],
        pre_force=max(f["grip"][: r.home + 1]),
        max_cmd_rad=max(np.max(np.abs(t["applied"][6:])) for t in r.ticks),
        error_rad=err.max(),
        margin_rad=-r.excess.max(),
        peak_decision=max(d["obs"] for d in ds),
        max_slip=max([t.get("slip_n", 0) for t in r.ticks]),
        loss_events=len(es),
        first_k=next(
            (
                int(i)
                for i, t in zip(r.starts, r.ticks)
                if any(idx["triggered"] for idx in t.get("digits", {}).values())
            ),
            None,
        ),
        **{k: sum(e[k] for e in es) for k in ["triggered", "available", "accepted", "closing", "followed", "cap"]},
        stable=sum(e["sustained"] is True for e in es),
        post_stable=sum(e.get("post_sustained") is True for e in es),
    )
    for k in ["pregrasp", "grasp", "squeeze", "lift", "hold"]:
        ix = np.flatnonzero(f["phase"] == k)
        if len(ix):
            out["geometry"].append(
                dict(
                    run_id=trial["run_id"],
                    phase=k,
                    frames=len(ix),
                    force_n=max(f["grip"][ix]),
                    **{s + "_peak_mm": max(g[s][ix]) for s in ["hand", "self", "table", "middle", "zero"]},
                    **{s + "_points": sum(g[s + "_count"][ix]) for s in ["hand", "self", "table", "middle", "zero"]},
                )
            )
    for j, row in enumerate(out["joint_summary"][-22:]):
        row.update(
            max_tracking_rad=err[:, j].max(),
            min_margin_rad=-r.excess[:, j].max(),
            max_delta_rad=max(abs(t["applied"][j + 6]) for t in r.ticks),
        )
    r.geom = g
