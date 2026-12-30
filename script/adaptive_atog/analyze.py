"""Build the paired evidence with the v5 success criteria and actual tick times."""

import os
import itertools
from collections import Counter, defaultdict
from scipy.spatial.transform import Rotation
from frames import GROUPS, predicted

import csv
import json
from pathlib import Path
import numpy as np
from frames import Run, POSES, DIGITS, first, minimum, folder, read
from plot_me231a import summarize
from report_me231a_v5 import airborne
from adaptive_contact_sweep import sha

ROOT = Path(os.environ["ATOG_ROOT"])
MASSES = (600, 800, 400)
D = [s.lower() for s in DIGITS]


def val(x: object) -> object:
    if x is None:
        return "NA"
    if isinstance(x, (np.floating, float)):
        return round(float(x), 8)
    if isinstance(x, np.ndarray):
        return json.dumps(np.round(x, 9).tolist(), separators=(",", ":"))
    return x


def save(name: str, rows: list) -> None:
    with (ROOT / f"{name}.csv").open("w") as stream:
        w = csv.DictWriter(stream, list(dict.fromkeys(k for row in rows for k in row)), restval="NA")
        w.writeheader()
        for row in rows:
            w.writerow({k: val(v) for k, v in row.items()})


def tags(r: Run) -> dict:
    return {k: r.info[k] for k in ("run_id", "pose", "mass", "group")}


def seconds(r: Run, i: int | None) -> float | None:
    return r.ms[i] / 1000 if i is not None else None


def events(r: Run) -> list:
    result = []
    for kind, mask in (
        ("saturation", r.f["saturated"]),
        ("outside", r.excess > 0),
        ("over5", r.excess > np.deg2rad(5)),
    ):
        for j, name in enumerate(r.md["names"][34:]):
            for b, e in np.flatnonzero(np.diff(np.r_[0, mask[:, j], 0])).reshape(-1, 2):
                result.append(
                    dict(
                        **tags(r),
                        kind=kind,
                        joint=name,
                        start_frame=b,
                        end_frame=e - 1,
                        sim_s=seconds(r, b),
                        lift_s=r.rel(b),
                        duration_s=(e - b) * 0.004,
                        peak_abs_nm=max(abs(r.f["torque"][b:e, j + 34])),
                        max_excess_deg=np.degrees(max(0, r.excess[b:e, j].max())),
                    )
                )
    return result


def evaluate_run(r: Run) -> dict:
    p = r.path
    rep = read(p / "execution_report.json")
    ep = read(p / "mpc_episode.json")
    f = r.f
    row, obs, slips, case = summarize(p)
    fail = [t for t in ep["solver_diagnostics"] if not t["accepted"] and t["solver"] != "wrench_balance"]
    degraded = bool(rep["mpc"].get("solver_degraded") or fail or row["rejected_adaptive"])
    lift = r.lift is not None
    if lift:
        gate = rep["mpc"]["native_completion"]
        assert (
            gate["reference_complete"]
            and "right_thumb" in gate["contacting_fingers"]
            and gate["current_sum_force"] >= 4.75
        )
        assert rep["mpc"]["native_termination"] == "native_complete"
    base = rep["pre_lift_pose"][2][3] if rep["pre_lift_pose"] else None
    air = airborne(f, base)
    carry = np.isin(f["phase"], ["lift", "hold"])
    loss = bool(np.any((f["grip"] <= 0) & carry))
    ok = bool(lift and row["hold_ok"] and air and not degraded and not loss and rep["status"] == "completed")
    clear = first(
        np.convolve((carry & (f["table_contacts"] == 0) & (f["table_fz"] <= 0.2)).astype(int), np.ones(8), mode="valid")
        == 8
    )
    joint = rep.get("error", "") or ""
    sat = f["saturated"]
    hand = np.degrees(r.angles - f["command"][:, 34:])
    result = dict(
        **tags(r),
        clean=ok,
        lift=lift,
        raised=row["lift_ok"],
        hold=row["hold_ok"],
        airborne=air,
        loss=loss,
        outcome=rep["status"],
        reason=joint or ("clean" if ok else row["outcome"]),
        slips=len(slips),
        saturated=bool(sat.any()),
        sat_steps=int(sat.any(axis=1).sum()),
        pinky_sat=r.pinky is not None,
        joint_stop=joint.startswith("live_joint_limit_overshoot"),
        stopped=rep["status"] == "motion_failed",
        degraded=degraded,
        reject=len(fail),
        rejected_ticks=r.info["rejected"],
        ticks=len(r.ticks),
        drift_mm=row["drift_mm"],
        drift_deg=row["drift_deg"],
        rise_mm=row["peak_lift_mm"],
        hold_steps=sum(f["phase"] == "hold"),
        end_s=r.ms[-1] / 1000,
        lift_sim_s=seconds(r, r.lift),
        cmc_peak_nm=max(abs(f["torque"][carry, 51])) if lift else None,
        tracking_rms_deg=np.sqrt(np.mean(hand[carry] ** 2)) if lift else None,
        sat_joints=" ".join(np.array(r.md["names"][34:])[sat.any(axis=0)]) or None,
        stop_joint=(r.meta["first_violation"] or {}).get("joint"),
    )
    for k, i in dict(
        clear=clear,
        slip=r.slip,
        sat=r.sat,
        cmc_sat=r.pinky,
        cmc_outside=first(r.excess[:, 17] > 0),
        outside=r.outside,
        over5=first(np.any(r.excess > np.deg2rad(5), axis=1)),
        reject=r.reject,
        stop=r.end if result["stopped"] else None,
    ).items():
        result[k + "_sim_s"] = seconds(r, i)
        result[k + "_lift_s"] = r.rel(i) if i is not None else None
    return result


def trace(r: Run) -> list:
    f = r.f
    v = np.zeros((r.end + 1, 3))
    np.add.at(v, np.repeat(np.arange(r.end + 1), np.diff(r.offsets)), r.points[:, 12:15])
    base = f["height_m"][r.home]
    rows = []
    for i in range(r.end + 1):
        t = r.tick(i)
        target, per, extra, pred = minimum(t)
        row = dict(
            **tags(r),
            frame=i,
            sim_s=r.ms[i] / 1000,
            lift_s=r.rel(i),
            phase=r.phase(i),
            step_phase=f["phase"][i],
            decision_tick=t["tick_id"] if t else None,
            step_tick=int(r.ids[i - 1]) if i and r.ids[i - 1] >= 0 else None,
            boundary=bool(t and i == r.starts[t["tick_id"]]),
            accepted=t["solver"]["accepted"] if t else None,
            target_n=target,
            predicted_n=pred,
            actual_n=f["grip"][i],
            floor_n=t["floor_n"] if t else None,
            extra_n=extra,
            table_n=f["table_fz"][i],
            table_contacts=f["table_contacts"][i],
            cmc_deg=np.degrees(r.angles[i, 17]),
            cmc_cmd_deg=np.degrees(f["command"][i, 51]),
            cmc_nm=f["torque"][i, 51],
            cmc_sat=f["saturated"][i, 17],
            height_mm=(f["height_m"][i] - base) * 1000 if r.lift is not None else None,
            tilt_deg=f["tilt_deg"][i],
            mx_ncm=v[i, 0] * 100,
            my_ncm=v[i, 1] * 100,
            mz_ncm=v[i, 2] * 100,
            **{k + "_n": x for k, x in zip(D, f["normal_n"][i])},
            **{k + "_fz": x for k, x in zip(D, f["vertical_n"][i])},
            **{k + "_min": x if t and t["phase"] != "squeeze" else None for k, x in zip(D, per)},
        )
        row.update(
            stage=t["stage"] if t else None,
            mode=t["mode"] if t else None,
            solve_fz=t["fz"] if t else None,
            hand_fz=f["hand_fz"][i],
            gamma=t.get("hand_gamma") if t else None,
            **{d + "_pred": v for d, v in zip(D, predicted(t))},
        )
        if r.info["pose"] == "c0263":
            row.update(wrist_xyz_wxyz=r.wrist[i], cup_xyz_wxyz=f["qpos"][i, -7:], com_xyz=r.com[i])
        rows.append(row)
    return rows


def stats(name, v):
    a = np.array([i for i in v if i is not None])
    return {
        name + "_" + key: fn(a) if len(a) else None
        for key, fn in [("mean", np.mean), ("p95", lambda a: np.percentile(a, 95)), ("peak", np.max)]
    }


def decisions(r):
    rows = []
    for j, t in enumerate(r.ticks):
        i = int(r.starts[j])
        p = r.path / "matrices" / f"{j:03}.npz"
        with np.load(p) as z:
            f = z["f"]
            frame = z["frame"]
            signed = np.einsum("ijk,ik->ij", frame, f.reshape(-1, 3))[:, 2]
            np.testing.assert_allclose(t["fz"], sum(signed), atol=1e-9)
            per = np.bincount(t["finger"], weights=signed, minlength=6)
            shear = np.linalg.norm(f.reshape(-1, 3)[:, 1:], axis=1)
            gamma = z["gamma"]
            base = 2.4 * shear.sum()
            margin = 2 * ((gamma - 1.2) * shear).sum()
            mem = 2 * (gamma * np.where(t["time_s"] < z["until"], np.maximum(z["retained"] - shear, 0), 0)).sum()
            carry = t["phase"] in ("lift", "hold")
            if carry and r.group in "ABCD":
                np.testing.assert_allclose(t["target"], max(5, base + margin + mem))
            s = t["solver"]
            d = dict(
                **tags(r),
                tick=j,
                frame=i,
                sim_s=seconds(r, i),
                lift_s=r.rel(i),
                phase=t["phase"],
                stage=t["stage"],
                transition=t.get("reason"),
                back=t.get("back"),
                obs=f[::3].sum(),
                previous_d=t.get("previous_d"),
                d=t.get("desired"),
                ns=t.get("ns"),
                inc=t.get("inc"),
                balance=t["balance_metric"],
                balance_ok=t.get("balance_ok"),
                mode=t["mode"],
                target=t["target"],
                pred=t["predicted_n"],
                actual=r.f["grip"][i],
                height=r.height[i],
                fz=t["fz"],
                negative=t["fz"] < 0,
                load=abs(t["fz"]),
                eq_g=abs(t["fz"]) * 100,
                shear=shear.sum(),
                base=base,
                margin=margin if r.group in "ABCD" else None,
                memory=mem if r.group in "ABCD" else None,
                gamma=t.get("hand_gamma"),
                raised=t.get("raised_gamma"),
                cap=t.get("cap_hit"),
                local_gamma=gamma if r.group in "ABCD" else None,
                valid_events=t.get("valid_events"),
                track=t["tracks"],
                finger=t["finger"],
                accepted=s["accepted"],
                status=s["status"],
                nit=s["nit"],
                ms=t["solve_ms"],
                eq_error=s["max_equality_residual"],
                min_slack=s["min_inequality_slack"],
                joint_violation=s["joint_limit_violation"],
                bound_violation=s["bound_violation"],
                action=s["decision"],
                source=t["source"],
                clipped=t["clipped"],
                applied=t["applied"],
                command=t["cmd"],
                matrix=str(p.relative_to(ROOT)),
                sha256=sha(p),
                W=z["W"] if "W" in z else None,
                minimum=t["minimum_n"],
                **dict(zip([x + "_fz" for x in D], per)),
            )
            if t["predicted"] is not None:
                err = (np.array(t["predicted"]) - t["model_estimate"]).reshape(-1, 3)
                d.update(tangent=np.linalg.norm(err[:, 1:]), normal_error=max(abs(err[:, 0])))
                if j + 1 < len(r.ticks):
                    u = r.ticks[j + 1]
                    with np.load(p.parent / f"{j + 1:03}.npz") as q:
                        d["total_abs_error"] = abs(sum(u["measured"][::3]) - t["predicted_n"])
                        if t["phase"] != "grasp":
                            errors = []
                            for a, k in enumerate(t["tracks"]):
                                if k in u["tracks"]:
                                    b = u["tracks"].index(k)
                                    actual = q["frame"][b] @ np.array(u["measured"])[3 * b : 3 * b + 3]
                                    pred = frame[a] @ np.array(t["predicted"])[3 * a : 3 * a + 3]
                                    errors.append(np.linalg.norm(actual - pred))
                            d.update(
                                points=len(t["tracks"]),
                                matched=len(errors),
                                lost=len(t["tracks"]) - len(errors),
                                point_abs_sum=sum(errors),
                                point_abs_mean=np.mean(errors) if errors else None,
                            )
            rows.append(d)
    return rows


def stage_stats(ds):
    rejected = [not t["accepted"] for t in ds]
    result = dict(
        n=len(ds),
        reject=sum(rejected),
        rate=np.mean(rejected) if ds else None,
        longest=max([len(list(g)) for k, g in itertools.groupby(rejected) if k] + [0]),
        status=dict(Counter(t["status"] for t in ds)),
        over100=np.mean([t["ms"] > 100 for t in ds]) if ds else None,
        violation=max(
            [max(t["eq_error"] or 0, -(t["min_slack"] or 0), t["bound_violation"], t["joint_violation"]) for t in ds]
            + [0]
        ),
    )
    for k in ("ms", "target", "pred", "tangent", "total_abs_error", "load", "normal_error"):
        result.update(stats(k, [t.get(k) for t in ds]))
    n = sum(t.get("points", 0) for t in ds)
    m = sum(t.get("matched", 0) for t in ds)
    result.update(
        points=n,
        matched=m,
        disappeared=n - m,
        match_rate=m / n if n else None,
        point_mae=sum(t.get("point_abs_sum", 0) for t in ds) / m if m else None,
    )
    return result


def trial(r, ds, out):
    a = evaluate_run(r)
    f = r.f
    carry = np.isin(f["phase"], ["lift", "hold"])
    hold = f["phase"] == "hold"
    lift = f["phase"] == "lift"
    physical = a["raised"] and a["hold"] and a["airborne"] and not a["loss"]
    a["physical_hold"] = bool(a["raised"] and a["hold"] and a["airborne"])
    if a["loss"] and a["outcome"] == "completed":
        a["reason"] = "grasp_lost_then_recovered"
    if a["outcome"] == "solver_degraded":
        a["reason"] = "degraded_hold" if physical else "degraded_failed"
    if a["lift"] and not np.any(f["phase"] == "hold"):
        a["raised"] = False
    if a["lift"]:
        gate_actual = read(r.path / "execution_report.json")["mpc"]["native_completion"]
        a.update(
            gate_n=gate_actual["current_sum_force"],
            gate_digits=gate_actual["contacting_fingers"],
            first_no_grip=seconds(r, first(carry & (f["grip"] == 0))),
        )
    assert a["clean"] == (physical and not a["degraded"] and a["outcome"] == "completed")
    search = read(r.path / "execution_report.json")["mpc"].get("squeeze_search", [])
    gate = search[0] if search else {}
    start = r.lift
    contact = first(f["grip"] > 0)
    n = carry.sum()
    if start is not None:
        rel = Rotation.from_quat(np.roll(r.wrist[start:, 3:], -1, axis=1)).inv()
        pos = rel.apply(f["qpos"][start:, -7:-4] - r.wrist[start:, :3])
        rot = rel * Rotation.from_quat(np.roll(f["qpos"][start:, -4:], -1, axis=1))
        a.update(
            wrist_mm=1000 * np.max(np.linalg.norm(pos - pos[0], axis=1)),
            wrist_deg=np.degrees((rot * rot[0].inv()).magnitude()).max(),
        )
    a.update(
        physical=physical,
        physical_degraded=physical and a["degraded"],
        first_contact=seconds(r, contact),
        stage2=seconds(r, r.events["Stage 2"]),
        squeeze=seconds(r, r.squeeze),
        reference_end=gate.get("time_s"),
        gate_first_missing_thumb=gate.get("missing_thumb"),
        gate_first_too_few=gate.get("too_few"),
        gate_first_force_ok=gate.get("force_ok"),
        gate_first_grip=gate.get("grip_n"),
        gate_last_digits=search[-1]["contacting"] if search else None,
        wait_s=a["lift_sim_s"] - gate["time_s"] if a["lift"] else None,
        back=sum(bool(t["back"]) for t in ds),
        last_lift_observed=r.height[lift][-1] if lift.any() else None,
        lift_end=r.height[lift][-1] if hold.any() else None,
        hold_min=r.height[hold].min() if hold.any() else None,
        recontacts=sum(np.diff((f["table_contacts"][carry] > 0).astype(int)) == 1),
        carry_s=n * 0.004,
        slips_per_s=len(r.slips) / (0.004 * n) if n else None,
        max_table=f["table_fz"].max(),
        negative_fz=sum(t["negative"] for t in ds),
        max_actual=f["grip"].max(),
        squeeze_peak=max(f["grip"][r.squeeze : r.home + 1]),
        contact_200ms=max(f["grip"][contact : contact + 50]) if contact is not None else None,
        reject_rate=a["reject"] / len(ds),
        peak_time=seconds(r, int(f["grip"].argmax())),
        gamma_raises=int(r.raises[-1]),
        cap_hits=sum(bool(t["cap"]) for t in ds),
        min_fingers=np.min(np.count_nonzero(f["normal_n"][carry, :5], axis=1)) if n else None,
    )
    if a["reject_sim_s"] is not None:
        a["reject_minus_peak"] = a["reject_sim_s"] - a["peak_time"]
        a["reject_minus_sat"] = a["reject_sim_s"] - a["sat_sim_s"] if a["sat_sim_s"] else None
    if a["lift"]:
        j = r.ids[start]
        prev = ds[j - 1]
        a.update(
            pre200=f["grip"][start - 49 : start + 1].mean(),
            pre_last=f["grip"][start],
            pre_target=prev["target"],
            pre_pred=prev["pred"],
            first_target=ds[j]["target"],
            jump=ds[j]["target"] - prev["target"] if prev["target"] is not None else None,
            first_accept=ds[j]["accepted"],
            first_half_peak=f["grip"][start + 1 : start + 126].max(),
            overshoot=f["grip"][start + 1 : start + 126].max() - ds[j]["target"],
        )
        if physical:
            last = f["grip"][-250:].mean()
            a.update(
                steady=last,
                steady_target=np.mean([d["target"] for d in ds[-10:]]),
                eta=r.info["mass"] * 0.01 / (0.5 * last),
                steady_gamma=ds[-1]["gamma"],
            )
    for phase, mask in (
        ("grasp", f["phase"] == "grasp"),
        ("squeeze", f["phase"] == "squeeze"),
        ("lift", lift),
        ("hold", hold),
        ("carry", carry),
        ("first500", carry & (np.arange(r.end + 1) <= r.home + 125)),
        ("later", carry & (np.arange(r.end + 1) > r.home + 125)),
    ):
        sub = [
            t
            for t in ds
            if (
                t["phase"] == phase
                or phase in ("carry", "first500", "later")
                and t["lift_s"] is not None
                and t["lift_s"] >= 0
                and (phase == "carry" or (t["lift_s"] < 0.5) == (phase == "first500"))
            )
        ]
        if not sub:
            continue
        m = dict(
            **tags(r),
            phase=phase,
            **stage_stats(sub),
            **stats("actual", f["grip"][mask]),
            sat_s=0.004 * f["saturated"][mask].any(axis=1).sum(),
            duration=0.004 * mask.sum(),
        )
        for k in ("target", "pred", "actual"):
            m[k + "_above_pre"] = (
                m[k + "_mean"] - a["pre200"] if a.get("pre200") is not None and m[k + "_mean"] is not None else None
            )
        if phase in ("first500", "later", "carry"):
            m["actual_target_mae"] = np.mean([abs(t["actual"] - t["target"]) for t in sub])
        out["phases"].append(m)
        if phase == "carry":
            a.update(
                carry_target_peak=m["target_peak"],
                carry_actual_peak=m["actual_peak"],
                carry_actual_mean=m["actual_mean"],
            )
    for key in ["actual", "target"]:
        for threshold in (60, 80):
            hit = [d for d in ds if (d[key] or 0) >= threshold]
            duration = (
                (f["grip"] >= threshold).sum() * 0.004
                if key == "actual"
                else sum(min(25, r.end - d["frame"]) for d in hit) * 0.004
            )
            a[key + str(threshold)] = len(hit)
            a[key + str(threshold) + "_s"] = duration
            i = first(f["grip"] >= threshold) if key == "actual" else r.events["Target " + str(threshold)]
            if i is not None and r.ids[i] >= 0:
                t = ds[r.ids[i]]
                out["thresholds"].append(
                    dict(
                        **tags(r),
                        signal=key,
                        threshold=threshold,
                        frame=i,
                        sim_s=seconds(r, i),
                        lift_s=r.rel(i),
                        height=r.height[i],
                        gamma=t["gamma"],
                        local=t["local_gamma"],
                        accepted=t["accepted"],
                        slips=sum(e["time_s"] <= seconds(r, i) + 1e-9 for e in r.slips),
                    )
                )
    for j, name in enumerate(r.md["names"][34:]):
        cap = min(r.md["force"][34 + j][1], r.md["joint_force"][34 + j][1])
        sat = f["saturated"][:, j]
        out["joint_summary"].append(
            dict(
                **tags(r),
                joint=name,
                cap=cap,
                peak_ratio=max(abs(f["torque"][:, 34 + j])) / cap,
                first_sat=seconds(r, first(sat)),
                sat_s=sat.sum() * 0.004,
                first_limit=seconds(r, first(r.excess[:, j] > 0)),
                excess_deg=max(0, np.degrees(r.excess[:, j].max())),
                reason=a["reason"],
            )
        )
    out["joint_events"].extend(events(r))
    for e in r.slips:
        i = r.index(e["time_s"])
        fingers = [DIGITS[int(p[1])] for p in r.contacts(i) if p[0] == e["track"]]
        out["slip_events"].append(
            dict(
                **tags(r),
                frame=i,
                lift_s=r.rel(i),
                digit=fingers,
                expired=e.get("action_s") is None and e.get("seen_s") is None,
                **e,
            )
        )
    for label, i in dict(
        last_squeeze=r.home - 1 if start else r.end,
        clear=r.clear,
        lift_end=first(hold) - 1 if hold.any() else None,
        hold_end=r.end if hold.sum() == 500 else None,
        **{
            f"plus_{v}ms": start + v // 4 if start is not None and start + v // 4 <= r.end else None
            for v in (0, 500, 548, 620, 1000, 2000, 2500, 3600, 4900, 5000, 5100)
        },
    ).items():
        t = r.tick(i) if i is not None else None
        out["keyframes"].append(
            dict(
                **tags(r),
                label=label,
                frame=i,
                sim_s=seconds(r, i),
                tick=t["tick_id"] if t else None,
                actual=f["grip"][i] if t else None,
                target=t["target"] if t else None,
                height=r.height[i] if t else None,
            )
        )
    out["trials"].append(a)
    return a


def pair(runs, rows, out):
    for left, right in ("BC", "CD", "DE", "FE", "GE", "FG", "AE"):
        a, b = rows[left], rows[right]
        item = dict(
            pose=a["pose"],
            mass=a["mass"],
            pair=left + right,
            clean_left=a["clean"],
            clean_right=b["clean"],
            both_physical=a["physical"] and b["physical"],
            change=("both" if a["clean"] else "gain") if b["clean"] else ("loss" if a["clean"] else "neither"),
        )
        x, y = runs[left], runs[right]
        if x.lift is not None and y.lift is not None:
            n = min(x.end - x.lift, y.end - y.lift)
            item["common_s"] = n * 0.004
            for k, r in zip(["left", "right"], [x, y]):
                sl = slice(r.lift + 1, r.lift + 1 + n)
                for key, v in dict(
                    actual_mean=np.mean(r.f["grip"][sl]),
                    actual_peak=np.max(r.f["grip"][sl]),
                    pinky_peak=np.abs(r.f["torque"][sl, 51]).max(),
                    pinky_s=r.f["saturated"][sl, 17].sum() * 0.004,
                    all_sat_s=r.f["saturated"][sl].any(axis=1).sum() * 0.004,
                    slips=sum(e["time_s"] <= seconds(r, r.lift + n) + 1e-6 for e in r.slips),
                    peak_target=max(t["target"] for t in r.ticks if r.lift <= r.index(t["time_s"]) < r.lift + n),
                    full_actual=rows[r.group]["carry_actual_mean"],
                    steady=rows[r.group].get("steady") if item["both_physical"] else None,
                ).items():
                    item[k + "_" + key] = v
                for j, joint in enumerate(r.md["names"][34:]):
                    out["paired_joint"].append(
                        dict(
                            pose=a["pose"],
                            mass=a["mass"],
                            pair=left + right,
                            side=k,
                            joint=joint,
                            common_s=n * 0.004,
                            sat_s=r.f["saturated"][sl, j].sum() * 0.004,
                            peak=abs(r.f["torque"][sl, j + 34]).max(),
                            max_deg=max(0, np.degrees(r.excess[sl, j].max())),
                        )
                    )
        out["paired"].append(item)


def main():
    out = defaultdict(list)
    with (ROOT / "force_trace.csv").open("w") as stream:
        w = None
        for m in MASSES:
            for p in POSES:
                runs = {g: Run(folder(ROOT, p, m, g)) for g in GROUPS}
                rows = {}
                for g, r in runs.items():
                    ds = decisions(r)
                    out["decisions"].extend(ds)
                    rows[g] = trial(r, ds, out)
                    tr = trace(r)
                    if w is None:
                        w = csv.DictWriter(stream, list(tr[0]))
                        w.writeheader()
                    for t in tr:
                        w.writerow({k: val(v) for k, v in t.items()})
                pair(runs, rows, out)
                print(
                    m,
                    p,
                    [g for g, a in rows.items() if a["clean"]],
                    [g for g, a in rows.items() if a["physical"]],
                    flush=True,
                )
    for m in [400, 600, 800, None]:
        for g in GROUPS:
            sub = [a for a in out["trials"] if a["group"] == g and (not m or a["mass"] == m)]
            ds = [d for d in out["decisions"] if d["group"] == g and (not m or d["mass"] == m)]
            out["summary"].append(
                dict(
                    group=g,
                    mass=m or "all",
                    planned=len(sub),
                    valid=len(sub),
                    rate_clean=np.mean([a["clean"] for a in sub]),
                    **{
                        k: sum(bool(a[k]) for a in sub)
                        for k in [
                            "clean",
                            "lift",
                            "raised",
                            "physical",
                            "physical_hold",
                            "physical_degraded",
                            "joint_stop",
                            "reject",
                        ]
                    },
                    ids=[a["pose"] for a in sub if a["clean"]],
                    failure_counts=dict(Counter(a["reason"].split(":")[0] for a in sub if not a["clean"])),
                    **{k: v for k, v in stage_stats(ds).items() if k != "longest" and k != "reject"},
                    rejected_decisions=sum(not t["accepted"] for t in ds),
                )
            )
    for k, v in out.items():
        save(k, v)
    (ROOT / "run_report.json").write_text(json.dumps(out["trials"], default=lambda x: x.item(), indent=2))
    (ROOT / "failures.jsonl").write_text(
        "".join(json.dumps(t, default=lambda x: x.item()) + "\n" for t in out["trials"] if not t["clean"])
    )


if __name__ == "__main__":
    main()
