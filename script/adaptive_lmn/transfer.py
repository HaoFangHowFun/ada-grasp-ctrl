"""Resolve event, transfer and saturation metrics without filling truncated trajectories."""

from pathlib import Path
import csv
import numpy as np
import mujoco as mj
from frames import Run, read, BASE, GROUPS
from timing import elapsed, STEP
from signals import events, sample
from analyze import save, tags, ROOT
from adaptive_contact_sweep import sha


def load(name: str) -> list:
    with (ROOT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def main() -> None:
    cases = {x["run_id"]: x for x in load("trials")}
    originals = {x["run_id"]: x for x in csv.DictReader((BASE / "trials.csv").open()) if x["group"] == "I"}
    assert len(cases) == 60 and len(originals) == 15
    audit = {x["run_id"]: x for x in load("audit")}
    records, align, validated, initial, raw = [], [], [], [], []
    for row in read(ROOT / "manifest.json")["rows"]:
        r = Run(Path(row["run_path"]))
        key = r.info["run_id"]
        assert row["run_id"] == key and row["exit_code"] == int(r.info["rejected"] > 0)
        a = cases[key]
        if r.group == "I":
            row["runner_sha"] = read(BASE / "manifest.json")["settings"]["code"]["trial.py"]
            for k in "lift clear raised physical_hold clean loss saturated reject sat_steps".split():
                assert a[k] == originals[key][k]
        for k in ("native_sha", "replay_sha", "scene_sha"):
            if r.group == "I":
                assert row[k] == audit[key][k]
            row[k] = audit[key][k]
        row["model_sha"] = sha(r.path / "model.json")
        row["contacts_sha"] = sha(r.path / "contacts.npz")
        row["ticks_sha"] = sha(r.path / "ticks.jsonl")
        raw.append(row)
        f = r.f
        ix = tags(r)
        case = read(r.path / "case.json")
        initial.append(
            dict(
                **ix,
                reset=case["reset"],
                argv=case["argv"],
                plan=case["plan_source"],
                plan_sha=case["plan_sha256"],
                step_n=STEP[r.group],
                first_speed=10 if r.group in "MN" else 20,
                lift_duration=elapsed(r.group, 100),
                qpos=f["qpos"][0],
                qvel=f["qvel"][0],
                command=f["command"][0],
                time_s=f["time_s"][0],
            )
        )
        ev = events(r)
        carry = np.isin(f["phase"], ["lift", "hold"])
        sat = f["saturated"].any(axis=1)
        t = {k + "_s": r.rel(i) if i is not None else None for k, i in ev.items()}
        dt = t["clear_s"] - t["onset_s"] if t["clear_s"] is not None and t["onset_s"] is not None else None
        grip = f["grip"]
        limit = r.excess.max(axis=1)
        lift_steps = int((f["phase"] == "lift").sum())
        complete = lift_steps == round(elapsed(r.group, 100) * 250)
        z = dict(
            **ix,
            exposed=r.lift is not None,
            drop_stop_s=r.rel(r.end) if a["reason"].startswith("drop:") else None,
            penetration_mm=float(a["peak_mm"]),
            **t,
            slip_to_clear_s=dt,
            full_lift_s=lift_steps / 250 if complete else None,
            observed_lift_s=lift_steps / 250 if r.lift is not None else None,
            peak_n=grip.max(),
            peak_sim_s=r.ms[ev["peak"]] / 1000,
            sat_s=sat[1:].sum() / 250,
            sat_pct=sat[1:].mean() * 100,
            total_s=r.end / 250,
            carry_s=carry.sum() / 250,
            carry_sat_s=sat[carry].sum() / 250 if carry.any() else None,
            carry_sat_pct=sat[carry].mean() * 100 if carry.any() else None,
            outside=bool((limit > 0).any()),
            max_excess_deg=np.degrees(max(limit.max(), 0)),
            over5=bool((limit > np.deg2rad(5)).any()),
            over60_s=(grip[1:] > 60).sum() / 250,
            over80_s=(grip[1:] > 80).sum() / 250,
            full_hold=bool((f["phase"] == "hold").sum() == 500),
            max_fz_n=f["hand_fz"][carry].max() if carry.any() else None,
            peak100ms_fz_n=np.convolve(f["hand_fz"][carry], np.ones(25) / 25, "valid").max()
            if carry.sum() >= 25
            else None,
        )
        records.append(z)
        m = mj.MjModel.from_binary_path(str(r.path / "scene.mjb"))
        d = mj.MjData(m)
        errors = []

        def fk(j: int) -> np.ndarray:
            d.qpos[:] = f["qpos"][j]
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            return np.array([d.body("right_hand_flange").xpos[2], d.body("object").xipos[2]])

        for j in sorted({1, r.home, min(r.home + 225, r.end), r.end}):
            errors.append(abs(fk(j - 1) - [r.wrist[j, 2], r.com[j, 2]]))
        validated.append(dict(**ix, steps=r.end, source="contacts.npz", max_fk_error_m=np.max(errors)))
        origin = fk(r.home)
        for axis, marks in [("mm", [5, 10, 15, 20, 30, 40]), ("s", [0.5, 0.9, 1, 1.5, 2])]:
            for mark in marks:
                target = elapsed(r.group, mark) if axis == "mm" else mark
                j = r.home + int(np.floor(target * 250 + 0.5000001))
                item = dict(**ix, axis=axis, mark=mark, requested_s=target, observed=r.lift is not None and j <= r.end)
                if item["observed"]:
                    u = r.tick(j)
                    w, c = 1000 * (fk(j) - origin)
                    item.update(
                        **sample(r, j),
                        frame=j,
                        lift_s=r.rel(j),
                        target_n=u["target"],
                        actual_n=grip[j],
                        predicted_n=u["predicted_n"],
                        fz_n=f["hand_fz"][j],
                        table_n=f["table_fz"][j],
                        fingers=int((f["normal_n"][j, :5] > 0).sum()),
                        base_n=u["base"],
                        slip_n=u["slip_n"],
                        wrist_fk_mm=w,
                        com_fk_mm=c,
                        origin_mm=r.height[j],
                        gap_fk_mm=w - c,
                    )
                    if r.starts[r.ids[j]] == j:
                        item.update(solve_n=sum(u["measured"][::3]), solve_fz=u["fz"])
                align.append(item)
    save("fk", validated)
    save("events", records)
    save("aligned", align)
    save("initial", initial)
    save("raw_index", raw)
    groups = []
    for g in GROUPS:
        for mass in ("all", 400, 600, 800):
            block = [x for x in records if x["group"] == g and mass in ("all", x["mass"])]
            n = len(block)
            assert n == (15 if mass == "all" else 5)
            rr = [cases[x["run_id"]] for x in block]
            line = dict(group=g, mass=mass, n=n)
            for k in "lift clear raised physical_hold clean loss degraded saturated joint_stop".split():
                line[k] = sum(a[k] == "True" for a in rr)
            for k in "full_hold outside over5".split():
                line[k] = sum(x[k] for x in block)
            for k in "sat_s total_s carry_sat_s carry_s over60_s over80_s".split():
                line[k] = sum(x[k] or 0 for x in block)
            line.update(
                drop_stops=sum(x["drop_stop_s"] is not None for x in block),
                no_clear=line["lift"] - line["clear"],
                unexposed=n - line["lift"],
                rejected_ticks=sum(int(a["reject"]) for a in rr),
                sat_pct=100 * line["sat_s"] / line["total_s"],
                carry_sat_pct=100 * line["carry_sat_s"] / line["carry_s"],
                peak_n=max(x["peak_n"] for x in block),
                penetration_mm=max(float(a["peak_mm"]) for a in rr),
            )
            for k in ["clear_s", "slip_to_clear_s", "full_lift_s", "peak_n", "peak100ms_fz_n"]:
                vals = [x[k] for x in block if x[k] is not None]
                line[k + "_n"] = len(vals)
                line[k + "_median"] = np.median(vals) if vals else None
            groups.append(line)
    save("groups", groups)
    lookup = {x["run_id"]: x for x in records}
    comparison = []
    for pair in load("paired"):
        a, b = (lookup[pair[k]] for k in ("left", "right"))
        item = {k: pair[k] for k in ("pair", "pose", "mass", "left", "right", "change")}
        item["both_exposed"] = a["exposed"] and b["exposed"]
        for k in (
            "onset_s confirm_s add_s target20_s actual20_s cap20_s clear_s loss_s drop_stop_s "
            "full_lift_s peak_n penetration_mm peak100ms_fz_n sat_s sat_pct over60_s"
        ).split():
            item["left_" + k], item["right_" + k] = a[k], b[k]
            item["delta_" + k] = b[k] - a[k] if a[k] is not None and b[k] is not None else None
        comparison.append(item)
    save("paired_events", comparison)
    print("max FK error m", max(a["max_fk_error_m"] for a in validated))
    assert max(a["max_fk_error_m"] for a in validated) < 1e-10
    print("PASS", len(records), len(align), len(groups))


if __name__ == "__main__":
    main()
