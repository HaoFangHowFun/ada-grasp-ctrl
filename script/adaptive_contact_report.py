"""Rebuild adaptive contact evidence from frozen execution records only."""

import csv
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from adaptive_contact_sweep import ALL, POSES, MASSES, PILOTS, V5, folder, read, digest, sha, Key
from report_me231a_v5 import evaluate

DIGITS = ("thumb", "index", "middle", "ring", "pinky", "palm")
STRATEGIES = "ABC"
PAIRS = ("BA", "CB", "CA")
DT = 0.004


def write(path: Path, rows: list[dict]) -> None:
    """Keep missing values empty and lists in stable column order."""
    names = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, names)
        w.writeheader()
        w.writerows(rows)


def short(names: list[str]) -> str:
    return "|".join(d.removeprefix("right_") for d in sorted(names))


def first(mask: np.ndarray) -> int | None:
    idx = np.flatnonzero(mask)
    return int(idx[0]) if idx.size else None


def load_frame(f: dict, ix: object) -> dict:
    """Separate integrated contact normals from vertical forces on the mug."""
    n = f["normal_n"][ix]
    z = f["vertical_n"][ix]
    if n.ndim > 1:
        n, z = n.mean(0), z.mean(0)
    total = sum(n[:5])
    row = dict(grip_n=sum(n), hand_fz_n=sum(z), max_share=max(n[:5]) / total if total > 1e-6 else None)
    for i, d in enumerate(DIGITS):
        row[d + "_n"] = n[i]
        row[d + "_fz_n"] = z[i]
        if i < 5:
            row[d + "_share"] = n[i] / total if total > 1e-6 else None
    return row


def trace_files(dest: Path, ep: dict, gate: list[dict], samples: list[dict], strategy: str) -> None:
    """Join controls to endpoint observations without resampling the physics or tracker."""
    by_time = {round(t["time_s"], 7): t for t in gate}
    controls = []
    predictions = []
    for step in ep["steps"]:
        diag = step["diagnostics"]
        t = diag["time_s"]
        sq = diag["phase"] == "squeeze"
        entry = by_time.get(round(t, 7), {}) if sq else {}
        record = dict(
            time_s=t,
            phase=diag["phase"],
            index=diag["control_index"],
            path_length=gate[0]["path_length"],
            strategy=strategy,
            contact_timestamp=diag.get("contact_timestamp", t),
            required=gate[0]["required"],
            contacting=diag.get(
                "contacting_fingers", ["right_" + k for k in diag["observed_digits"] if k in DIGITS[:5]]
            ),
            grip_n=diag["current_sum_force"],
            reference=diag.get("nominal_reference"),
            applied=diag["applied_command"],
            solver=diag.get("solver", diag.get("solver_outcomes")),
            command=step.get("command"),
            target_command=diag.get("bounded_command"),
            squeeze_stop=diag["squeeze_stop"],
        )
        record.update(entry)
        record.setdefault("missing", sorted(set(record["required"]) - set(record["contacting"])))
        record.setdefault("force_ok", record["grip_n"] >= 4.75)
        record.setdefault("full", not record["missing"])
        record.setdefault("legacy", "right_thumb" in record["contacting"] and len(record["contacting"]) >= 3)
        if strategy == "A" and entry:
            record["reason"] = "legacy_lift" if step["grasp_complete"] else "legacy_wait"
        if diag.get("nominal_reference") is not None:
            record["reference"] = diag["nominal_reference"]
        controls.append(record)
        if "minimum" in diag:
            predictions.append(
                dict(
                    solver_time_s=t,
                    minimum_n=diag["minimum"],
                    tracks=diag["tracks"],
                    predicted_n=sum(diag["predicted"][::3]),
                    floor_n=diag["fmin"],
                )
            )
    if not ep["summary"].get("native_termination"):
        controls.append(
            {
                **gate[-1],
                "reason": "legacy_timeout" if strategy == "A" else "failed",
                "phase": "squeeze",
                "strategy": strategy,
                "command": None,
            }
        )
    with (dest / "gate_trace.jsonl").open("w") as stream:
        for i, row in enumerate(controls):
            stream.write(json.dumps(dict(tick=i, trial=str(dest), **row), allow_nan=False) + "\n")
    slips = [e for e in read(dest / "events.json") if e["kind"] == "slip"]
    previous = -np.inf
    i = -1
    with (dest / "load_50hz.jsonl").open("w") as stream:
        for sample in samples:
            # Measurements precede a new solve at that timestamp. Associate the last applied interval.
            while i + 1 < len(predictions) and predictions[i + 1]["solver_time_s"] < sample["time_s"] - 1e-9:
                i += 1
            contact = sample["contacts"]
            fz = dict.fromkeys(DIGITS, 0.0)
            for c in contact:
                digit = c["link"].split("_")[1]
                fz[digit if digit in DIGITS else "palm"] += c["world"][2]
            row = dict(
                time_s=sample["time_s"],
                phase=sample["phase"],
                normal_n=sample["fingers"],
                fz_n=fz,
                digits=[k for k in DIGITS[:5] if sample["fingers"][k] > 0],
                table_n=sample["table_fz"],
                height_m=sample["height"],
                relative=sample["relative"],
                slip_events=[e for e in slips if previous < e["time_s"] <= sample["time_s"] + 1e-9],
                contact_gamma_shear=[(c["id"], c["gamma"], c["shear"]) for c in contact],
                **(predictions[i] if i >= 0 else {}),
            )
            previous = sample["time_s"] + 1e-9
            stream.write(json.dumps(row, allow_nan=False) + "\n")


def compare_original(a: Path, b: Path) -> None:
    """Require exact agreement with all pre-edit replay channels."""
    with np.load(a / "replay.npz") as orig, np.load(b / "replay.npz") as new:
        for k in orig.files:
            np.testing.assert_array_equal(orig[k], new[k], err_msg=str(a) + k)
    old, new = [read(d / "execution_report.json") for d in (a, b)]
    for k in ("status", "error", "phase_events"):
        assert old.get(k) == new.get(k)
    assert old["mpc"].get("native_completion") == new["mpc"].get("native_completion")
    if (a / "mpc_episode.json").exists():
        x, y = [read(d / "mpc_episode.json")["steps"] for d in (a, b)]
        assert len(x) == len(y)
        for left, right in zip(x, y):
            assert left["command"] == right["command"]
            for k in ("time_s", "nominal_reference", "applied_command", "current_sum_force"):
                assert left["diagnostics"].get(k) == right["diagnostics"].get(k)


def analyze(out: Path, key: Key, meta: dict, tables: dict) -> tuple[dict, dict]:
    """Validate one v5 trial and emit time-indexed events, loads and joint budgets."""
    family, c, m, s = key
    dest = folder(out, key)
    case, model, result, ep, rep = [
        read(dest / (p + ".json")) for p in ("case", "model", "execution_report", "mpc_episode", "replay")
    ]
    settings = case["settings"]
    assert settings["squeeze_strategy"] == s and settings["mode"] == "load_adaptive"
    assert case["actual_kg"] == m / 1000 and model["full_placement"] and model["policy_target"] == 5
    assert case["plan_sha256"] == meta["plans"][c][family]
    assert read(dest / "inputs.json")["inputs_hash"] == digest([digest(meta), key])
    assert rep["active_rad"] == rep["original_rad"] and rep["extension_deg"] == 0
    assert model["names"][51] == "right_pinky_CMC" and model["force"][51] == model["joint_force"][51] == [
        -0.5285,
        0.5285,
    ]
    assert model["mapping"] == np.eye(28).tolist()
    assert (
        result["timestep_s"] == DT
        and result["reference_hz"] == 50
        and not result["gravity_environment"]["global_gravity_enabled"]
    )
    assert rep["experiment"]["sliding_friction"] == [0.5] and all(x["factor"] == 1 for x in rep["experiment"]["gains"])
    np.testing.assert_allclose(rep["experiment"]["inertia"], np.array(case["unit_inertia"]) * m / 1000)
    base = dict(family=family, pose=c, mass_g=m, strategy=s)
    metrics = evaluate(dest)
    gate = ep["summary"]["squeeze_search"]
    a, b = gate[0], gate[-1]
    done = a["time_s"]
    decision = b["time_s"]
    times = {e["phase"]: e["start_s"] for e in result["phase_events"]}
    lift = times.get("lift")
    assert len(gate) <= (45 if s == "A" else 21)
    np.testing.assert_allclose([x["elapsed"] for x in gate], np.arange(len(gate)) * 0.1, atol=1e-9)
    assert a["index"] == model["path_length"] and len({x["time_s"] for x in gate}) == len(gate)
    if lift is not None:
        assert abs(lift - decision) < 1e-9 and b["legacy"] and b["force_ok"]
        assert s == "A" or b["full"] or b["expired"]
        np.testing.assert_array_equal(result["mpc"]["hand_posture_capture"]["reference"], b["applied"][6:])
    elif s != "A":
        assert b["expired"] and not (b["legacy"] and b["force_ok"])
    reason = ("legacy" if lift is not None else "legacy_timeout") if s == "A" else b["reason"]
    samples = [json.loads(x) for x in (dest / "measurements.jsonl").read_text().splitlines()]
    np.testing.assert_allclose(np.diff([x["time_s"] for x in samples]), 0.02)
    trace_files(dest, ep, gate, samples, s)
    with np.load(dest / "replay.npz") as archive:
        f = {k: archive[k] for k in archive.files if k not in ("candidate", "optimizer")}
    t = f["time_s"]
    np.testing.assert_allclose(np.diff(t), DT)
    assert np.all(f["object_force_n"] == [0, 0, -m / 100])
    np.testing.assert_allclose(f["normal_n"].sum(1), f["grip"], atol=1e-9)
    np.testing.assert_allclose(f["vertical_n"].sum(1), f["hand_fz"], atol=1e-9)

    def idx(time: float) -> int:
        return int(round((time - t[0]) / DT))

    start, end = idx(done), idx(decision)
    lift_ix = np.flatnonzero(f["phase"] == "lift")
    h = np.flatnonzero(f["phase"] == "hold")
    if lift is not None:
        assert lift_ix[0] == end + 1
        np.testing.assert_array_equal(f["command"][end, 34:], b["applied"][6:])
    if metrics["clean"]:
        assert len(h) == 500 and len(lift_ix) == 1250
    q = np.degrees(f["qpos"][:, model["qpos"]])
    tq = f["torque"]
    lim = np.degrees(model["limits"])
    cap = np.minimum(
        *[
            np.where(
                model["joint_limited" if k == "joint_force" else "force_limited"], np.array(model[k])[:, 1], np.inf
            )
            for k in ("force", "joint_force")
        ]
    )
    sat = abs(tq) >= cap - 1e-8
    excess = np.maximum(lim[:, 0] - q, q - lim[:, 1])

    def when(mask: np.ndarray) -> float | None:
        hit = first(mask)
        return t[hit] if hit is not None else None

    def clocks(tm: float | None) -> dict:
        return dict(
            sim_s=tm,
            done_s=tm - done if tm is not None else None,
            lift_s=tm - lift if tm is not None and lift is not None else None,
        )

    events = dict(
        path_complete=done,
        first_legacy=next((g["time_s"] for g in gate if g["legacy"] and g["force_ok"]), None),
        first_full=next((g["time_s"] for g in gate if g["full"]), None),
        gate=decision,
        lift=lift,
        first_lift_sample=t[lift_ix[0]] if len(lift_ix) else None,
        hold=times.get("hold"),
        protection=t[-1] if metrics["joint_abort"] else None,
    )
    clear = (f["table_contacts"] == 0) & (f["table_fz"] <= 0.2) & np.isin(f["phase"], ["lift", "hold"])
    events["instant_clear"] = when(clear)
    events["instant_recontact"] = when(~clear & np.r_[False, clear[:-1]])
    sustained = first(np.convolve(clear.astype(int), np.ones(8, int), mode="valid") == 8)
    events["clear"] = t[sustained] if sustained is not None else None
    events["recontact"] = when((t > t[sustained]) & ~clear) if sustained is not None else None
    for j, name in enumerate(model["names"]):
        for scope, ix in (("trial", np.arange(1, len(t))), ("lift", lift_ix), ("carry", np.r_[lift_ix, h])):
            if not len(ix):
                continue

            def onset(mask: np.ndarray) -> float | None:
                pos = first(mask[ix])
                return t[ix[pos]] if pos is not None else None

            item = dict(
                **base,
                joint=name,
                scope=scope,
                lower_deg=lim[j, 0],
                upper_deg=lim[j, 1],
                cap_nm=cap[j] if np.isfinite(cap[j]) else None,
                observed_s=len(ix) * DT,
                cmd_min_deg=np.degrees(f["command"][ix, j]).min(),
                cmd_max_deg=np.degrees(f["command"][ix, j]).max(),
                min_deg=q[ix, j].min(),
                max_deg=q[ix, j].max(),
                peak_nm=abs(tq[ix, j]).max(),
                saturation_sim_s=onset(sat[:, j]),
                saturation_duration_s=sat[ix, j].sum() * DT,
                negative_sim_s=onset(q[:, j] < 0),
                outside_sim_s=onset(excess[:, j] > 0),
                excess_deg=max(0, excess[ix, j].max()),
                over_5deg_sim_s=onset(excess[:, j] > 5),
                stop_sim_s=events["protection"] if name == metrics["first_joint"] else None,
            )
            tables["joint_events"].append(item)
            if j == 51 and scope == "lift":
                for k in ("saturation", "negative", "outside", "over_5deg"):
                    events["cmc_" + k] = item[k + "_sim_s"]
    for k in ("cmc_saturation", "cmc_negative", "cmc_outside", "cmc_over_5deg"):
        events.setdefault(k, None)
    for name, tm in events.items():
        tables["events"].append(dict(**base, event=name, **clocks(tm), frame=idx(tm) if tm is not None else None))
    normal = f["normal_n"]
    for j, digit in enumerate(DIGITS):
        for i in np.flatnonzero(np.diff((normal[:, j] > 1e-6).astype(int), prepend=0)):
            tables["contact_events"].append(
                dict(
                    **base,
                    digit=digit,
                    **clocks(t[i]),
                    frame=i,
                    event="contact" if normal[i, j] > 1e-6 else "lost",
                    normal_n=normal[i, j],
                    fz_n=f["vertical_n"][i, j],
                )
            )
    active = []
    moved = []
    gained = []
    retained = []
    for name, final in b["ratios"].items():
        digit = name[6:]
        j = DIGITS.index(digit)
        ix = [i for i, n in enumerate(model["names"]) if n.startswith(name + "_")]
        steps = [g for g in gate if g["ratios"][name]["effective"] > g["ratios"][name]["before"] + 1e-12]
        for g in steps:
            assert s == "C" and name in g["missing"] and g["elapsed"] < 2 - 1e-9
            assert g["ratios"][name]["effective"] <= min(2, g["ratios"][name]["before"] + 0.05) + 1e-10
        first_step = idx(steps[0]["time_s"]) if steps else start

        def travel(x: np.ndarray) -> float:
            return float(abs(x[first_step : end + 1, ix] - x[first_step, ix]).max())

        movement = travel(q)
        added = next(
            (g["time_s"] for g in gate if steps and g["time_s"] > steps[0]["time_s"] and name in g["contacting"]), None
        )
        if steps:
            active.append(digit)
            if movement > 1e-6:
                moved.append(digit)
            if added is not None:
                gained.append(digit)
                if sustained is not None and normal[sustained, j] > 1e-6:
                    retained.append(digit)
        tables["digits"].append(
            dict(
                **base,
                digit=digit,
                initial=final["initial"],
                effective=final["effective"],
                increments=len(steps),
                max_move_deg=movement,
                max_applied_change_deg=travel(np.degrees(f["command"])),
                contact_added_sim_s=added,
                retained_at_clear=digit in retained if sustained is not None else None,
                clear_n=normal[sustained, j] if sustained is not None else None,
                clear_fz_n=f["vertical_n"][sustained, j] if sustained is not None else None,
                states="|".join(sorted({g["ratios"][name]["status"] for g in gate})),
            )
        )
    alignment = {600: 0.620, 800: 0.548}.get(m) if c == "c0263" else None
    offsets = {"lift_0.5": 0.5, "historical": alignment}
    points = {
        k: idx(v) if v is not None else None
        for k, v in events.items()
        if k in ("gate", "path_complete", "clear", "cmc_saturation", "cmc_outside", "protection", "first_lift_sample")
    }
    points.update(
        {
            k: idx(lift + v) if lift is not None and v is not None and t[-1] >= lift + v - 1e-9 else None
            for k, v in offsets.items()
        }
    )
    points["lift_end"] = lift_ix[-1] if len(lift_ix) == 1250 else None
    points["hold_mean"] = h if len(h) else None
    for label, i in points.items():
        row = dict(**base, event=label)
        if i is not None:
            sample = load_frame(f, i)
            if label in ("gate", "path_complete"):
                # Gate contacts are observed after forward(), one integration interval after the replay force.
                meas = next(v for v in samples if abs(v["time_s"] - t[i]) < 1e-8)
                z = dict.fromkeys(DIGITS, 0.0)
                for ct in meas["contacts"]:
                    d = ct["link"].split("_")[1]
                    z[d if d in DIGITS else "palm"] += ct["world"][2]
                names = np.array([meas["fingers"][d] for d in DIGITS])
                sample = load_frame({"normal_n": names[None, :], "vertical_n": np.array([list(z.values())])}, 0)
                sample["decision_grip_n"] = (a if label == "path_complete" else b)["grip_n"]

            def avg(x: np.ndarray) -> float:
                return float(np.mean(x[i]))

            tm = t[i] if label != "hold_mean" else None
            row.update(
                **sample,
                **clocks(tm),
                table_n=meas["table_fz"] if label in ("gate", "path_complete") else avg(f["table_fz"]),
                table_contacts=avg(f["table_contacts"]),
                height_mm=1000 * (avg(f["height_m"]) - f["height_m"][end]),
                cmc_cmd_deg=np.degrees(avg(f["command"][:, 51])),
                cmc_deg=avg(q[:, 51]),
                torque_nm=avg(tq[:, 51]),
                contact_nm=avg(f["contact_nm"]),
                limit_nm=avg(f["limit_nm"]),
                passive_nm=avg(f["passive_nm"]),
                other_constraint_nm=avg(f["constraint_torque"][:, 51] - f["contact_nm"] - f["limit_nm"]),
            )
        tables["loads"].append(row)
    diag = [step["diagnostics"] for step in ep["steps"] if step.get("command") is not None]
    solvetimes = [1000 * d["t_ctrl_opt"] for d in diag if "t_ctrl_opt" in d]
    outcome = metrics["outcome"]
    if metrics["degraded"] and not result.get("error"):
        outcome = "solver_degraded"
    if result.get("status") == "solver_degraded":
        outcome = "solver_degraded"
    config = case["config"]
    comparable = {**config, "mpc": {k: v for k, v in config["mpc"].items() if k != "squeeze_strategy"}}
    row = dict(
        **base,
        clean=metrics["clean"],
        outcome=outcome,
        gate=reason,
        wait_s=round(decision - done, 6),
        at_done=short(a["contacting"]),
        missing=short(a["missing"]),
        full=a["full"],
        force_ok=a["force_ok"],
        room=any(a["ratios"][k]["initial"] < 2 - 1e-10 for k in a["missing"]),
        gate_digits=short(b["contacting"]),
        gate_missing=short(b["missing"]),
        gate_force_n=b["grip_n"],
        missing_thumb=b["missing_thumb"],
        too_few=b["too_few"],
        insufficient_force=not b["force_ok"],
        hit_cap=short([k for k, v in b["ratios"].items() if v["effective"] >= 2 - 1e-10]),
        lifted=bool(len(lift_ix)),
        lift_steps=len(lift_ix),
        hold_steps=len(h),
        hold_ok=metrics["airborne"],
        lift_ok=metrics["lift_ok"],
        joint_abort=metrics["joint_abort"],
        joint=metrics["first_joint"],
        degraded=metrics["degraded"],
        rejected=metrics["rejected"],
        slip_events=metrics["slip_events"],
        gamma_cap_solves=metrics["cap_hits"],
        mean_solve_ms=np.mean(solvetimes) if solvetimes else None,
        drift_mm=metrics["drift_mm"],
        drift_deg=metrics["drift_deg"],
        active="|".join(active),
        moved="|".join(moved),
        added="|".join(gained),
        retained="|".join(retained) if sustained is not None else None,
        search_mm=1000 * np.linalg.norm(f["object_xpos"][start : end + 1] - f["object_xpos"][start], axis=1).max(),
        clear_s=t[sustained] - lift if sustained is not None else None,
        cmc_sat_s=DT * sat[lift_ix, 51].sum() if len(lift_ix) else None,
        cmc_peak_nm=max(abs(tq[lift_ix, 51])) if len(lift_ix) else None,
        cmc_min_deg=min(q[lift_ix, 51]) if len(lift_ix) else None,
        cmc_negative=bool(np.any(q[lift_ix, 51] < 0)) if len(lift_ix) else None,
        cmc_stop=metrics["first_joint"] == "right_pinky_CMC",
        error=result.get("error"),
        reset=case["reset"],
        plan=case["plan_sha256"],
        inputs_hash=read(dest / "inputs.json")["inputs_hash"],
        model_hash=digest(model),
        gain_hash=digest(rep["experiment"]["gains"]),
        com=digest(rep["experiment"]["com"]),
        inertia_hash=digest(rep["experiment"]["inertia"]),
        geometry_hash=digest({p.name: sha(p) for p in (dest / "geometry").iterdir()}),
        config_hash=digest(config),
        common_config_hash=digest(comparable),
        settings_hash=digest(settings),
        raw=str(dest.relative_to(out)),
    )
    for label, ix in (("lift", lift_ix), ("hold", h)):
        for name, fn in (("peak", np.max), ("p95", lambda v: np.percentile(v, 95)), ("mean", np.mean)):
            row[f"{label}_{name}_n"] = fn(f["grip"][ix]) if len(ix) else None
    tables["trials"].append(row)
    for g in gate:
        tables["gate_samples"].append(
            dict(
                **base,
                time_s=g["time_s"],
                elapsed_s=g["elapsed"],
                grip_n=g["grip_n"],
                contacts=short(g["contacting"]),
                **{n[6:]: v["effective"] for n, v in g["ratios"].items()},
            )
        )
    for j in range(max(0, len(lift_ix))):
        if c != "c0263":
            break
        i = lift_ix[j]
        tables["overload"].append(
            dict(
                **base,
                lift_s=t[i] - lift,
                grip_n=f["grip"][i],
                table_n=f["table_fz"][i],
                pinky_share=normal[i, 4] / sum(normal[i, :5]) if sum(normal[i, :5]) > 1e-6 else None,
                cmc_deg=q[i, 51],
                command_deg=np.degrees(f["command"][i, 51]),
                height_mm=1000 * (f["height_m"][i] - f["height_m"][end]),
                torque_nm=tq[i, 51],
                contact_nm=f["contact_nm"][i],
                limit_nm=f["limit_nm"][i],
                passive_nm=f["passive_nm"][i],
                other_constraint_nm=f["constraint_torque"][i, 51] - f["contact_nm"][i] - f["limit_nm"][i],
                **dict(zip(DIGITS, normal[i])),
            )
        )
    return row, dict(f=f, lift_ix=lift_ix, h=h, end=end, start=start, sat=sat[:, 51], samples=samples)


def window(run: dict, count: int, hold: bool = False) -> dict:
    """Compute load and palm-relative drift over exactly the shared physical horizon."""
    f = run["f"]
    ix = (run["h"] if hold else run["lift_ix"])[:count]
    if not len(ix):
        return {}
    r = load_frame(f, ix)
    rel = np.array(
        [
            a["relative"]
            for a in run["samples"]
            if a["phase"] == ("hold" if hold else "lift") and a["time_s"] <= f["time_s"][ix[-1]] + 1e-9
        ]
    )
    if len(rel):
        r["drift_mm"] = 1000 * np.linalg.norm(rel[:, :3, 3] - rel[0, :3, 3], axis=1).max()
        r["drift_deg"] = np.degrees(Rotation.from_matrix(rel[:, :3, :3] @ rel[0, :3, :3].T).magnitude()).max()
    r.update(sat_s=run["sat"][ix].sum() * DT, peak_nm=max(abs(f["torque"][ix, 51])), duration_s=count * DT)
    return r


def paired(tables: dict) -> None:
    for fam, m in product("PU", MASSES):
        block = [r for r in tables["trials"] if r["family"] == fam and r["mass_g"] == m]
        for s in STRATEGIES:
            rows = [r for r in block if r["strategy"] == s]
            assert len(rows) == 5
            waits = [r["wait_s"] for r in rows]
            success = sum(r["clean"] for r in rows)
            count = Counter(r["outcome"] for r in rows)
            tables["summary"].append(
                dict(
                    family=fam,
                    mass_g=m,
                    strategy=s,
                    success=success,
                    n=len(rows),
                    pct=20 * success,
                    lifted=sum(r["lifted"] for r in rows),
                    not_lifted=sum(not r["lifted"] for r in rows),
                    median_s=np.median(waits),
                    max_s=max(waits),
                    partial=sum(r["gate"] == "partial_timeout" for r in rows),
                    joint_stops=sum(r["joint_abort"] for r in rows),
                    rejections=sum(r["degraded"] for r in rows),
                    search=sum(bool(r["active"]) for r in rows),
                    **{
                        "outcome_" + k: count[k]
                        for k in ("clean", "missing_grasp", "solver_degraded", "live_joint_limit_overshoot", "drop")
                    },
                )
            )
        for pair in PAIRS:
            labels = defaultdict(list)
            for pose in POSES:
                x, y = [next(r for r in block if r["strategy"] == s and r["pose"] == pose) for s in pair]
                result = {
                    (True, False): "gain",
                    (False, True): "loss",
                    (True, True): "both_clean",
                    (False, False): "both_failed",
                }[x["clean"], y["clean"]]
                labels[result].append(pose)
                tables["matched"].append(
                    dict(
                        family=fam,
                        mass_g=m,
                        pose=pose,
                        comparison=pair,
                        result=result,
                        after=x["outcome"],
                        before=y["outcome"],
                        wait_delta_s=x["wait_s"] - y["wait_s"],
                        a_full=next(r["full"] for r in block if r["pose"] == pose and r["strategy"] == "A"),
                    )
                )
            tables["paired"].append(
                dict(
                    family=fam,
                    mass_g=m,
                    comparison=pair,
                    n=5,
                    delta_pp=20 * (len(labels["gain"]) - len(labels["loss"])),
                    **{k + "_n": len(labels[k]) for k in ("gain", "loss", "both_clean", "both_failed")},
                    **{k: "|".join(labels[k]) for k in ("gain", "loss", "both_clean", "both_failed")},
                )
            )
    strata = defaultdict(list)
    for row in tables["trials"]:
        if row["strategy"] == "A":
            strata[row["family"], row["full"], row["force_ok"], row["room"]].append(row)
    for (family, full, force, room), a in strata.items():
        members = [
            r
            for r in tables["trials"]
            if r["family"] == family and any((r["pose"], r["mass_g"]) == (v["pose"], v["mass_g"]) for v in a)
        ]
        cc = [r for r in members if r["strategy"] == "C"]
        tables["strata"].append(
            dict(
                family=family,
                full=full,
                force_ok=force,
                room=room,
                n=len(a),
                **{s: sum(r["clean"] for r in members if r["strategy"] == s) for s in STRATEGIES},
                **{k: sum(bool(r[k]) for r in cc) for k in ("active", "moved", "added", "retained")},
            )
        )


def publish(out: Path) -> None:
    """Audit all keys and pair within each family, pose and mass only."""
    counts = defaultdict(list)
    spec = read(out / "manifest.json")
    assert len(ALL) == len(set(ALL)) == 90
    for family, c, m in product("PU", POSES, MASSES):
        group = {s: analyze(out, (family, c, m, s), spec, counts) for s in STRATEGIES}
        baseline = group["A"][1]
        for k in (
            "plan",
            "reset",
            "gain_hash",
            "inertia_hash",
            "model_hash",
            "com",
            "geometry_hash",
            "common_config_hash",
        ):
            assert len({r[k] for r, _ in group.values()}) == 1, (k, c, m)
        for s in "BC":
            x = group[s][1]
            n = x["start"] + 1
            assert baseline["start"] == x["start"]
            for k in ("qpos", "qvel", "nominal", "command", "time_s", "grip", "torque", "normal_n", "phase"):
                np.testing.assert_array_equal(baseline["f"][k][:n], x["f"][k][:n], err_msg=f"{family} {c} {m} {s} {k}")
        for pair in PAIRS:
            n = min(len(group[s][1]["lift_ix"]) for s in pair)
            for s in pair:
                row, run = group[s]
                for ishold in (False, True):
                    if ishold and not all(group[z][0]["clean"] for z in pair):
                        continue
                    counts["common_window"].append(
                        dict(
                            family=family,
                            pose=c,
                            mass_g=m,
                            comparison=pair,
                            strategy=s,
                            phase="hold" if ishold else "lift",
                            **window(run, 500 if ishold else n, ishold),
                        )
                    )
        print(family, c, m, flush=True)
    for c, m in PILOTS:
        old = out / "original" / f"{c}_{m}"
        if old.exists():
            compare_original(old, folder(out, ("P", c, m, "A")))
    for method in ("position", "coorgrasp"):
        check = out / "verification" / method
        if check.exists():
            compare_original(V5 / "primary/mug_c0263" / (method + "_600"), check)
    paired(counts)
    for k, rows in counts.items():
        write(out / (k + ".csv"), rows)
    from adaptive_contact_figures import render

    render(out)
    print("Verified", len(counts["trials"]), "trials", flush=True)
