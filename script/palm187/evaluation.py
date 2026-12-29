"""Verify immutable raw data, derive solve costs and compute matched trial outcomes."""

from pathlib import Path
import json
import csv
import hashlib
import pickle
import gzip
import numpy as np
from scipy.spatial.transform import Rotation
from provenance import read


def save(p: Path, data: dict) -> None:
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(data, allow_nan=False, indent=1, default=lambda x: x.item()))
    t.replace(p)


def csvfile(path: Path, rows: list) -> None:
    if not rows:
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        c = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        c.writeheader()
        c.writerows(rows)
    tmp.replace(path)


def avg(values: list) -> float | None:
    return float(np.mean(values)) if len(values) else None


def quad(a: np.ndarray, x: np.ndarray) -> float:
    return float(x @ a @ x)


def terms(s: dict) -> dict:
    x = s["result"]["x"]
    w = s["weights_and_inputs"]
    value = float(s["result"]["fun"])
    if not np.isfinite(x).all() or not np.isfinite(value):
        return dict(nonfinite=True)
    if s["solver"] == "wrench_balance":
        return dict(wrench=quad(w["w_wrench"], w["contact_G"] @ x))
    u, h = x[:28], x[28:]
    if s["solver"] == "load_adaptive":
        z = s["split"]
        residual = h - z["f"] - z["B"] @ (u - z["b"])
        residual[::3] = 0
        a = w["e"] + u
        t = dict(
            arm=quad(w["Q"][:6, :6], a[:6]),
            increment=quad(w["R"], u),
            smooth=10 * sum((u - w["previous"]) ** 2),
            force_combined=quad(w["H"], h),
            tangential=0.1 * (residual @ residual),
            grip=w["wf"] * max(0, z["floor"] - sum(h[::3])) ** 2,
        )
        predicted = float(h[::3].sum())
        t.update(excess=w.get("wplus", 0.0) * max(0, predicted - z["floor"]) ** 2)
        if w["actual"]:
            y = s["predict"]
            prediction = y["q"][6:] + u[6:] - y["compliance"] @ (h - y["f"])
            t["posture_actual"] = w["weights"] @ ((prediction - w["measured_entry"]) ** 2)
            t["predicted_actual_rad"] = json.dumps(prediction.tolist())
        else:
            t["hand"] = w["command_weights"] @ (a[6:] ** 2)
    else:
        a = w["doa2dof_matrix"] @ (w["current_qpos_a"] + u)
        target = w["hand_posture_reference"] if w["maintain_posture"] else w["target_qpos_f"][6:]
        t = dict(
            hand=quad(w["w_q_hand"], a[6:] - target),
            increment=quad(w["w_dqa"], u / w["dt"]),
            smooth=quad(w["w_ddqa"], (u - w["last_delta_qpos_a"]) / w["dt"] ** 2),
        )
        if len(h):
            if w["stage"] == 1:
                t["motion"] = quad(w["w_cp"], w["contact_jaco_all"] @ u)
            elif w["stage"] == 2:
                t.update(
                    wrench=quad(w["w_wrench"], w["contact_grasp_matrix"] @ h),
                    tangential=quad(w["w_cf"], h - w["contact_force_all"] - w["stiffness_jaco"] @ u),
                    equal_joint=quad(w["w_equal_joint_force"], w["contact_jaco_h"][::3].T @ h[::3]),
                )
        if w["stage"] == 1 and w["use_arm_motion"]:
            t["base_pose_by_subtraction"] = value - sum(t.values())
    t["reconstruction_error"] = value - sum(q for q in t.values() if not isinstance(q, str))
    if s["solver"] == "load_adaptive":
        t.update(
            w_minus=w["wf"],
            w_plus=w.get("wplus", 0.0),
            predicted_N=predicted,
            deficit_raw=max(0, z["floor"] - predicted) ** 2,
            excess_raw=max(0, predicted - z["floor"]) ** 2,
            increment_raw=float(u @ u),
            smooth_raw=float((u - w["previous"]) @ (u - w["previous"])),
            tangential_raw=float(residual @ residual),
            posture_raw=t.get("posture_actual", 0.0) / 100,
        )
    return t


def controller(root: Path, out: Path, ex: dict, method: str, settings: dict) -> dict:
    with gzip.open(root / "control.pkl.gz", "rb") as stream:
        raw = pickle.load(stream)
    episode = read(root / "mpc_episode.json") if (root / "mpc_episode.json").exists() else {}
    diag = episode.get("solver_diagnostics", [])
    steps = episode.get("steps", [])
    if episode:
        assert episode["settings"] == settings
    rawsolves = raw["solves"]
    nonlin = [i for i in diag if not i["solver"].startswith("linear:")]
    assert len(rawsolves) == len(nonlin), (root, len(rawsolves), len(nonlin))
    solve_rows = []
    for j, (s, item) in enumerate(zip(rawsolves, nonlin)):
        assert s["solver"] == item["solver"], (s["solver"], item["solver"])
        solve_rows.append(
            dict(
                index=j,
                phase=s["phase"],
                time_s=s["time"],
                solver=s["solver"],
                stage=s["stage"],
                accepted=int(item["accepted"]),
                elapsed_ms=1000 * s["seconds"],
                objective=s["result"]["fun"],
                **terms(s),
            )
        )
    csvfile(out / "objectives.csv", solve_rows)
    decisions = []
    ref = None
    for i, z in enumerate(raw["decisions"]):
        entry = steps[z["record_start"]] if z["record_end"] > z["record_start"] else {}
        a = entry.get("diagnostics", {})
        phase = z["phase"]
        if "problem" in z:
            assert z["problem"]["dt"] == 0.1
        if phase == "lift" and method == "load_adaptive" and "lift_posture_group" in a:
            assert (
                a["lift_posture_group"] == "E"
                and a["posture_contact_mask"] is False
                and np.all(np.array(a["position_weights"])[6:] == 100)
            )
            if ref is None:
                ref = a["hand_posture_reference"]
            assert ref == a["hand_posture_reference"] == episode["summary"]["hand_posture_capture"]["reference"]
        if phase == "hold":
            assert "lift_posture_group" not in a
        target = a.get("fmin") if phase in ("lift", "hold") else a.get("desired_sum_force")
        decisions.append(
            dict(
                index=i,
                phase=phase,
                time_s=z["time"],
                target_N=target,
                measured_N=a.get("current_sum_force"),
                elapsed_ms=z["wall_s"] * 1000,
                ctrl_opt_ms=1000 * a["t_ctrl_opt"] if "t_ctrl_opt" in a else None,
                solve_start=z["solve_start"],
                solve_end=z["solve_end"],
                slip_N=a.get("slip_n"),
                raised=a.get("raised"),
                memory=a.get("memory"),
                predicted_actual_rad=json.dumps(a.get("predicted_actual")),
                command=json.dumps(entry.get("command")),
                reference=json.dumps(a.get("hand_posture_reference", a.get("nominal_reference"))),
            )
        )
    csvfile(out / "decisions.csv", decisions)
    commands = [s for s in solve_rows if s["solver"] != "wrench_balance"]
    durations = [x["elapsed_ms"] for x in commands]
    rejected = sum(not i["accepted"] for i in diag)
    summary = dict(
        decisions=len(decisions),
        solver_calls=len(solve_rows),
        rejected_all=rejected,
        command_solves=len(commands),
        command_accepted=sum(x["accepted"] for x in commands),
        command_ms=avg(durations),
        decision_ms=avg([x["elapsed_ms"] for x in decisions]),
        solver_degraded=int(bool(rejected or ex["mpc"].get("solver_degraded"))),
        max_cost_residual=max(
            [abs(s["reconstruction_error"]) for s in solve_rows if "reconstruction_error" in s] or [0]
        ),
        adaptive_posture_verified=int(ref is not None),
        compensation_ticks=sum(bool(t["raised"]) for t in decisions),
    )
    for ph in ("squeeze", "lift", "hold"):
        targets = [x["target_N"] for x in decisions if x["phase"] == ph and x["target_N"] is not None]
        summary[ph + "_target_N"] = avg(targets)
        summary[ph + "_peak_target_N"] = max(targets, default=None)
        summary[ph + "_target_ticks"] = len(targets)
    return summary


def assess(row: dict, root: Path, done: dict) -> dict:
    """Apply the archived v5 reduction to a new unpublished trial."""
    out = root
    method = row["method"]
    g = row["mass_g"]
    ex = read(root / "execution_report.json")
    assert ex["experiment"]["gains"] == row["gains"] and ex["experiment"]["mass_kg"] == g / 1000
    assert ex["timestep_s"] == 0.004 and ex["reference_hz"] == 50 and ex["substeps"] == 5
    assert ex["experiment"]["sliding_friction"] in ([], [row["exp"]["physical_mu"]])
    result = {
        k: row[k]
        for k in ("id", "key", "candidate", "mass_g", "method", "plan", "reset", "pre", "fingerprint", "group")
    }
    result.update(
        status=done["status"],
        error=done["error"],
        last_phase=ex["phase_events"][-1]["phase"],
        seconds_wall=done["elapsed"],
        runtime_mu=done["runtime_mu"],
    )
    result.update(controller(root, out, ex, method, row["settings"]))
    times = {p["phase"]: p["actual_duration_s"] for p in ex["phase_events"]}
    with np.load(root / "replay.npz") as z:
        f = {
            k: z[k]
            for k in [
                "time_s",
                "phase",
                "grip",
                "height_m",
                "table_contacts",
                "command",
                "qpos",
                "qvel",
                "relative_palm",
                "object_force_n",
                "normal_n",
                "actuator_clipped",
                "warmstart",
                "object_q",
                "torque",
                "object_v",
                "ctrl_full",
            ]
        }
    n = len(f["time_s"])
    assert all(len(a) == n for a in f.values()) and n == done["frames"]
    np.testing.assert_allclose(np.diff(f["time_s"]), 0.004, atol=1e-11, rtol=0)
    np.testing.assert_array_equal(f["object_force_n"], np.tile([0, 0, -g / 100], (n, 1)))
    np.testing.assert_allclose(f["normal_n"].sum(axis=1), f["grip"], atol=1e-9)
    result["initial_sha256"] = hashlib.sha256(
        b"".join(f[k][0].tobytes() for k in ["time_s", "qpos", "qvel", "ctrl_full", "warmstart"])
    ).hexdigest()
    result["frames"] = n
    with np.load(root / "contacts.npz") as contacts:
        offsets = contacts["offsets"]
        assert len(offsets) == n + 1 and min(np.diff(offsets)) >= 0
        assert all(len(contacts[k]) == offsets[-1] for k in ["geom", "position", "frame", "dist", "wrench", "friction"])
        result["contacts"] = int(offsets[-1])
    with (root / "measurements.jsonl").open() as fs:
        samples = [json.loads(line) for line in fs]
    lift = np.flatnonzero(f["phase"] == "lift")
    hold = np.flatnonzero(f["phase"] == "hold")
    carry = np.r_[lift, hold].astype(int)
    height = f["height_m"]
    grip = f["grip"]
    base = ex["pre_lift_pose"][2][3] if ex["pre_lift_pose"] else None
    airborne = (height >= (base + 0.03 if base is not None else np.inf)) & (grip > 0) & (f["table_contacts"] == 0)
    raised = len(lift) == 1250 and airborne[lift[-1]]
    held = len(hold) == 500 and airborne[hold].all()
    loss = bool(len(carry) and (grip[carry] <= 0).any())

    def retained(r: dict) -> bool:
        return r["grip"] > 0 and not r["supported"] and r["lift"] >= 0.03

    ll = [r for r in samples if r["phase"] == "lift"]
    hh = [r for r in samples if r["phase"] == "hold"]
    v3 = bool(ll and retained(ll[-1]) and hh and times.get("hold", 0) >= 2 - 1e-8 and all(map(retained, hh)))
    gate = ex["mpc"].get("native_termination", "nominal" if method == "position" else "not_reached")
    physical = bool(held and ex["pipeline_completed"])
    clean = bool(
        v3
        and physical
        and not loss
        and not result["solver_degraded"]
        and ex["status"] == "completed"
        and gate in ["native_complete", "nominal"]
    )
    has_drop = bool(len(carry) and np.any(np.maximum.accumulate(airborne[carry]) & ~airborne[carry]))
    reason = (done["error"] or "").split(":")[0]
    if result["status"] == "solver_degraded":
        reason = "solver_degraded"
    if not reason and not clean:
        reason = (
            "grip_loss"
            if loss
            else "drop_after_liftoff"
            if has_drop
            else "lift_failed"
            if not raised
            else "hold_failed"
            if not held
            else "gate_or_degradation"
        )
    result.update(
        lift_entered=int(bool(len(lift))),
        lift_ok=int(raised),
        hold_entered=int(bool(len(hold))),
        hold_ok=int(held),
        physical_success=int(physical),
        v5_clean=int(clean),
        reason=reason or "clean",
        gate=gate,
        grip_loss=int(loss),
        drop_after_30mm=int(has_drop),
        lift_frames=len(lift),
        hold_frames=len(hold),
        lift_end_mm=1000 * (height[lift[-1]] - base) if len(lift) == 1250 else None,
        hold_min_mm=1000 * (height[hold].min() - base) if len(hold) == 500 else None,
        saturation_frames=int(f["actuator_clipped"].any(axis=1).sum()),
        episode_peak_N=grip.max(),
    )
    for phase, duration in times.items():
        result[phase + "_s"] = duration
    for phase in ["grasp", "squeeze", "lift", "hold"]:
        ids = np.flatnonzero(f["phase"] == phase)
        result[phase + "_observed_N"] = avg(grip[ids])
        result[phase + "_observed_peak_N"] = float(grip[ids].max()) if len(ids) else None
    # Stable windows require a full physical hold, continuous grip and no post-liftoff return.
    stable = physical and raised and not loss and not has_drop
    result["stable_window"] = int(stable)
    if stable:
        start = lift[0] - 1
        rel = f["relative_palm"][carry]
        ref = f["relative_palm"][start]
        xyz = 1000 * np.linalg.norm(rel[:, :3, 3] - ref[:3, 3], axis=1)
        deg = np.degrees(Rotation.from_matrix(rel[:, :3, :3] @ ref[:3, :3].T).magnitude())
        rep = read(root / "replay.json")
        qi = np.array(rep["qpos_indices"])[34:]
        q = f["qpos"][:, qi]
        cmd = f["command"][:, 34:]
        result.update(
            rot_max_deg=deg.max(),
            rot_end_deg=deg[-1],
            trans_max_mm=xyz.max(),
            trans_end_mm=xyz[-1],
            hold_mean_N=grip[hold].mean(),
            hold_peak_N=grip[hold].max(),
            carry_mean_N=grip[carry].mean(),
            carry_peak_N=grip[carry].max(),
            actual_rms_deg=np.degrees(np.sqrt(np.mean((q[carry] - q[start]) ** 2))),
            command_rms_deg=np.degrees(np.sqrt(np.mean((cmd[carry] - cmd[start]) ** 2))),
            tracking_rms_deg=np.degrees(np.sqrt(np.mean((q[carry] - cmd[carry]) ** 2))),
        )
    slips = [x for x in read(root / "events.json") if x["kind"] == "slip"]
    relevant = [x for x in samples if x["phase"] in ["lift", "hold"]]
    recovered = 0
    for slip in slips:
        streak = 0
        for r in relevant:
            dt = r["time_s"] - slip["time_s"]
            if dt <= 0:
                continue
            if dt > 0.5 + 1e-8:
                break
            ok = any(c["id"] == slip["track"] and c["speed"] <= 0.005 for c in r["contacts"])
            streak = streak + 1 if ok and r["grip"] > 0 else 0
            if streak >= 5:
                recovered += 1
                break
    result.update(
        slip_events=len(slips),
        slip_recovered=recovered,
        slip_acted=sum(i.get("action_s") is not None for i in slips),
        slip_any=int(bool(slips)),
        slip_exposure_s=len(carry) * 0.004,
        slip_retained=int(physical) if slips else None,
    )
    save(out / "trial.json", result)
    return result
