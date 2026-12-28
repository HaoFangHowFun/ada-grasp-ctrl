"""Read-only numerical validation and measurement of closing-speed records."""

from functools import lru_cache
import gzip
import pinocchio as pin
from evaluation import save
from measure import table
import pickle
from pathlib import Path
import numpy as np
from closing import clock
from measure import masks, measure
from provenance import read


@lru_cache(maxsize=1)
def wrist(urdf: str, names: tuple) -> tuple:
    """Cache one Pinocchio model per analysis worker."""
    model = pin.buildModelFromUrdf(urdf)
    ids = [model.idx_qs[model.getJointId(name)] for name in names]
    np.testing.assert_allclose(np.degrees(model.velocityLimit[ids[:6]]), [150, 150, 180, 225, 225, 225], atol=1e-5)
    return model, model.createData(), pin.neutral(model), ids, model.getFrameId("right_hand_flange")


def motion(cache: tuple, start: np.ndarray, end: np.ndarray) -> tuple:
    """Measure translation in mm and SO(3) angle in degrees at the flange."""
    m, data, q, ids, frame = cache
    q[ids] = start
    pin.framesForwardKinematics(m, data, q)
    a = data.oMf[frame].copy()
    q[ids] = end
    pin.framesForwardKinematics(m, data, q)
    b = data.oMf[frame]
    return 1000 * np.linalg.norm(b.translation - a.translation), np.degrees(
        np.linalg.norm(pin.log3(a.rotation.T @ b.rotation))
    )


def inspect_case(path: Path, label: str, out: Path) -> dict:
    """Reconstruct each closing decision and validate the exact commands, ramp and limits."""
    for name in ("cases", "traces"):
        (out / name).mkdir(exist_ok=True, parents=True)
    j = read(path / "case.json")
    row = measure((path, label, masks(j["key"])), out)
    timing = j.get("closing", clock(1))
    n = timing["updates"]
    with gzip.open(path / "control.pkl.gz") as f:
        raw = pickle.load(f)
    ep = read(path / "mpc_episode.json")
    with np.load(path / "replay.npz") as z:
        t, phase, cmd = [z[k] for k in ("time_s", "phase", "command")]
        q = z["qpos"][:, 28:56]
        clipped = z["actuator_clipped"][:, 28:56]
        grip = z["grip"]
    meta = read(path / "replay.json")
    limits = np.array(meta["active_rad"][28:])
    cache = wrist(str(Path(j["config"]["robot_snapshot"]) / "model.urdf"), tuple(meta["joint_names"][28:]))
    assert meta["qpos_indices"][28:] == list(range(28, 56))
    hand, obj = masks(j["key"])
    depth = np.zeros(len(t))
    with np.load(path / "contacts.npz") as z:
        geom = z["geom"]
        use = hand[geom].any(1) & obj[geom].any(1)
        samples = np.repeat(np.arange(len(t)), np.diff(z["offsets"]))[use]
        np.maximum.at(depth, samples, -1000 * z["dist"][use])
        row["peak_contact_N"] = np.max(z["wrench"][use, 0], initial=0)
    lift = np.flatnonzero(phase == "lift")
    severe = np.flatnonzero(depth > 10)
    slip = [e["time_s"] for e in read(path / "events.json") if e["kind"] == "slip"]
    origin = t[lift[0] - 1] if lift.size else None
    hits = np.flatnonzero(grip > 1e-6)
    hit = np.flatnonzero((grip > 1e-6) & np.isin(phase, ["grasp", "squeeze"]))
    active = phase != "pregrasp"
    err = abs(q - cmd[:, 28:56])
    overshoot = np.maximum(q - limits[:, 1], limits[:, 0] - q).clip(min=0)
    row.update(
        speed=timing["speed"],
        effective=timing["effective"],
        nominal_s=timing["nominal_s"],
        minimum_s=n / 10,
        pregrasp_N=grip[1:101].mean(),
        p95_N=np.percentile(grip[1:], 95),
        first_contact_s=(hits[0] * 0.004 if hits.size else None),
        closing_contact_s=((hit[0] - 100) * 0.004 if hit.size else None),
        peak_s=grip.argmax() * 0.004,
        penetration_mm=depth.max(),
        severe=int(bool(severe.size)),
        depth_phase=str(phase[depth.argmax()]),
        depth_s=depth.argmax() * 0.004,
        severe_s=severe[0] * 0.004 if severe.size else None,
        slip_from_lift_s=next((x - origin for x in slip if origin is not None and x >= origin), None),
        severe_from_lift_s=t[severe[0]] - origin if severe.size and origin is not None else None,
        peak_from_lift_s=t[grip.argmax()] - origin if origin is not None else None,
        depth_from_lift_s=t[depth.argmax()] - origin if origin is not None else None,
        limit_max_deg=np.degrees(overshoot.max()),
        command_excess_deg=meta["command_excess_deg"],
        torque_frames=clipped[1:].any(1).sum(),
        torque_pct=100 * clipped[1:].any(1).mean(),
        establishment_s=row["grasp_seconds"] + row["squeeze_seconds"],
        wait_s=max(0.0, round(row["squeeze_seconds"] - n / 10, 6)),
    )
    row["waited"] = int(row["wait_s"] > 0)
    row["conditional_wait_s"] = row["wait_s"] or None
    row["lift_entry_s"] = row["establishment_s"] if row["lift_entered"] else None
    for ph in ("grasp", "squeeze", "lift", "hold"):
        selection = phase == ph
        row[ph + "_penetration_mm"] = depth[selection].max() if selection.any() else None
    for name, sl in [("finger", slice(6, 28)), ("arm", slice(0, 6))]:
        row[name + "_tracking_rad"] = np.sqrt(np.mean(err[active, sl] ** 2))
        row[name + "_max_error_rad"] = err[active, sl].max()
        row[name + "_torque_frames"] = clipped[1:, sl].any(1).sum()
    commands = []
    old = 1
    stages = raw["executed_schedule"]["stages"]
    assert stages[3]["segment_durations_s"] == [0.1] * 50 and stages[4]["duration_s"] == 2

    v = np.r_[np.deg2rad([15, 15, 18, 22.5, 22.5, 22.5]), np.full(22, 0.2)]
    prev = 0.2
    i = 0
    for dec in raw["decisions"]:
        if dec["phase"] not in ("grasp", "squeeze"):
            continue
        solves = [s for s in raw["solves"][dec["solve_start"] : dec["solve_end"]] if s["solver"] != "wrench_balance"]
        if not solves:
            continue
        assert len(solves) == 1
        s = solves[0]
        a = ep["steps"][dec["record_start"]]["diagnostics"]
        assert a["index"] == i and a["ns"] == n and a["previous_d"] == prev
        assert a["stage"] == (2 if (a["mode"] and a["metric"] < 0.2) or i > 2 * n else 1)
        inc = timing["increments"][i]
        assert abs(a["inc"] - inc) < 1e-14
        prev = max(0.2, a["obs"] - inc) if a["stage"] == 1 else min(5.2, max(a["obs"], prev) + inc)
        assert abs(prev - a["desired"]) < 1e-12
        start, end = np.array(a["applied_command"]), np.array(a["bounded_command"])
        expected = np.c_[-v, v]
        if a["stage"] == 2:
            expected[:, 0] = np.maximum(-v, limits[:, 0] - start)
            expected[:, 1] = np.minimum(v, limits[:, 1] - start)
            assert max(abs(end[:6] - start[:6])) < 1e-8
        else:
            assert s["weights_and_inputs"]["use_arm_motion"]
        assert np.max(abs(expected - np.array(s["bounds"][:28]))) < 1e-8
        k = int(np.argmin(abs(t - dec["time"])))
        size = min(25, len(t) - 1 - k)
        assert np.all(phase[k + 1 : k + 1 + size] == dec["phase"])
        if size:
            assert np.max(abs(cmd[k + 1 : k + 1 + size, 28:] - np.linspace(start, end, 26)[1 : size + 1])) < 1e-8
        stage = a["stage"]
        x = abs(end - start)
        pct = 100 * x / v
        ref = stages[1 if i < n else 2]["arms"]["right"]
        start_ref = np.array(ref["start_positions_rad"])
        alpha = min(1, (1 + i - (n if i >= n else 0)) * timing["speed"] / 22)
        want = start_ref + alpha * (ref["positions_rad"] - start_ref)
        if stage == 2:
            want[:6] = start[:6]
        assert np.max(abs(want - a["nominal_reference"])) < 1e-8
        mm, deg = motion(cache, start, end)
        amm, adeg = motion(cache, q[k], q[k + size])
        accepted = a["solver"]["accepted"]
        predicted = sum(s["result"]["x"][28::3]) if accepted and a["mode"] else None
        tight = abs(prev - predicted) < 1e-6 if predicted is not None else None
        commands.append(
            dict(
                id=j["id"],
                group=label,
                key=j["key"],
                mass_g=j["mass_g"],
                phase=dec["phase"],
                index=i,
                stage=stage,
                reason=a["reason"],
                forward=int(stage > old),
                reverse=int(stage < old),
                observed_N=a["obs"],
                target_N=prev,
                inc_N=inc,
                previous_N=a["previous_d"],
                balance=a["metric"],
                contacts=len(dec["problem"]["contacts"]),
                predicted_N=predicted,
                mode=a["mode"],
                tight=int(tight) if tight is not None else None,
                tightening_N=max(0.2, a["obs"] - 5 / 22) - prev if stage == 1 and a["mode"] else None,
                finger_pct=max(pct[6:]),
                arm_pct=max(pct[:6]) if stage == 1 else None,
                j12_pct=max(pct[:2]) if stage == 1 else None,
                j3_pct=pct[2] if stage == 1 else None,
                j456_pct=max(pct[3:6]) if stage == 1 else None,
                finger_rad=max(x[6:]),
                arm_rad=max(x[:6]),
                wrist_mm=mm,
                wrist_deg=deg,
                actual_mm=amm,
                actual_deg=adeg,
                finger_error_rad=max(err[k + size, 6:]),
                arm_error_rad=max(err[k + size, :6]),
                saturated=int(clipped[k + 1 : k + 1 + size].any()),
                solver_ms=s["seconds"] * 1000,
                accepted=int(accepted),
            )
        )
        old = stage
        i += 1
    assert i <= timing["max_steps"]
    gates = ep["summary"].get("squeeze_search", [])
    if gates:
        assert gates[0]["index"] == gates[0]["path_length"] == 2 * n
    if row["lift_entered"]:
        assert gates and ep["summary"]["native_completion"]["force_complete"]
        assert ep["summary"]["hand_posture_capture"]["source"] == "measured_lift_entry"
    row.update(
        nominal_force_N=gates[0]["grip_n"] if gates else None,
        ready=int(row["lift_entered"] and not row["waited"]),
        opposed=int(bool(gates) and "right_thumb" in gates[0]["contacting"] and len(gates[0]["contacting"]) >= 3),
        stage1=sum(c["stage"] == 1 for c in commands),
        stage2=sum(c["stage"] == 2 for c in commands),
        transitions=sum(c["forward"] for c in commands),
        reversals=sum(c["reverse"] for c in commands),
        first_s2_s=next((c["index"] / 10 for c in commands if c["stage"] == 2), None),
    )
    solves = [float(x["elapsed_ms"]) for x in table(path / "objectives.csv") if x["solver"] != "wrench_balance"]
    row.update(solve_p95_ms=np.percentile(solves, 95), solve_max_ms=max(solves))
    save(
        out / "cases" / (j["id"] + ".json"),
        dict(row=row, commands=commands, solves=solves, analysis=analysis_version()),
    )
    return row


def extract(item: tuple) -> str:
    """Read only checksum-verified published cases, with cached per-case reductions."""
    from runner import completed, case

    root, j, label, out, old_hash = item
    path = case(root, j)
    assert completed(root, j)
    from provenance import sha

    checksum = sha(path / "done.json")
    assert not old_hash or old_hash == checksum
    dest = out / "cases" / (j["id"] + ".json")
    if dest.exists() and (out / "traces" / (j["id"] + ".npz")).exists():
        data = read(dest)
        if data.get("row", {}).get("done_sha256") == checksum and data.get("analysis") == analysis_version():
            return j["id"]
    inspect_case(path, label, out)
    return j["id"]


def analysis_version() -> str:
    """Identify the exact reduction code used for cached rows."""
    from provenance import sha
    from runner import digest

    return digest([sha(Path(__file__).with_name(name + ".py")) for name in ("closing_metrics", "measure", "recorded")])


def extract_all(d: Path) -> None:
    """Extract a live snapshot or all 600 published cases."""
    from multiprocessing import Pool
    from runner import case

    out = d / "analysis"
    pending = []
    for ref in read(d / "reuse.json"):
        path = Path(ref["path"])
        j = read(path / "case.json")
        j.pop("started")
        assert j["fingerprint"] == ref["fingerprint"]
        pending.append((path.parents[2], j, "A", out, ref["done_sha256"]))
    pending.extend(
        (d, j, j["group"], out, None) for j in read(d / "matrix.json") if (case(d, j) / "done.json").exists()
    )
    print("Extracting", len(pending), flush=True)
    with Pool(4) as pool:
        for i, name in enumerate(pool.imap_unordered(extract, pending), 1):
            if i % 25 == 0 or i == len(pending):
                print(i, name, flush=True)


if __name__ == "__main__":
    from measure import ROOT

    extract_all(ROOT / "output/palm187_closing_speed")
