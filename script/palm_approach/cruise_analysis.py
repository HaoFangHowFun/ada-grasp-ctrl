"""Reduce matched 4 ms records, including partial overlap at window boundaries."""

from concurrent.futures import ProcessPoolExecutor
import csv
import numpy as np
from scipy.spatial.transform import Rotation

from ada_grasp_ctrl.motion_planning.palm_approach import V, ACC, JERK, ARM, DT, violation
from .cruise_geometry import ROOT, METHODS, PathData, read, save, checked
from .cruise_metrics import speeds, statistics
from .batch import table


def metrics(row: dict, method: str) -> tuple:
    name = row["candidate"]
    base = ROOT / method
    folder = base / "plans" / name
    root = base / "trials" / (name + "_100")
    done = read(root / "done.json")
    rep = read(root / "execution_report.json")
    cert = read(folder / "certificate.json")
    plan = read(folder / "plan.json")
    result = done["row"]
    assert done["trajectory"] == cert["new_sha"] and result["fingerprint"] == row["fingerprint"]
    for k, h in done["sha256"].items():
        checked(root / k, h)
    assert rep["mpc_calls"] == 0 and not result["warnings"]
    with np.load(checked(folder / "ref.npz", cert["new_sha"])) as f:
        ref = dict(f)
    with np.load(root / "replay.npz") as f:
        a = {
            k: f[k]
            for k in (
                "time_s",
                "phase",
                "qpos",
                "qvel",
                "wrist",
                "ref_wrist",
                "depth",
                "stable",
                "pd_active",
                "weld_active",
                "weld_step",
                "arm_force",
                "error",
                "limits",
                "qacc",
                "eq_force",
                "warning_count",
                "ref_q",
                "mocap_pos",
                "velocity",
            )
        }
    t = a["time_s"] - a["time_s"][0]
    np.testing.assert_allclose(np.diff(t), DT, atol=1e-11, rtol=0)
    end, b = cert["end_tick"], cert["via_tick"]
    n = len(t)
    assert result["handoff"] and end < n and set(a["phase"]) == {"approach", "connector", "stabilize"}
    np.testing.assert_array_equal(a["ref_q"][: end + 1], ref["q"])
    np.testing.assert_allclose(a["mocap_pos"][: end + 1], ref["wrist"], atol=1e-12, rtol=0)
    assert np.isfinite(a["qacc"]).all() and np.isfinite(a["eq_force"]).all()
    assert not a["warning_count"].any() and not a["arm_force"][1 : end + 1].any()
    assert np.array_equal(a["weld_active"], np.arange(n) < end)
    assert np.array_equal(a["pd_active"], np.arange(n) >= end)
    assert np.array_equal(a["weld_step"], (np.arange(n) <= end) & (np.arange(n) > 0))
    release = read(root / "release.json")
    assert release["before"] == release["after"] and release["pd_restored"] and not release["weld_after"]
    assert abs(release["before"]["time"] - a["time_s"][end]) < 1e-10
    q = a["qpos"]
    for field in ("qpos", "qvel"):
        np.testing.assert_array_equal(release["before"][field], a[field][end])
    vel = a["qvel"]
    err = abs(np.degrees(q[end:, 28:56] - ref["q"][-1, 28:]))
    rate = abs(np.degrees(vel[end:, 28:56]))
    gate = (err[:, :6].max(1) < 0.5) & (err[:, 6:].max(1) < 2) & (rate[:, :6].max(1) < 2) & (rate[:, 6:].max(1) < 5)
    assert np.flatnonzero(np.convolve(gate.astype(int), np.ones(14), mode="valid") == 14)[0] == len(gate) - 14
    assert n - end <= 101
    assert not any(violation(z, i > b) for i, z in enumerate(a["depth"])) and result["collision_ok"]
    peaks = np.linalg.norm(q[:, 56:59] - q[0, 56:59], axis=1) * 1000
    rot = Rotation.from_quat(q[:, 59:], scalar_first=True)
    angle = np.degrees((rot * rot[0].inv()).magnitude())
    p = PathData(row)
    vc = cert["vc"]
    lo, hi = plan["lo"], plan["hi"]
    speed = speeds(a["wrist"], t)
    refspeed = speeds(a["ref_wrist"], t)
    dur = hi - lo
    first = folder / "first_attempts.json"
    attempts = (read(first) if first.exists() else []) + plan["attempts"]
    before = sum(len(x["history"]) for x in attempts[:-1])
    out = dict(
        method=method,
        status=plan["status"],
        solver=attempts[-1]["history"][-1]["status"],
        mesh=attempts[-1]["grid"],
        attempts=len(attempts),
        earlier_steps=before,
        grid_resolved=bool(first.exists()),
        plan_s=plan["planning_s"],
        ref_s=plan["reference_s"],
        via_s=t[b],
        connector_s=t[end] - t[b],
        release_s=t[end],
        wait_s=t[-1] - t[end],
        total_s=t[-1],
        lo_s=lo,
        hi_s=hi,
        window_s=dur,
        arc_fraction=0.6,
        pre_time_fraction=dur / t[b],
        exception_mm=0.0,
        exception_s=0.0,
        ref_mean_exact=vc,
        ref_max_exact=cert["ref_max"],
        ref_min_exact=cert["ref_min"],
        ref_pass=cert["relative_peak"] <= 0.1 + 1e-10,
        peak_actual_mm_s=speed[: end + 1].max(),
        peak_actual_s=t[speed[: end + 1].argmax()],
        whole_mean_mm_s=np.average(speed[1 : end + 1], weights=np.diff(t[: end + 1])),
        tv_mm_s=abs(np.diff(speed[: end + 1])).sum(),
        peak_ref_mm_s=refspeed[: end + 1].max(),
        peak_ref_s=t[refspeed[: end + 1].argmax()],
    )
    for label, v in [("ref", refspeed), ("actual", speed)]:
        values = statistics(v, t, lo, hi, vc)
        out.update({label + "_" + k: a for k, a in values.items()})
        out[label + "_all"] = values["over"] == 0
        out[label + "_conn_mean"] = np.mean(v[b + 1 : end + 1])
        out[label + "_conn_peak"] = max(v[b : end + 1])
        out[label + "_conn_peak_s"] = t[b + np.argmax(v[b : end + 1])]
    check = dict(
        handoff=result["handoff"],
        timeout=False,
        collision_ok=result["collision_ok"],
        warnings=result["warnings"],
        peak_tracking_mm=result["peak_mm"],
        peak_tracking_deg=result["peak_deg"],
        obj_mm=peaks.max(),
        obj_deg=angle.max(),
        release_mm=a["error"][end, 0],
        release_deg=a["error"][end, 1],
        first_pd_mm=np.linalg.norm(a["wrist"][end] - a["wrist"][end + 1]) * 1000,
        pd_hold_mm=a["error"][end + 1 :, 0].max(),
        weld_end_dps=np.degrees(abs(vel[end, ARM])).max(),
        actual_conn=speed[b : end + 1].max(),
        jac_conn=1000 * np.linalg.norm(a["velocity"][b : end + 1], axis=1).max(),
        pre_pen_mm=1000 * a["depth"][: b + 1, :10].max(),
        finger_mm=1000 * a["depth"][b + 1 :, :5].max(),
        other_mm=1000 * a["depth"][:, 5:10].max(),
        static_conn=cert["connector_mm_s"],
        speed_ok=result["speed_ok"],
    )
    for field in (
        "join_gap",
        "max_hand_ratio",
        "max_joint_rad",
        "max_hand_rad",
        "max_wrist_mm",
        "fk_interpolation_error_mm_s",
    ):
        check[field] = cert[field]
    deriv = {}
    for part, x in [("actual", vel[: end + 1, ARM]), ("ref", ref["dq"])]:
        for order, (key, limit) in enumerate(zip(("vel", "acc", "jerk"), (V, ACC, JERK))):
            if order:
                x = np.diff(x, axis=0) / DT
            v = abs(x) / limit
            i, axis = np.unravel_index(v.argmax(), v.shape)
            check.update(
                {
                    part + "_" + key + "_ratio": v.max(),
                    part + "_" + key + "_phase": str(a["phase"][i + order]),
                    part + "_" + key + "_axis": int(axis + 1),
                    part + "_" + key + "_s": t[i + order],
                    part + "_" + key + "_over_frames": int(sum(v.max(1) > 1 + 1e-9)),
                }
            )
            deriv[part + "_" + key] = np.r_[np.full(order, np.nan), v.max(1), np.full(n - end - 1, np.nan)]
            check["continuous_" + key] = max(cert["ratio"][order])
            for j in range(6):
                check[f"{part}_{key}_J{j + 1}"] = abs(x[:, j]).max()
    check["all_motion_ok"] = bool(
        result["passed"] and max(check["actual_" + k + "_ratio"] for k in ("vel", "acc", "jerk")) <= 1 + 1e-9
    )
    progress = np.pad(ref["s"] / p.end, (0, n - end - 1), mode="edge")
    overlap = np.r_[0, np.maximum(0, np.minimum(t[1:], hi) - np.maximum(t[:-1], lo))]
    overlap[overlap < 1e-10] = 0
    bad = (abs(speed / vc - 1) > 0.1 + 1e-10) & (overlap > 0)
    out["inside_over_frames"] = int(np.sum(bad & (overlap >= DT - 1e-10)))
    out["boundary_over_frames"] = int(np.sum(bad & (overlap < DT - 1e-10)))
    out["continuous_ref_max_dev"] = cert["relative_peak"]
    out["solver_rejections"] = sum(not it["accepted"] for stage in attempts for it in stage["history"])
    out["ref_tick_peak_dev"] = np.max(abs(ref["speed"][(ref["time"] >= lo) & (ref["time"] <= hi)] * 1000 / vc - 1))
    out["ref_tick_all"] = bool(out["ref_tick_peak_dev"] <= 0.1 + 1e-10)
    out["status_execution"] = result["reason"] or "pass"
    out["ref_arc_mm"] = p.window
    out["pre_arc_mm"] = p.length
    out["pre_actual_arc_mm"] = np.sum(speed[1 : b + 1] * np.diff(t[: b + 1]))
    out["actual_arc_fraction"] = out["actual_mean"] * dur / out["pre_actual_arc_mm"]
    out["earlier_elapsed_estimate_s"] = (
        read(ROOT / "earlier_elapsed.json").get(name, 0.0) if method == "cruise" else 0.0
    )
    out["plan_incl_prior_estimate_s"] = out["plan_s"] + out["earlier_elapsed_estimate_s"]
    check["actual_hand_speed_ratio"] = np.max(abs(vel[: end + 1, 34:56]) / p.hand_caps)
    check["actual_joint_difference_ratio"] = np.max(abs(np.diff(q[: end + 1, ARM], axis=0) / DT) / V)
    check["actual_joint_limit_excess_deg"] = float(
        max(0.0, np.degrees(np.maximum(a["limits"][:, 0] - q[:, :56], q[:, :56] - a["limits"][:, 1])).max())
    )
    ix = np.flatnonzero(bad)
    out["first_bad_s"] = max(lo, t[ix[0] - 1]) if len(ix) else None
    out["last_bad_s"] = min(hi, t[ix[-1]]) if len(ix) else None
    out["max_dev_s"] = t[np.argmax(np.where(overlap > 0, abs(speed / vc - 1), 0))]
    out["max_dev_mm_s"] = out["actual_max_dev"] * vc
    z = ROOT / "curves" / f"{name}_{method}.csv"
    with z.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "time_s",
                "progress",
                "phase",
                "ref_mm_s",
                "actual_mm_s",
                "window_overlap_s",
                "fixed_target_mm_s",
                "over_target",
                "tracking_mm",
                "tracking_deg",
                "object_mm",
                "object_deg",
                *deriv,
            ]
        )
        writer.writerows(
            zip(
                t,
                progress,
                a["phase"],
                refspeed,
                speed,
                overlap,
                np.full(n, vc),
                bad,
                a["error"][:, 0],
                a["error"][:, 1],
                peaks,
                angle,
                *[np.where(np.isfinite(v), v.astype(object), "") for v in deriv.values()],
            )
        )
    return out, check, q[0], vel[0]


def matched(row: dict) -> tuple:
    runs = [metrics(row, m) for m in METHODS]
    for left, right in zip(runs[0][2:], runs[1][2:]):
        np.testing.assert_array_equal(left, right)
    paired = dict(
        path_id=row["candidate"], object=row["key"], fingerprint=row["fingerprint"], seed=row["seed"], mass_g=100
    )
    checks = dict(path_id=row["candidate"])
    for m, (timing, check, *_) in zip(METHODS, runs):
        paired.update({m + "_" + k: v for k, v in timing.items()})
        checks.update({m + "_" + k: v for k, v in check.items()})
    for key in (
        "total_s",
        "release_s",
        "wait_s",
        "connector_s",
        "actual_cv",
        "actual_own",
        "actual_mean",
        "actual_peak",
    ):
        previous, new = [x[0][key] for x in runs]
        paired["delta_" + key] = new - previous
        paired["relative_" + key] = (new - previous) / previous if previous else None
    return paired, checks


def main() -> None:
    (ROOT / "curves").mkdir(exist_ok=True)
    assert read(ROOT / "run_report.json")["finished"] == 50
    with ProcessPoolExecutor(7) as pool:
        paired, checks = zip(*pool.map(matched, read(ROOT / "population.json")))
    table(ROOT / "paired_50.csv", paired)
    table(ROOT / "checks_50.csv", checks)
    stats = []
    for data in (paired, checks):
        for k, v in data[0].items():
            if isinstance(v, (str, bool, np.bool_)) or v is None:
                continue
            a = np.array([r[k] for r in data if r[k] is not None])
            stats.append(
                dict(
                    metric=k,
                    n=len(a),
                    mean=a.mean(),
                    median=np.median(a),
                    p95=np.percentile(a, 95),
                    minimum=a.min(),
                    maximum=a.max(),
                    total=a.sum(),
                    over_1=int((a > 1 + 1e-9).sum()),
                )
            )
    table(ROOT / "summary.csv", stats)
    save(
        ROOT / "audit.json",
        dict(
            n=len(paired),
            frames=sum(sum(q["frames"] for q in read(f).values()) for f in (ROOT / "pairs").glob("*.json")),
            failures=[x["path_id"] for x in paired if not x["cruise_actual_all"]],
            checks=len(checks),
        ),
    )
    print(read(ROOT / "audit.json"))


if __name__ == "__main__":
    main()
