"""Audit saved frames, including the last frame of truncated trials. Never step physics."""

from pathlib import Path
import csv
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from ada_grasp_ctrl.motion_planning.palm_approach import DT, ARM, V, CHANNELS, violation
from .frozen import checked, read, OUT, BY_ID, FrozenScene, save
from .weld_scene import RUN as DEST
from .ideal_analysis import stats, METRICS
from .ideal_run import errors


def table(name: str, rows: list[dict]) -> None:
    """Keep one row per path, with empty cells where the path was truncated."""
    with (DEST / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def audit(r: dict) -> tuple[dict, dict, dict]:
    """Recompute FK, gate, time, speeds and paired errors from hashed evidence."""
    key = r["candidate"] + "_100"
    root = DEST / "trials" / key
    done = read(root / "done.json")
    row = done["row"]
    assert done["trajectory"] == r["trajectory"] and row["fingerprint"] == r["fingerprint"]
    assert read(root / "execution_report.json")["mpc_calls"] == 0
    for p, h in done["sha256"].items():
        checked(root / p, h)
    with np.load(root / "replay.npz") as f:
        a = dict(f)
    with np.load(checked(OUT / "plans" / r["candidate"] / "ref.npz", r["trajectory"])) as f:
        ref = dict(f)
    scene = FrozenScene(BY_ID[key])
    m = scene.sim.model
    d = mj.MjData(m)
    w = m.body("right_hand_flange").id

    def fk(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = np.empty((len(q), 3))
        rot = np.empty((len(q), 3, 3))
        for i, pt in enumerate(q):
            d.qpos[: len(pt)] = pt
            mj.mj_kinematics(m, d)
            p[i] = d.xpos[w]
            rot[i] = d.xmat[w].reshape(3, 3)
        return p, rot

    t = a["time_s"] - a["time_s"][0]
    n = len(t)
    b = int(ref["bound"])
    end = len(ref["q"]) - 1
    i = np.arange(n)
    h = min(end + 1, n)
    reached = n > end
    q, v = a["qpos"], a["qvel"]
    np.testing.assert_allclose(t, i * DT, rtol=0, atol=1e-9)
    assert np.all(a["weld_active"] == (i < end)) and np.all(a["pd_active"] == (i >= end))
    assert np.all(a["weld_step"] == ((i > 0) & (i <= end)))
    assert not a["arm_force"][1:h].any()
    assert not a["warning_count"].any() and np.isfinite(a["qacc"]).all() and np.isfinite(a["eq_force"]).all()
    assert np.all(a["command"][:, :28] == scene.sim.targets[:28]) and set(a["phase"]) <= {
        "approach",
        "connector",
        "stabilize",
    }
    idx = np.minimum(i, end)
    np.testing.assert_array_equal(a["command"][1:, 28:], ref["q"][idx[1:], 28:])
    np.testing.assert_array_equal(q[0], scene.sim.data.qpos)
    np.testing.assert_array_equal(v[0], scene.sim.data.qvel)
    np.testing.assert_array_equal(a["ref_v"][:h], ref["dq"][:h])
    assert not a["ref_v"][h:].any()
    p, rot = fk(q)
    refp, refr = fk(ref["q"][idx])
    np.testing.assert_allclose(p, a["wrist"], atol=1e-13, rtol=0)
    np.testing.assert_allclose(refp, a["ref_wrist"], atol=1e-13, rtol=0)
    target = dict(q=ref["q"][idx], dq=a["ref_v"], wrist=refp, rotation=refr)
    measured = errors(p, rot, q[:, ARM], v[:, ARM], target)
    np.testing.assert_allclose(measured, a["error"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(refp, a["mocap_pos"], rtol=0, atol=1e-13)
    np.testing.assert_allclose(
        refr, Rotation.from_quat(a["mocap_quat"], scalar_first=True).as_matrix(), rtol=0, atol=1e-13
    )
    np.testing.assert_allclose(measured[:, :2], a["mocap_error"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(rot, a["rotation"], rtol=0, atol=1e-13)
    if reached:
        switch = read(root / "release.json")
        assert (
            switch["before"] == switch["after"]
            and switch["weld_before"]
            and not switch["weld_after"]
            and switch["pd_restored"]
        )
        for k in ("qpos", "qvel", "ctrl", "time"):
            np.testing.assert_array_equal(switch["before"][k], a[{"ctrl": "command", "time": "time_s"}.get(k, k)][end])
        if row["error"] == "approach_handoff_timeout":
            assert n == end + 101
    ident = dict(
        path_id=r["candidate"],
        object=r["key"],
        grasp=r["candidate"].rsplit("_", 1)[-1],
        mass_g=100,
        arrived=reached,
        replay=str((root / "replay.npz").relative_to(DEST)),
    )
    track = ident.copy()
    for label, mask in [
        ("approach", i <= end),
        ("connector", (i > b) & (i <= end)),
        ("via", i == b),
        ("last_before", i == end - 1),
        ("arrival", i == end),
        ("first_pd", i == end + 1),
        ("hold", i > end),
        ("handoff", (i == n - 1) & row["handoff"]),
    ]:
        stats(track, label, t[mask], measured[mask])
    for label, mask in [("mocap", i <= end), ("mocap_connector", (i > b) & (i <= end))]:
        for j, unit in enumerate(("mm", "deg")):
            vals = a["mocap_error"][mask, j]
            if len(vals):
                for k, value in zip(
                    ("rms", "p95", "max", "peak_s"),
                    (np.sqrt(np.mean(vals**2)), np.percentile(vals, 95), vals.max(), t[mask][vals.argmax()]),
                ):
                    track[f"{label}_{unit}_{k}"] = value
    gate = np.degrees(
        np.column_stack(
            [
                abs(x).max(1)
                for x in (q[:, ARM] - ref["q"][-1, ARM], q[:, 34:56] - ref["q"][-1, 34:], v[:, ARM], v[:, 34:56])
            ]
        )
    )
    ok = (i >= end) & (gate < [0.5, 2, 2, 5]).all(1)
    np.testing.assert_array_equal(ok, a["stable"])
    wins = [j for j in range(end + 13, n) if ok[j - 13 : j + 1].all()]
    assert row["handoff"] == bool(wins) and (not wins or wins == [n - 1])
    limits = a["limits"]
    excess = np.degrees(np.maximum(q[:, :56] - limits[:, 1], limits[:, 0] - q[:, :56]))
    stop = np.flatnonzero(excess.max(1) > 5)
    assert list(stop) == ([n - 1] if row["error"] == "live_joint_limit_overshoot" else [])
    assert reached or len(stop)
    deltas = np.diff(t)
    fd = np.diff(q[:, ARM], axis=0) / deltas[:, None]
    wrist_fd = 1000 * np.linalg.norm(np.diff(p, axis=0), axis=1) / deltas
    wrist_v = 1000 * np.linalg.norm(a["velocity"], axis=1)
    np.testing.assert_allclose(fd, v[1:, ARM], atol=1e-9, rtol=0)
    z = a["depth"]
    violations = [j for j, x in enumerate(z) if violation(x, j > b)]
    assert bool(violations) == (not row["collision_ok"])
    obj = Rotation.from_quat(q[:, 59:], scalar_first=True)
    drift = np.linalg.norm(q[:, 56:59] - scene.pose[:3], axis=1) * 1000
    angle = np.degrees((obj * obj[0].inv()).magnitude())
    pairs = {}
    for j, x, y, ch, mm in a["pairs"][a["pairs"][:, 3] < 10]:

        def body(gid: float) -> str:
            return m.body(m.geom_bodyid[int(gid)]).name

        pair = f"{CHANNELS[int(ch)]}/{body(x)}-{body(y)}"
        pairs[pair] = max(pairs.get(pair, 0), mm)
    check = dict(
        ident,
        **row,
        trajectory=r["trajectory"],
        planning_seed=r["seed"],
        scale=1.0,
        ref_s=end * DT,
        sim_approach_s=t[h - 1],
        via_s=b * DT,
        time_difference_s=t[end] - end * DT if reached else None,
        stopped_s=t[-1],
        unobserved=""
        if reached
        else "remaining approach, connector, arrival, PD hold"
        if n <= b
        else "remaining connector, arrival, PD hold",
        handoff_checked=row["handoff"] if reached else None,
        limit_joint=scene.robot.joint_names[excess[-1].argmax()] if len(stop) else "",
        limit_excess_deg=max(0, excess.max()),
        limit_trigger_s=t[-1] if len(stop) else None,
        joint_overspeed_frames=int((abs(v[:, ARM]) > V + 1e-9).any(1).sum()),
        fd_velocity_diff_dps=np.degrees(abs(fd - v[1:, ARM]).max()),
        weld_force_peak_N=np.linalg.norm(a["eq_force"][:, :3], axis=1).max(),
        peak_iterations=int(a["iterations"].max()),
        warnings_total=int(a["warning_count"].max()),
        peak_arm_acc_rad_s2=abs(a["qacc"][:, ARM]).max(),
        same_time_jump_mm=0.0 if reached and switch["before"] == switch["after"] else None,
        same_time_jump_deg=0.0 if reached and switch["before"] == switch["after"] else None,
        first_pd_step_mm=np.linalg.norm(p[end + 1] - p[end]) * 1000 if n > end + 1 else None,
        first_pd_delta_dps=np.degrees(abs(v[end + 1, ARM] - v[end, ARM]).max()) if n > end + 1 else None,
        first_pd_step_deg=np.degrees(
            (Rotation.from_matrix(rot[end + 1]) * Rotation.from_matrix(rot[end]).inv()).magnitude()
        )
        if n > end + 1
        else None,
        first_pd_torque_Nm=abs(a["arm_force"][end + 1]).max() if n > end + 1 else None,
        eq_after=bool(a["weld_active"][end]) if reached else None,
        pd_after=bool(a["pd_active"][end]) if reached else None,
        stable_window_start_s=t[-14] if wins else None,
        min_lag_frames=min(range(-1, 2), key=lambda lag: np.linalg.norm(p[1 : h - 1] - refp[1 + lag : h - 1 + lag])),
        finger_peak_dps=np.degrees(abs(v[:, 34:56]).max()),
        peak_step_deg=np.degrees(abs(np.diff(q[:h, ARM], axis=0)).max()),
        clock_max_error_s=abs(t - i * DT).max(),
        max_fd_ref_diff_dps=np.degrees(abs(fd[: h - 1] - np.diff(ref["q"][:h, ARM], axis=0) / DT).max()),
        connector_fd_mm_s=wrist_fd[b - 1 : h - 1].max() if n > b else None,
        connector_jac_mm_s=wrist_v[b:h].max() if n > b else None,
        arm_speed_ok=bool(np.all(abs(v[:, ARM]) <= V + 1e-9) and np.all(abs(fd) <= V + 1e-9)),
        connector_speed_ok=bool(max(wrist_fd[b - 1 : h - 1].max(), wrist_v[b:h].max()) <= 100 + 1e-6)
        if n > b
        else None,
        hold_fd_mm_s=wrist_fd[end:].max() if n > end + 1 else None,
        approach_depth_mm=z[: b + 1, :10].max() * 1000,
        connector_finger_mm=z[b + 1 : h, :5].max() * 1000 if h > b + 1 else None,
        hold_finger_mm=z[end + 1 :, :5].max() * 1000 if n > end + 1 else None,
        other_depth_mm=z[:, 5:10].max() * 1000,
        collision_first_s=t[violations[0]] if violations else None,
        collision_frames=len(violations),
        drift_mm=drift.max(),
        drift_deg=angle.max(),
        pairs_max_mm=pairs,
        max_depth_mm=z[:, :10].max() * 1000,
    )
    for stage, k in [("last_before", end - 1), ("release_before", end), ("release_after", end), ("first_pd", end + 1)]:
        if k < n:
            check[stage + "_mm"] = measured[k, 0]
            check[stage + "_deg"] = measured[k, 1]
            check[stage + "_max_dps"] = np.degrees(abs(v[k, ARM]).max())
            check[stage + "_wrist_mm_s"] = wrist_v[k]
            check[stage + "_wrist_dps"] = np.degrees(np.linalg.norm(a["angular"][k]))
            for j in range(6):
                check[f"{stage}_J{j + 1}_dps"] = np.degrees(v[k, 28 + j])
    if reached:
        assert row["speed_ok"] == bool(check["connector_speed_ok"] and check["arm_speed_ok"])
    for k in ("speed_ok", "handoff"):
        if not reached:
            check[k] = None
    for j, label in enumerate(("arm_deg", "finger_deg", "arm_dps", "finger_dps")):
        check["arrival_" + label] = gate[end, j] if reached else None
        check["last_window_" + label] = gate[-14:, j].max() if wins else None
    for j in range(6):
        check[f"J{j + 1}_dps"] = np.degrees(abs(v[:h, 28 + j]).max())
        check[f"J{j + 1}_pct"] = 80 * abs(v[:h, 28 + j]).max() / V[j]
        check[f"J{j + 1}_fd_pct"] = 80 * abs(fd[: h - 1, j]).max() / V[j]
    with np.load(checked(OUT / "trials" / key / "replay.npz", r["pd_sha"])) as pd:
        k = min(h, len(pd["time_s"]))
        np.testing.assert_allclose(pd["time_s"][:k], a["time_s"][:k], rtol=0, atol=1e-9)
        pq = pd["qpos"][:k]
        pp, pr = fk(pq)
        np.testing.assert_allclose(pp, pd["wrist"][:k], atol=1e-12, rtol=0)
        prev = errors(pp, pr, pq[:, ARM], pd["qvel"][:k, ARM], {key: val[:k] for key, val in target.items()})
        pair = dict(ident, common_s=t[k - 1], complete=k == end + 1, old_sha=r["pd_sha"])
        for label, x in (("pd", prev), ("weld", measured[:k])):
            stats(pair, label, t[:k], x)
        for metric in METRICS:
            pair[metric + "_peak_reduction"] = pair["pd_" + metric + "_max"] - pair["weld_" + metric + "_max"]
    return track, check, pair


def main() -> None:
    """Check the run identity and publish both per-path and across-path metrics."""
    report = read(DEST / "run_report.json")
    assert report["finished"] == 50 and not any(r["status"] == "execution_error" for r in report["results"])
    for file, h in read(DEST / "run_manifest.yaml")["source_hashes"].items():
        checked(Path(file), h)
    rows = read(DEST / "verified.json")
    assert [r["candidate"] for r in rows] == [r["candidate"] for r in report["results"]]
    tracks, checks, pairs = map(list, zip(*(audit(r) for r in rows)))
    table("tracking_50.csv", tracks)
    table("checks_50.csv", checks)
    table("paired_pd_50.csv", pairs)
    table(
        "release_50.csv",
        [
            {
                k: v
                for k, v in r.items()
                if k.startswith(
                    (
                        "path_id",
                        "arrived",
                        "stable_",
                        "handoff",
                        "last_before",
                        "first_pd",
                        "release_",
                        "same_time",
                        "eq_after",
                        "pd_after",
                    )
                )
            }
            for r in checks
        ],
    )
    out = []
    for title, group in [
        ("observed", tracks),
        ("complete", [x for x in tracks if x["arrived"]]),
        ("checks", checks),
        ("paired", pairs),
        ("paired_full", [x for x in pairs if x["complete"]]),
    ]:
        for k in dict.fromkeys(k for r in group for k in r):
            if k == "pairs_max_mm":
                continue
            if not (
                k.endswith(("_max", "_peak_reduction"))
                or title == "checks"
                and k.endswith(("_dps", "_pct", "_mm", "_deg", "_mm_s", "_s"))
            ):
                continue
            vals = sorted([(float(r[k]), r["path_id"]) for r in group if r.get(k) is not None], key=lambda a: -a[0])
            if not vals:
                continue
            z = [v for v, _ in vals]
            out.append(
                dict(
                    group=title,
                    metric=k,
                    n=len(z),
                    median=np.median(z),
                    p95=np.percentile(z, 95),
                    max=z[0],
                    worst5=" | ".join(f"{n} {v:.9g}" for v, n in vals[:5]),
                    tied_max=z.count(z[0]),
                )
            )
    table("summary.csv", out)
    save(
        DEST / "audit.json",
        dict(
            paths=len(checks),
            frames=sum(r["frames"] for r in checks),
            arrived=sum(r["arrived"] for r in checks),
            handoff=sum(bool(r["handoff"]) for r in checks),
            collisions=sum(not r["collision_ok"] for r in checks),
            passed=sum(r["passed"] for r in checks),
            paired_full=sum(r["complete"] for r in pairs),
            paired=len(pairs),
        ),
    )
    print(read(DEST / "audit.json"))


if __name__ == "__main__":
    main()
