"""Independently audit the complete paired Weld-to-MPC population without stepping."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import pickle

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from ada_grasp_ctrl.motion_planning.palm_approach import ACC, ARM, JERK, V, DT
from .a1_analysis import one
from .batch import table
from .frozen import BY_ID, OUT, MASSES, FrozenScene, checked, read, save
from .ideal_run import errors
from .weld_full import manifest
from .weld_full_inputs import DEST, RUN, population


def audit(v: dict) -> dict:
    key = v["candidate"] + "_" + v["mass_g"]
    p = DEST / "trials" / key
    r = one(v, DEST, read(DEST / "run_manifest.yaml")["signature"])
    scene = FrozenScene(BY_ID[key])
    assert r["handoff"] and not read(p / "execution_report.json")["pose_adjustment"]
    with np.load(OUT / "plans" / v["candidate"] / v["file"]) as f:
        ref = dict(f)
    names = (
        "qpos qvel phase time_s wrist rotation mocap_pos mocap_quat command eq_force "
        "warning_count iterations weld_step weld_active pd_active qacc actuator_force"
    )
    with np.load(p / "replay.npz") as f:
        a = {k: f[k] for k in names.split()}
    n, k = len(ref["q"]), r["pre_mpc_frames"]
    i = np.arange(r["frames"])
    assert np.array_equal(a["weld_step"], (i > 0) & (i < n))
    assert np.array_equal(a["weld_active"], (i > 0) & (i < n - 1))
    assert np.array_equal(a["pd_active"], ~a["weld_active"])
    assert not a["actuator_force"][1:n, ARM].any() and not a["eq_force"][n:].any()
    assert all(np.isfinite(b).all() for field, b in a.items() if field != "phase")
    assert not a["warning_count"].any()
    switch = read(p / "release.json")
    assert (
        switch["before"] == switch["after"]
        and switch["pd_restored"]
        and switch["weld_before"]
        and not switch["weld_after"]
    )
    for field in ("qpos", "qvel", "time", "ctrl"):
        np.testing.assert_array_equal(
            switch["before"][field], a[{"time": "time_s", "ctrl": "command"}.get(field, field)][n - 1]
        )
    np.testing.assert_array_equal(a["qvel"][0], scene.sim.data.qvel)
    # The first MPC decision must see the entire settled configuration and velocity.
    with gzip.open(p / "control.pkl.gz") as f:
        data = pickle.load(f)
    first = data["decisions"][0]
    assert first["phase"] == "grasp" and first["time"] == a["time_s"][k - 1]
    np.testing.assert_array_equal(first["state"][:126], np.r_[first["time"], a["qpos"][k - 1], a["qvel"][k - 1]])
    np.testing.assert_array_equal(first["target"], a["command"][k - 1])
    assert data["executed_schedule"]["stages"][:3] == scene.plan["schedule"]["stages"][:3]
    if r["mass_g"] == 100:
        prior = RUN / "trials" / key
        with np.load(checked(prior / "replay.npz", read(prior / "done.json")["sha256"]["replay.npz"])) as old:
            for field in ("qpos", "qvel", "time_s", "phase"):
                np.testing.assert_array_equal(a[field][:k], old[field])
    # Use the original mass-specific model without the equality for independent FK.
    m = scene.sim.model
    d = mj.MjData(m)
    w = m.body("right_hand_flange").id

    def fk(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p, rot = np.empty((len(q), 3)), np.empty((len(q), 3, 3))
        for idx, pt in enumerate(q):
            d.qpos[: len(pt)] = pt
            mj.mj_kinematics(m, d)
            p[idx] = d.xpos[w]
            rot[idx] = d.xmat[w].reshape(3, 3)
        return p, rot

    q, dq = a["qpos"][:k], a["qvel"][:k, ARM]
    pos, rot = fk(q)
    target = ref["q"][np.minimum(i[:k], n - 1)]
    rp, rr = fk(target)
    np.testing.assert_allclose(pos, a["wrist"][:k], atol=1e-13, rtol=0)
    np.testing.assert_allclose(rot, a["rotation"][:k], atol=1e-13, rtol=0)
    np.testing.assert_allclose(rp[1:], a["mocap_pos"][1:k], atol=1e-13, rtol=0)
    np.testing.assert_allclose(
        rr[1:], Rotation.from_quat(a["mocap_quat"][1:k], scalar_first=True).as_matrix(), atol=1e-13, rtol=0
    )
    ref_v = np.zeros_like(dq)
    ref_v[:n] = ref["dq"]
    # The unmodified terminal polynomials have round-off at the zero boundary.
    np.testing.assert_allclose(ref_v[n - 1 :], 0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(ref["ddq"][-1], 0, atol=1e-12, rtol=0)
    r.update(terminal_ref_rad_s=abs(ref["dq"][-1]).max(), terminal_ref_rad_s2=abs(ref["ddq"][-1]).max())
    err = errors(pos, rot, q[:, ARM], dq, dict(q=target, dq=ref_v, wrist=rp, rotation=rr))
    np.testing.assert_allclose(r["peak_tracking_mm"], err[:n, 0].max(), atol=1e-10, rtol=0)
    acc = np.diff(dq[:n], axis=0) / DT
    jerk = np.diff(acc, axis=0) / DT
    score = read(p / "trial.json")
    r.update(
        object=v["key"],
        pd_transition=f"{r['pd']}->{r['task']}",
        tracking_deg=err[:n, 1].max(),
        joint_error_deg=abs(err[:n, 2:8]).max(),
        joint_error_dps=abs(err[:n, 8:]).max(),
        speed_ratio=(abs(dq[:n]) / V).max(),
        acc_ratio=(abs(acc) / ACC).max(),
        jerk_ratio=(abs(jerk) / JERK).max(),
        pd_peak_mm=err[n:, 0].max(),
        pd_step_mm=1000 * np.linalg.norm(pos[n] - pos[n - 1]),
        warnings=int(a["warning_count"].max()),
        iterations=int(a["iterations"].max()),
        mpc_decisions=len(data["decisions"]),
        lift_ok=score["lift_ok"],
        hold_ok=score["hold_ok"],
        physical_success=score["physical_success"],
        solver_calls=score["solver_calls"],
    )
    for j in range(6):
        r[f"J{j + 1}_deg"] = abs(err[:n, j + 2]).max()
        r[f"J{j + 1}_dps"] = np.degrees(abs(dq[:n, j]).max())
    for label, index in [("before", n - 2), ("release", n - 1), ("pd_step", n), ("mpc", k - 1)]:
        r[label + "_tracking_mm"] = err[index, 0]
        r[label + "_tracking_deg"] = err[index, 1]
        r[label + "_joint_dps"] = np.degrees(abs(dq[index]).max())
    return r


def summarize(rows: list[dict]) -> dict:
    out = dict(n=len(rows))
    for k in ("baseline", "pd", "task", "clean_2", "clean_1", "handoff", "collision_ok", "speed_ok", "solver_degraded"):
        out[k] = sum(int(r[k]) for r in rows)
    for col, prefix in [("transition", "baseline"), ("pd_transition", "pd")]:
        c = Counter(r[col] for r in rows)
        for x in ("0->0", "0->1", "1->0", "1->1"):
            out[prefix + "_" + x] = c[x]
    return out


def main() -> None:
    rows = population()
    assert manifest() == read(DEST / "run_manifest.yaml")
    with ProcessPoolExecutor(6) as pool:
        report = list(pool.map(audit, rows))
    assert len(report) == 200
    table(DEST / "paired_200.csv", report)
    table(DEST / "failures.csv", [x for x in report if not x["task"]])
    table(DEST / "transitions.csv", [x for x in report if x["baseline"] != x["task"] or x["pd"] != x["task"]])
    summary = [dict(mass_g=m, **summarize([x for x in report if x["mass_g"] == m])) for m in MASSES]
    summary.append(dict(mass_g="all", **summarize(report)))
    table(DEST / "summary.csv", summary)
    table(
        DEST / "objects.csv",
        [
            dict(object=obj, **summarize([x for x in report if x["object"] == obj]))
            for obj in sorted({x["object"] for x in report})
        ],
    )
    metrics = {}
    for key in (
        "peak_tracking_mm",
        "tracking_deg",
        "joint_error_deg",
        "joint_error_dps",
        "release_tracking_mm",
        "before_tracking_mm",
        "pd_step_tracking_mm",
        "release_tracking_deg",
        "release_joint_dps",
        "pd_step_joint_dps",
        "mpc_tracking_mm",
        "mpc_joint_dps",
        "pd_peak_mm",
        "pd_step_mm",
        "speed_ratio",
        "acc_ratio",
        "jerk_ratio",
        "fast_mm",
        "other_mm",
        "slow_finger_mm",
        "peak_mm",
        "peak_deg",
        "connector_peak_mm_s",
        "stable_s",
        "iterations",
        "approach_s",
        "to_hold_s",
        "delta_total_s",
        "delta_close_s",
    ):
        a = np.array([r[key] for r in report if r.get(key) is not None])
        metrics[key] = dict(n=len(a), median=np.median(a), p95=np.percentile(a, 95), max=a.max(), mean=a.mean())
    table(DEST / "metrics.csv", [dict(metric=k, **v) for k, v in metrics.items()])
    worst = []
    for candidate in sorted({x["candidate"] for x in report}):
        worst.append(max((r for r in report if r["candidate"] == candidate), key=lambda r: r["peak_tracking_mm"]))
    worst.sort(key=lambda r: -r["peak_tracking_mm"])
    table(DEST / "worst5.csv", worst[:5])
    counts = Counter((x["last_phase"], x["reason"]) for x in report if not x["task"])
    table(DEST / "failure_counts.csv", [dict(phase=k[0], reason=k[1], count=c) for k, c in counts.items()])
    result = dict(
        summary=summary,
        metrics=metrics,
        reproduced_100g=50,
        unchanged_grasp_squeeze=200,
        wait_ms=Counter(round(1000 * x["stable_s"]) for x in report),
        warnings=sum(x["warnings"] for x in report),
        frames=sum(x["frames"] for x in report),
        prefix_frames=sum(x["pre_mpc_frames"] for x in report),
        speed_dps=[max(x[f"J{j + 1}_dps"] for x in report) for j in range(6)],
        over={k: sum(x[k] > 1 + 1e-9 for x in report) for k in ("speed_ratio", "acc_ratio", "jerk_ratio")},
        distinct_over={
            k: len({x["candidate"] for x in report if x[k] > 1 + 1e-9})
            for k in ("speed_ratio", "acc_ratio", "jerk_ratio")
        },
    )
    assert result["summary"][-1]["solver_degraded"] == read(DEST / "run_report.json")["degraded"]
    save(DEST / "audit.json", result)
    print(summary)


if __name__ == "__main__":
    main()
