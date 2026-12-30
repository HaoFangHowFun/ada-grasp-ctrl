"""Audit the executed A1 population and reduce observed clocks, including failed trials."""

from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import csv
import os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .batch import table, signature
from .frozen import OUT, BY_ID, NAMES, MASSES, read, save, checked
from ada_grasp_ctrl.motion_planning.continuous_approach import generate
from ada_grasp_ctrl.motion_planning.palm_approach import DT
from types import SimpleNamespace

OLD = Path(os.environ["F"])
NEW = OUT / "recheck"

PLAN = read(OUT / "gate.json")


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def one(v, output=OUT, expected=None):
    key = v["candidate"] + "_" + v["mass_g"]
    frozen = BY_ID[key]
    p = output / "trials" / key
    d = read(p / "done.json")
    assert (
        d["signature"] == (expected or read(OUT / "progress.json")["signature"]) and d["trajectory"] == v["trajectory"]
    )
    for file, h in d["sha256"].items():
        checked(p / file, h)
    r = d["row"]
    assert r["fingerprint"] == v["fingerprint"] == frozen["fingerprint"]
    assert r["baseline"] == int(frozen["v5_clean"])
    prior = read(Path(frozen["path"]) / "trial.json")
    assert r["baseline"] == prior["v5_clean"]
    rep = read(p / "execution_report.json")
    score = read(p / "trial.json")
    assert r["task"] == int(r["handoff"] and rep["pipeline_completed"] and score["v5_clean"])
    with np.load(checked(OUT / "plans" / v["candidate"] / v["file"], v["trajectory"])) as f:
        a = dict(f)
    with np.load(p / "replay.npz") as f:
        t, phase, q, dq, ctrl, depth, wrist = (
            f[k] for k in ("time_s", "phase", "qpos", "qvel", "command", "depth", "wrist")
        )
    assert len(t) == r["frames"]
    np.testing.assert_allclose(np.diff(t), DT, atol=1e-11, rtol=0)
    with np.load(checked(frozen["reset_path"], frozen["reset"])) as f:
        np.testing.assert_array_equal(q[0], f["qpos"])
    assert np.all(ctrl[:, :28] == ctrl[0, :28])
    n = len(a["q"])
    b = int(a["bound"])
    mask = np.isin(phase, ["approach", "connector", "stabilize"])
    k = int(mask.sum())
    assert mask[:k].all()
    np.testing.assert_array_equal(ctrl[1 : min(k, n), 28:], a["q"][1 : min(k, n), 28:])
    if k > n:
        assert np.all(ctrl[n:k, 28:] == a["q"][-1, 28:])
    if r["handoff"]:
        assert phase[k] == "grasp" and abs(t[k - 1] - rep["mpc"]["start_s"]) < 1e-9
        assert k - n >= 13 and (k - n) * DT <= 0.4 + 1e-9
        err = np.abs(np.degrees(q[n - 1 : k, 28:56] - a["q"][-1, 28:]))
        vel = np.abs(np.degrees(dq[n - 1 : k, 28:56]))
        ok = (err[:, :6].max(1) < 0.5) & (err[:, 6:].max(1) < 2) & (vel[:, :6].max(1) < 2) & (vel[:, 6:].max(1) < 5)
        first = np.flatnonzero(np.convolve(ok.astype(int), np.ones(14), mode="valid") == 14)[0]
        assert first + 14 == len(err)
        assert abs(r["stable_s"] - (k - n) * DT) < 1e-8
        r.update(
            arm_deg=err[-1, :6].max(), hand_deg=err[-1, 6:].max(), arm_dps=vel[-1, :6].max(), hand_dps=vel[-1, 6:].max()
        )
    else:
        assert k == len(phase) and not (p / "mpc_episode.json").exists()
    dep = depth[:k] * 1000
    fast = dep[: b + 1, :10].max()
    finger = dep[b + 1 :, :5].max(initial=0.0)
    other = dep[:, 5:10].max()
    collision_ok = fast <= 1e-6 and finger <= 2.000001 and other <= 1e-6
    assert collision_ok == r["collision_ok"]
    drift = np.linalg.norm(q[:k, 56:59] - q[0, 56:59], axis=1) * 1000
    rot = Rotation.from_quat(q[:k, 59:], scalar_first=True)
    angle = np.degrees((rot * rot[0].inv()).magnitude())
    r.update(peak_mm=drift.max(), peak_deg=angle.max(), drift_end_mm=drift[-1], drift_end_deg=angle[-1])
    if r["handoff"]:
        np.testing.assert_allclose([r["handoff_mm"], r["handoff_deg"]], [drift[-1], angle[-1]], atol=1e-8)
    speed = np.r_[0, np.linalg.norm(np.diff(wrist[:k], axis=0), axis=1) * 1000 / DT]
    r.update(
        approach_complete_s=(n - 1) * DT if k >= n else None,
        via_actual_mm_s=speed[b] if k > b else None,
        via_tracking_mm=np.linalg.norm(wrist[b] - a["wrist"][b]) * 1000 if k > b else None,
        via_ref_mm_s=1000 * a["speed"][b],
        observed_s=t[-1] - t[0],
        prior_reason=prior["reason"],
        transition=f"{r['baseline']}->{r['task']}",
        pre_mpc_frames=k,
        peak_tracking_mm=(np.linalg.norm(wrist[: min(k, n)] - a["wrist"][: min(k, n)], axis=1) * 1000).max(),
    )
    r["connector_peak_mm_s"] = speed[b:].max() if k > b else None
    r["connector_after_via_mm_s"] = speed[b + 1 : min(k, n)].max() if k > b + 1 else None
    r["speed_ok"] = bool(r["connector_peak_mm_s"] <= 100 + 1e-6) if k > b else None
    for limit in (1, 2, 5):
        assert r[f"clean_{limit}"] == int(r["task"] and collision_ok and drift.max() <= limit and angle.max() <= limit)
        r[f"clean_speed_{limit}"] = int(r[f"clean_{limit}"] and r["speed_ok"])
    events = {e["phase"]: e for e in rep["phase_events"]}
    for step, nextstep in (("grasp", "squeeze"), ("squeeze", "lift"), ("lift", "hold"), ("hold", None)):
        done = nextstep in events if nextstep else bool(rep["pipeline_completed"])
        r[step + "_complete_s"] = events[step]["actual_duration_s"] if done else None
        r["to_" + step + "_s"] = events[step]["end_s"] - t[0] if done else None
    r["closing_s"] = r["grasp_s"] + r["squeeze_s"] if r["to_squeeze_s"] is not None else None
    if r["task"] and r["baseline"]:
        r["baseline_close_s"] = prior["grasp_s"] + prior["squeeze_s"]
        r["delta_close_s"] = r["closing_s"] - r["baseline_close_s"]
        r["baseline_total_s"] = prior["pregrasp_s"] + r["baseline_close_s"] + prior["lift_s"] + prior["hold_s"]
        r["delta_total_s"] = r["to_hold_s"] - r["baseline_total_s"]
    r["playback"] = str(p.relative_to(OUT if p.is_relative_to(OUT) else output) / "replay.npz")
    return r


def main():
    PROGRESS = read(OUT / "progress.json")
    assert PROGRESS["finished"] == 200 and not PROGRESS["pending"]
    assert PLAN["dynamic_allowed"] and read(NEW / "gate.json")["dynamic_allowed"]
    assert read(NEW / "preflight.json") == dict(signature=signature(), executor_checks=200, dynamic_allowed=True)
    for directory in [OUT, NEW]:
        gate = read(directory / "gate.json")
        for f, h in gate["tables"].items():
            checked(directory / f, h)
        for n, h in gate["results"].items():
            checked(directory / "plans" / n / "result.json", h)
    v = records(OUT / "validation_200.csv")
    assert len(v) == len({r["fingerprint"] for r in v}) == 200
    for x, y in zip(v, records(NEW / "validation_200.csv"), strict=True):
        assert (
            x["fingerprint"] == y["fingerprint"]
            and x["trajectory"] == y["trajectory"]
            and x["status"] == y["status"] == "pass"
        )
        checked(NEW / "plans" / y["candidate"] / y["file"], y["trajectory"])
    pa = []
    for n in NAMES:
        old = read(OLD / "plans" / n / "result.json")["plan"]
        p = read(OUT / "plans" / n / "result.json")["plan"]
        assert p["sha256"] == read(NEW / "plans" / n / "result.json")["plan"]["sha256"]
        with np.load(OUT / "plans" / n / "ref.npz") as f:
            q = f["q"]
            dense, c, _ = generate(SimpleNamespace(start=q[0], goal=q[-1]), dict(f), 2)
            assert np.array_equal(dense[::2], q)
            step = abs(np.diff(dense, axis=0)).max()
            assert step <= 0.01
            assert not (np.linalg.norm(np.diff(q[:, 28:34], axis=0), axis=1) == 0).any()
            pa.append(
                dict(
                    candidate=n,
                    old_s=old.get("duration_s"),
                    new_s=p["duration_s"],
                    delta_s=p["duration_s"] - old["duration_s"] if old["status"] == "pass" else None,
                    max_step_rad=step,
                    via_mm=p["offset_mm"],
                    via_mm_s=p["via_speed_mm_s"],
                    peak_mm_s=p["connector_peak_mm_s"],
                    method=p["method"],
                    wall_s=p["wall_s"],
                    recovered=int(old["status"] != "pass"),
                )
            )
    table("paired_planning.csv", pa)
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(one, v))
    assert len(rows) == 200
    table("paired_200.csv", rows)
    table("failures.csv", [x for x in rows if not x["task"]])
    times = []

    def add(group, metric, values):
        a = np.array([x for x in values if x is not None])
        if len(a):
            times.append(
                dict(
                    group=group,
                    metric=metric,
                    n=len(a),
                    mean=a.mean(),
                    median=np.median(a),
                    p95=np.percentile(a, 95),
                    maximum=a.max(),
                )
            )

    for key in ("wall_s", "new_s", "old_s", "delta_s", "max_step_rad", "via_mm_s", "via_mm", "peak_mm_s"):
        add("planning", key, [r[key] for r in pa])
    add("planning", "new_matched_s", [r["new_s"] for r in pa if r["old_s"]])
    summary = []
    for m in (0, *MASSES):
        block = [x for x in rows if not m or x["mass_g"] == m]
        metrics = {
            k: sum(r[k] for r in block)
            for k in (
                "task",
                "baseline",
                "clean_1",
                "clean_2",
                "clean_5",
                "clean_speed_1",
                "clean_speed_2",
                "clean_speed_5",
                "handoff",
                "collision_ok",
            )
        }
        metrics.update({key: sum(r["transition"] == key for r in block) for key in ("1->1", "1->0", "0->1", "0->0")})
        metrics.update(
            mass=m or "all",
            n=len(block),
            fast_violation=sum(r["fast_mm"] > 1e-6 for r in block),
            finger_violation=sum(r["slow_finger_mm"] > 2.000001 for r in block),
            other_violation=sum(r["other_mm"] > 1e-6 for r in block),
            speed_violation=sum(not r["speed_ok"] for r in block if r["speed_ok"] is not None),
            speed_missing=sum(r["speed_ok"] is None for r in block),
        )
        summary.append(metrics)
    table("summary.csv", summary)
    for group, subset in [
        ("all", rows),
        ("paired", [r for r in rows if r["task"] and r["baseline"]]),
        ("fail", [r for r in rows if not r["task"]]),
    ]:
        for k in (
            "approach_complete_s",
            "stable_s",
            "grasp_complete_s",
            "squeeze_complete_s",
            "closing_s",
            "to_squeeze_s",
            "to_lift_s",
            "to_hold_s",
            "baseline_close_s",
            "delta_close_s",
            "baseline_total_s",
            "delta_total_s",
            "observed_s",
            "peak_mm",
            "peak_deg",
            "handoff_mm",
            "handoff_deg",
            "via_actual_mm_s",
            "via_tracking_mm",
            "connector_peak_mm_s",
            "connector_after_via_mm_s",
            "peak_tracking_mm",
            "arm_deg",
            "hand_deg",
            "arm_dps",
            "hand_dps",
        ):
            add(group, k, [r.get(k) for r in subset])
    add("handoff", "stable_s", [r["stable_s"] for r in rows if r["handoff"]])
    table("timing.csv", times)
    counts = Counter((r["reason"], r["last_phase"]) for r in rows if not r["task"])
    print(summary, counts)
    save(
        OUT / "audit.json",
        dict(
            execution_signature=PROGRESS["signature"],
            planning_signature=PLAN["signature"],
            recheck_signature=signature(),
            identical_references=200,
            validated_trials=len(rows),
            unique_cases=len({x["fingerprint"] for x in rows}),
            max_dense_step_rad=max(r["max_step_rad"] for r in pa),
            all_frames=sum(x["frames"] for x in rows),
        ),
    )


if __name__ == "__main__":
    main()
