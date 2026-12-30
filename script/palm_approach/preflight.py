"""Check all manifests and construct simulation executors without stepping any scene."""

import csv
from concurrent.futures import ProcessPoolExecutor
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
from ada_grasp_ctrl.pipeline.simulation_executor import SimulationExecutor

from .batch import CONFIG, signature, validate_inputs, table
from .frozen import OUT, NAMES, BY_ID, FrozenScene, checked, read, save


def inspect_batch():
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions")
    gate = read(OUT / "gate.json")
    assert not gate["pending"] and gate["signature"] == signature()
    validate_inputs()
    for file in ["planning_50.csv", "validation_200.csv", "config.json"]:
        checked(OUT / file, gate["tables"][file])
    assert read(OUT / "config.json") == json.loads(json.dumps(CONFIG))
    with (OUT / "planning_50.csv").open() as f:
        plans = list(csv.DictReader(f))
    with (OUT / "validation_200.csv").open() as f:
        validation = list(csv.DictReader(f))
    assert [p["candidate"] for p in plans] == NAMES and gate["unique_grasps"] == len(plans) == 50
    assert sorted(v["candidate"] + "_" + v["mass_g"] for v in validation) == sorted(BY_ID)
    assert gate["conditions"] == len(validation) == 200
    assert len(set(v["fingerprint"] for v in validation)) == 200
    for p in plans:
        name = p["candidate"]
        root = OUT / "plans" / name
        data = read(checked(root / "result.json", gate["results"][name]))
        assert p["status"] == data["plan"]["status"] and p["signature"] == gate["signature"]
        checked(root / "ref.npz", p["sha256"])
        for v in data["validation"]:
            r = BY_ID[name + "_" + str(v["mass_g"])]
            assert r["fingerprint"] == v["fingerprint"] and v["signature"] == gate["signature"]
            for k in ("model", "reset", "plan", "candidate", "key"):
                assert v[k] == r[k]
            item = next(x for x in validation if x["fingerprint"] == r["fingerprint"])
            assert all(v[k] == item[k] for k in ("status", "file", "trajectory", "signature", "error"))
            checked(root / v["file"], v["trajectory"])
    ok = sum(p["status"] == "pass" for p in plans)
    n = sum(v["status"] == "pass" for v in validation)
    assert gate["planned"] == ok and gate["validated"] == n and gate["dynamic_allowed"] == (ok == 50 and n == 200)
    return gate, validation


def approved_batch():
    gate, rows = inspect_batch()
    if not gate["dynamic_allowed"]:
        raise RuntimeError(f"Dynamic batch blocked: {gate['planned']}/50 plans, {gate['validated']}/200 conditions")
    return rows


def build(v, root):
    s = FrozenScene(BY_ID[v["candidate"] + "_" + v["mass_g"]])
    with np.load(checked(OUT / "plans" / v["candidate"] / v["file"], v["trajectory"])) as f:
        ref = dict(f)
    old = [a.copy() for a in (s.sim.data.qpos, s.sim.data.qvel, s.sim.data.ctrl)]
    t = s.sim.data.time
    e = SimulationExecutor(s, s.plan, s.cfg, root, mpc_settings=s.job["settings"], approach=ref)
    assert e.sim.data.time == t and not e.mpc_running
    for a, b in zip(old, (e.sim.data.qpos, e.sim.data.qvel, e.sim.data.ctrl)):
        np.testing.assert_array_equal(a, b)
    cfg = e.mpc_settings
    assert cfg["closing_speed"] == 3 and cfg["physical_friction"] == 0.6 and cfg["lift_posture_group"] == "E"
    assert cfg["target_normal_force"] == 5 and cfg["squeeze_reference_ratio"] == 1 and cfg["mode"] == "load_adaptive"
    assert e.trial.mass == int(v["mass_g"]) / 1000
    return e


def static_probe(v):
    with TemporaryDirectory(dir=OUT) as tmp:
        e = build(v, Path(tmp))
        return dict(
            candidate=v["candidate"],
            mass_g=v["mass_g"],
            frames=len(e.approach["q"]),
            initial_time_s=e.sim.data.time,
            stepped=False,
        )


if __name__ == "__main__":
    gate, rows = inspect_batch()
    with ProcessPoolExecutor(CONFIG["workers"]) as pool:
        passed = list(pool.map(static_probe, [v for v in rows if v["status"] == "pass"]))
    table("executor_static.csv", passed)
    assert len(passed) == gate["validated"]
    print("Offline executor construction", len(passed), "without stepping")
    save(
        OUT / "preflight.json",
        dict(signature=gate["signature"], executor_checks=len(passed), dynamic_allowed=gate["dynamic_allowed"]),
    )
    if not gate["dynamic_allowed"]:
        try:
            approved_batch()
        except RuntimeError as exc:
            print(str(exc))
        else:
            raise AssertionError("A failed batch was admitted")
