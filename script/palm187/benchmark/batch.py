"""New CG19 only, using the archived matched 3x clock and native stop policy."""

import json
import ast
import csv
import os
import sys
import fcntl
import tempfile
import traceback
from pathlib import Path
from multiprocessing import get_context
import numpy as np
import mujoco as mj
from runner import ROOT, case, completed, digest, signature, write
from provenance import inputs, read, check, sha
from closing import clock, validate_plan

X = ROOT.parent / "palm187_fb63f81/output"
B = X / "benchmark600_187/validated"
W = ROOT.parent / "preflight_635096c/output/generalization"
D = ROOT / "output/five_benchmark_01"
R = W / "unified/review"
F = ROOT.parent / "palm187_rotation_ablation/output/palm187_hold200_01"
Z = X / "palm187_position_speed"
M = X / "palm187_matched"
A = X / "palm187_closing_speed"
os.environ.update(B=str(B), W=str(W), RUN="unified", O=str(ROOT.parent / "ada-grasp-ctrl/output"))
sys.path.extend([str(B / "tools"), str(W / "tools")])
import base  # noqa: E402
import trials  # noqa: E402


def verify_scene(scene: object, j: dict) -> None:
    """Keep the archived collision verification, rebasing only mesh locations."""
    asset = read(R / j["asset_file"])
    check(R / j["asset_file"], j["asset"])
    for entry in asset["metadata"]["collision_sources"]:
        entry["path"] = str(ROOT / Path(entry["path"]).relative_to(ROOT.parent / "preflight_635096c"))
    base.check_scene(scene, asset)
    model = scene.sim.model
    assert model.opt.disableflags & mj.mjtDisableBit.mjDSBL_GRAVITY
    b = model.body("object")
    np.testing.assert_array_equal(scene.sim.data.xfrc_applied[b.id], [0, 0, -j["mass_g"] / 100, 0, 0, 0])
    np.testing.assert_array_equal(
        scene.sim.data.qfrc_applied[model.jnt_dofadr[model.joint("object_free").id] :][:6], np.zeros(6)
    )


class MatchedCapture(trials.Capture):
    """Supply the historic 3x clock to the unmodified instance-local CoorGrasp policy."""

    def begin_mpc(self) -> None:
        assert self.e.trial.method == "coorgrasp"
        clock = self.closing
        self.closing = None
        super().begin_mpc()
        self.closing = clock
        ep = self.e.mpc
        runner = ep.runner
        assert len(runner.path_approach) == len(runner.path_squeeze) == 8
        runner.closing_wait_steps = clock["wait"]
        assert ep.controller.max_steps() == 60 and ep.native is None
        policy = ep.controller.policy
        target = self.e.mpc_settings["target_normal_force"]
        assert policy.final_sum_force == target and policy.desired_sum_force_upper == target + 0.2
        control = policy.control

        def timed(runner: object, step: object) -> object:
            policy.force_increment = clock["increments"][step.index]
            result = control(runner, step)
            result.diagnostics["increment_N"] = policy.force_increment
            return result

        policy.control = timed


def worker(j: dict) -> dict | None:
    """Build an independent scene for every T and publish by the original atomic runner."""
    try:
        with tempfile.TemporaryDirectory(dir=D / "pending") as tmp:
            scene = base.scene_for(j["key"], j["mass_g"], Path(tmp))
            verify_scene(scene, j)
            metrics = read(Path(R / j["reset_path"]).parent / "metrics.json")
            np.testing.assert_array_equal(scene.sim.model.body("object").inertia, metrics["principal_inertia_kg_m2"])
            trials.Capture = MatchedCapture
            trials.run_case(scene, j, D)
    except Exception:
        return dict(id=j["id"], error=traceback.format_exc(), status="execution_error")
    return None


def execute(jobs: list) -> None:
    todo = [v for v in jobs if not completed(D, v)]
    if not todo:
        return
    with get_context("fork").Pool(min(8, len(todo)), maxtasksperchild=1) as pool:
        errors = [v for v in pool.imap_unordered(worker, todo) if v]
    if errors:
        with (D / "failures.jsonl").open("a") as f:
            for err in errors:
                print(json.dumps(err), file=f)
        raise RuntimeError(errors[0])


def audit(j):
    p = case(D, j)
    done = completed(D, j)
    assert done and done["runtime_mu"] == 0.3
    trial = read(p / "trial.json")
    assert done["clean"] == trial["v5_clean"] and trial["initial_sha256"] == j["initial_sha256"]
    with np.load(p / "replay.npz") as z, np.load(p / "contacts.npz") as c:
        assert (c["friction"] == [0.6, 0.6, 0.02, 0.0001, 0.0001]).all()
        ph = z["phase"]
        ii = np.flatnonzero(np.isin(ph, ["lift", "hold"]))
        cmd = z["command"]
    steps = [x["diagnostics"] for x in read(p / "mpc_episode.json")["steps"]]
    ex = read(p / "execution_report.json")
    gate = ex["mpc"].get("native_completion", {})
    result = dict(id=j["id"], strict=done["clean"], reason=done["reason"], gate=trial["gate"])
    if j["method"] == "coorgrasp":
        t = j["settings"]["target_normal_force"]
        assert all(r["phase"] in ("grasp", "squeeze") for r in steps)
        previous = 0.2
        ramp = [s for s in steps if "desired_sum_force" in s]
        for s in ramp:
            i = s["index"]
            delta = t / 22 * (1 if i in (7, 15) else 3)
            assert abs(s["increment_N"] - delta) < 1e-12 and s["max_steps"] == 60 and s["final_sum_force"] == t
            observed = s["current_sum_force"]
            expected = max(0.2, observed - delta) if s["stage"] == 1 else min(t + 0.2, max(observed, previous) + delta)
            previous = s["desired_sum_force"]
            assert abs(previous - expected) < 1e-10
        if gate:
            assert gate["final_sum_force"] == t and gate["path_length"] == 16 and gate["max_steps"] == 60
            assert gate["force_complete"] == (gate["current_sum_force"] > t)
        if len(ii):
            assert gate["force_complete"] and gate["reference_complete"] and 16 <= gate["index"] <= 60
            assert np.max(np.abs(cmd[ii, 34:] - cmd[ii[0] - 1, 34:])) < 1e-12
        result.update(
            endpoint_N=previous if ramp else None,
            endpoint_stage=ramp[-1]["stage"] if ramp else None,
            reached=int(bool(gate.get("force_complete"))),
            ready=int(bool(len(ii))),
            fingers_complete=int(bool(gate.get("fingers_complete"))),
            updates=len(ramp),
        )
    if len(ii):
        assert (ph == "grasp").sum() == 200 and (ph == "squeeze").sum() == 25 * (gate["index"] - 8)
    return result


def freeze(name, value):
    p = D / name
    if p.exists():
        assert read(p) == value, name
    else:
        write(p, value)


def main():
    lock = (D / "batch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    inputs(B)
    check(M / "matrix.json", "70a4e18c2af738e095f13472efef3882b0dab30997952daaf0284a021ae76d3c")
    check(A / "matrix.json", "81a0ea804a62bb938a619687f0692eef3d75be94fabfd32fe76b1c57e48c4615")
    for file, h in read(Z / "source.json").items():
        check(ROOT / file, h)
    # Keep the original simulation identity on resume. Only error logging and
    # formatting have changed. Check executable worker and clock against the snapshot.
    snapshot = D / "source/batch.py"
    check(snapshot, "1f0a3fa347f4274ac5d99d8375572fcb6e8c48c045b999eebc4d4331e42926f6")

    def bodies(file):
        return {
            node.name: ast.dump(node)
            for node in ast.parse(file.read_text()).body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name != "main"
        }

    assert bodies(snapshot) == bodies(Path(__file__))
    src = {p.name: sha(p) for p in (snapshot, Path(__file__).with_name("run.sh"), Z / "source.json")}
    idx = {r["fingerprint"]: r for r in csv.DictReader(open(M / "analysis/raw_index.csv")) if r["group"] == "CG19"}
    jobs = []
    for j in read(M / "matrix.json"):
        if j["group"] != "CG19":
            continue
        p = case(M, j)
        assert signature(j) == j["fingerprint"] and str(p) == idx[j["fingerprint"]]["path"]
        check(p / "done.json", idx[j["fingerprint"]]["done_sha256"])
        check(Path(j["plan_path"]), j["plan"])
        check(R / j["reset_path"], j["reset"])
        check(B / "models" / (j["key"] + ".mjb"), j["model"])
        plan = read(Path(j["plan_path"]))
        check(R / plan["reset_by_mass"][str(j["mass_g"])]["pregrasp"], j["pre"])
        timing = clock(3)
        validate_plan(plan, timing)
        assert j["config"]["environment"] == "simulation" and not j["config"]["controller"]["hardware_enable"]
        assert j["exp"] == dict(
            controller="coorgrasp",
            ratio=1.0,
            physical_mu=0.6,
            mpc_mu=0.3,
            torsion=0.02,
            overrides=dict(target_normal_force=19.0),
        )
        assert j["control"]["final_sum_force"] == 19 and j["control"]["friction_cone_mu"] == 0.3
        timing["increments"] = [19 / 22 * min(3, 22 - i * 3) for i in range(8)] * 2 + [19 * 3 / 22] * 44
        v = dict(
            j,
            id=j["id"] + "x3",
            group="CG19x3",
            closing=timing,
            source=digest(src),
            parent_fingerprint=j["fingerprint"],
        )
        v["fingerprint"] = signature(v)
        jobs.append(v)
    assert len(jobs) == len(idx) == 200
    freeze("matrix.json", jobs)
    freeze("source.json", src)
    pilot = [
        next(j for j in jobs if j["key"] == obj and j["mass_g"] == g)
        for obj, g in [("can", 100), ("mug", 400), ("box", 600), ("detergent", 800)]
    ]
    execute(pilot)
    smoke = [audit(j) for j in pilot]
    print(smoke)
    assert any(r["ready"] for r in smoke)
    freeze("smoke.json", smoke)
    print("smoke passed")
    execute(jobs)
    with get_context("fork").Pool(6) as pool:
        res = pool.map(audit, jobs)
    freeze("audit.json", res)
    print(len(res), sum(r["strict"] for r in res))


if __name__ == "__main__":
    main()
