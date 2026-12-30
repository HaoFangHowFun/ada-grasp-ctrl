"""Verify input-only records and prepare five new 200 g resets via the archived protocol."""

import csv
import importlib.util
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from importlib.metadata import version
import numpy as np
import mujoco as mj
from freeze import A, B, W, R, D, KEYS, ROOT, freeze, select
from runner import digest, case, completed
from provenance import read, check, sha, inputs
from decay_batch import CFG

os.environ.update(B=str(B), W=str(W), RUN="unified", O=CFG["sources"])
sys.path.extend([str(B / "tools"), str(W / "tools")])
import base
import physics
from closing import clock, scale_plan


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


def mass200(j: dict) -> dict:
    """Use native settling in an isolated directory and capture the exact recording-start state."""
    key = j["key"]
    folder = D / "states" / (key + "_200")
    if not (folder / "metrics.json").exists():
        # Historic resets predate Palm187. Only the trial simulator uses the new palm.
        tool = R / "tools/base.py"
        check(tool, sha(B / "review/tools/base.py"))
        spec = importlib.util.spec_from_file_location("review_base", tool)
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        original.W, original.R = D, D
        original.settle((key, 200))
    metrics = read(folder / "metrics.json")
    reset = folder / "reset.npz"
    check(reset, metrics["reset_sha256"])
    plan = read(Path(j["plan_path"]))
    z = dict(j, mass_g=200, reset_path=str(reset), reset=sha(reset), config=dict(j["config"], mass_kg=0.2))
    with tempfile.TemporaryDirectory(dir=D / "pending") as tmp:
        scene = base.scene_for(key, 200, Path(tmp))
        verify_scene(scene, z)
        sim = scene.sim
        sim.reset(scene.initial_q)
        base.restore(sim, np.load(reset)["integration"])
        np.testing.assert_allclose(sim.configuration(), plan["selector_initial_q56"], atol=1e-10, rtol=0)
        scale_plan(plan, j["closing"])
        e = physics.executor(scene, plan, z, Path(tmp))
        sim.initialize_robot(plan["initial_q56"])
        e.initial_targets = sim.targets
        e.trial.initialize(e)
        e.trial.sample("pregrasp", 0.0)
        e.trial.stream.close()
        d = sim.data
        st = base.state(sim)
        initial = hashlib.sha256(
            b"".join(np.asarray(v).tobytes() for v in [d.time, d.qpos, d.qvel, d.ctrl, d.qacc_warmstart])
        ).hexdigest()
        path = folder / "pre_200.npz"
        if path.exists():
            np.testing.assert_array_equal(np.load(path)["integration"], st)
        else:
            np.savez_compressed(path, integration=st)
        np.testing.assert_array_equal(sim.model.body("object").inertia, metrics["principal_inertia_kg_m2"])
    plan = read(Path(j["plan_path"]))
    plan["reset_by_mass"]["200"] = dict(scene=str(reset), pregrasp=str(path), sha256=sha(path))
    freeze(str(folder / "plan.json"), plan)
    return dict(
        z, plan_path=str(folder / "plan.json"), plan=sha(folder / "plan.json"), pre=sha(path), initial_sha256=initial
    )


def prepare() -> list:
    """Authenticate A by its baseline_3x lineage and preserve every historical output."""
    selection = select()
    env = inputs(B)
    check(W / "unified/settings.json", env["physics"])
    for filename in ["runtime.json", "selection.csv", "manifest.json"]:
        check(R / filename, sha(B / "review" / filename))
    hist = read(A / "source.json")
    changes = {k for k, v in hist.items() if sha(ROOT / k) != v}
    print("Changes vs A", changes)
    assert changes == {
        "script/palm187/trials.py",
        "script/palm187/evaluation.py",
        "src/ada_grasp_ctrl/dual_mpc/native_force.py",
    }
    idx = {j["fingerprint"]: j for j in read(A / "matrix.json") if j["closing"] == clock(3)}
    parents = {j["baseline_3x"] for j in read(ROOT / "output/palm187_overgrip/matrix.json")}
    with (A / "analysis/raw_index.csv").open() as f:
        known = {x["fingerprint"]: x for x in csv.DictReader(f)}
    runtime = read(R / "runtime.json")
    rows = []
    for c in selection:
        h = c["baseline_3x"]
        if not h:
            continue
        j = idx[h]
        assert h in parents and j["source"] == digest(hist)
        check(case(A, j) / "done.json", known[h]["done_sha256"])
        assert completed(A, j) and j["python"] == sys.version
        assert j["exp"] == dict(
            controller="load_adaptive",
            ratio=1.0,
            physical_mu=0.6,
            mpc_mu=0.6,
            torsion=0.02,
            unified_mu=True,
            overrides={"lift_posture_group": "E"},
        )
        assert tuple(j[k] for k in ["config", "settings", "control"]) == physics.resolve(runtime, j["exp"], j["mass_g"])
        assert j["settings"]["target_normal_force"] == 5 and not j.get("decay") and not j.get("excess_ratio")
        for k, v in j["versions"].items():
            assert (version(k) if k != "pin" else __import__("pinocchio").__version__) == v
        check(Path(j["config"]["table_plane"]), j["table"])
        rows.append(j)
    for key in KEYS:
        rows.append(mass200(next(j for j in rows if j["key"] == key and j["mass_g"] == 100)))
    assert len(rows) == 25
    freeze("inputs.json", rows)
    print("20 archived A verified, five 200 g states prepared")
    return rows


if __name__ == "__main__":
    prepare()
