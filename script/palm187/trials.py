"""One isolated process per scene group. Raw records are atomically published."""

import gc
import os
import random
import tempfile
import time
import traceback
from pathlib import Path
import numpy as np
from base import R, restore, scene_for, check_scene, dump, v
from observe import Observe
from physics import executor
from provenance import read, sha, check
from evaluation import assess


class Capture(Observe):
    """Validate the contacts seen by the recorder and the live MPC instance."""

    runtime_mu = None

    def frame(self, phase: str, nominal: np.ndarray) -> None:
        d = self.e.sim.data
        if d.ncon and not (d.contact.friction[:, :2] == self.e.trial.hand_sliding_mu).all():
            raise ValueError("Unexpected effective friction")
        if getattr(self.e.trial, "scene_mu", None) is not None:
            mu = self.e.trial.scene_mu
            assert (d.contact.friction == [mu, mu, self.torsion, 0.0001, 0.0001]).all()
        super().frame(phase, nominal)

    def begin_mpc(self) -> None:
        super().begin_mpc()
        if self.decay:
            from decay import DESIGN, DecayMemory

            assert self.decay == DESIGN and self.e.trial.side == "right"
            native = self.e.mpc.native
            native.memory = DecayMemory(self.e.trial, native.memory.goal, native.memory.mu)
        if self.closing:
            ep = self.e.mpc
            n = self.closing["updates"]
            assert len(ep.runner.path_approach) == len(ep.runner.path_squeeze) == n
            ep.runner.closing_wait_steps = self.closing["wait"]
            ep.native.ramp.closing_increments = tuple(self.closing["increments"])
            assert ep.controller.max_steps() == len(ep.native.ramp.closing_increments)
        ctrl = self.e.mpc.runner.grasp_ctrl
        self.runtime_mu = ctrl.mu
        assert ctrl.parameters.friction_cone_mu == self.runtime_mu == self.expected_mu
        assert ctrl.final_sum_force == self.e.mpc_settings["target_normal_force"]
        if self.e.trial.method == "load_adaptive":
            assert self.e.mpc.native.lift_posture_group == "E"
            expected = self.runtime_mu if self.e.mpc_settings.get("unified_mu") else 0.5
            assert self.e.mpc.native.memory.mu == expected
        else:
            assert self.e.mpc.native is None


def run_case(scene: object, j: dict, dest: Path) -> None:
    start = time.time()
    label = j["id"]
    g = j["mass_g"]
    method = j["method"]
    out = Path(tempfile.mkdtemp(prefix=label + ".", dir=dest / "pending"))
    sim = scene.sim
    sim.reset(scene.initial_q)
    check(R / j["reset_path"], j["reset"])
    restore(sim, np.load(R / j["reset_path"])["integration"])
    check(Path(j["plan_path"]), j["plan"])
    plan = read(Path(j["plan_path"]))
    if "closing" in j:
        from closing import scale_plan

        scale_plan(plan, j["closing"])
    pre = R / plan["reset_by_mass"][str(g)]["pregrasp"]
    check(pre, j["pre"])
    expected = np.load(pre)["integration"]
    random.seed(4)
    np.random.seed(4)
    e = executor(scene, plan, j, out)
    assert sim.model.body("object").mass[0] == g / 1000
    if "excess_ratio" in j:
        assert j["decay"] and j["config"]["environment"] == "simulation"
        e.trial.options["palm187_excess_ratio"] = j["excess_ratio"]
    dump(out / "case.json", dict(j, started=start))
    with Capture(e, expected, Path(os.environ["B"]) / "models" / (j["key"] + ".mjb")) as obs:
        obs.decay = j.get("decay")
        obs.closing = j.get("closing")
        obs.torsion = j["exp"].get("torsion")
        obs.expected_mu = j["exp"].get("mpc_mu")
        ex = e.run(realtime=False, continue_hold=False)
    assert e.recording.rows and len(obs.offsets) == len(e.recording.rows) + 1
    assert ex["status"] in ("completed", "solver_degraded", "sim_numerical_failure", "motion_failed"), ex
    assert v.jsonable(e.trial.meta["gains"]) == j["gains"]
    if method == "position":
        assert e.mpc is None and not obs.decisions and not obs.solves
    elif e.mpc is not None:
        np.testing.assert_array_equal(e.mpc.runner.grasp_ctrl.Kp.diagonal(), j["kp"])
        assert (
            e.mpc.controller.max_steps() == j.get("closing", {}).get("max_steps", 88)
            and obs.runtime_mu == obs.expected_mu
        )
    done = dict(
        id=label,
        key=j["key"],
        fixture=j["candidate"],
        method=method,
        mass_g=g,
        fingerprint=j["fingerprint"],
        status=ex["status"],
        error=ex.get("error"),
        frames=len(e.recording.rows),
        runtime_mu=obs.runtime_mu,
        elapsed=time.time() - start,
        finished=time.time(),
        decisions=len(obs.decisions),
        solves=len(obs.solves),
    )
    result = assess(j, out, done)
    assert result["initial_sha256"] == j["initial_sha256"]
    done.update(
        clean=result["v5_clean"],
        reason=result["reason"],
        solver_degraded=result["solver_degraded"],
        sha256={p.name: sha(p) for p in out.iterdir() if p.is_file()},
    )
    dump(out / "done.json", done)
    (dest / "cases" / j["fingerprint"]).mkdir(exist_ok=True)
    out.rename(dest / "cases" / j["fingerprint"] / label)
    print(time.strftime("%FT%T"), label, done["reason"], done["frames"], round(done["elapsed"], 2), flush=True)


def group(args: tuple) -> list:
    jobs, dest = args
    j = jobs[0]
    errors = []
    with tempfile.TemporaryDirectory(dir=dest / "pending") as tmp:
        scene = scene_for(j["key"], j["mass_g"], Path(tmp))
        asset = read(R / j["asset_file"])
        if j.get("decay"):
            # Rebase only the checkout prefix in the in-memory reference. Still check every mesh digest.
            from runner import ROOT

            for entry in asset["metadata"]["collision_sources"]:
                suffix = Path(entry["path"]).relative_to(ROOT.parent / "preflight_635096c")
                entry["path"] = str(ROOT / suffix)
        check_scene(scene, asset)
        metrics = read(R / "states" / f"{j['key']}_{j['mass_g']}" / "metrics.json")
        np.testing.assert_array_equal(scene.sim.model.body("object").inertia, metrics["principal_inertia_kg_m2"])
        for j in jobs:
            if (dest / "PAUSE").exists():
                break
            try:
                run_case(scene, j, dest)
            except Exception:
                errors.append(dict(id=j["id"], status="execution_error", error=traceback.format_exc()))
                print(errors[-1], flush=True)
                break
            gc.collect()
    return errors
