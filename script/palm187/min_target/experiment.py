"""Experiment-only adapter for archived Palm187 simulation and CoorGrasp policy."""

import gzip
import pickle
from functools import lru_cache
from pathlib import Path
import tempfile
import traceback
import numpy as np
from prepare import verify_scene, base, physics
from freeze import A, D, R, ROOT, HERE, freeze
from runner import case, completed, digest, signature
from provenance import read, sha, check
import trials

RUNTIME = read(R / "runtime.json")


def pair(j: dict) -> str:
    return f"{j['candidate']}_{j['mass_g']}"


def source() -> dict:
    return {
        str(k.relative_to(ROOT)): sha(k)
        for k in [
            *(ROOT / f for f in read(A / "source.json")),
            HERE / "freeze.py",
            HERE / "experiment.py",
            HERE / "prepare.py",
            ROOT / "script/decay.sh",
        ]
    }


def adaptive(j: dict, src: str) -> dict:
    if j["mass_g"] != 200:
        return j
    z = dict(j, id=pair(j) + "_A", group="A", source=src, protocol=sha(ROOT / "script/palm187/evaluation.py"))
    z.pop("parent_fingerprint", None)
    z["fingerprint"] = signature(z)
    return z


def root(j: dict) -> Path:
    return A if j["method"] == "load_adaptive" and j["mass_g"] != 200 else D


def arms(a: dict) -> dict:
    """Transfer only the six nominal arm references, never A's optimized commands or finger policy."""
    path = case(root(a), a)
    assert completed(root(a), a)
    with gzip.open(path / "control.pkl.gz") as file:
        phases = pickle.load(file)["executed_schedule"]["stages"][-2:]
    arm = {
        s["phase"]: dict(
            start=s["arms"]["right"]["start_positions_rad"][:6],
            end=s["arms"]["right"]["positions_rad"][:6],
            waypoints=[v["right"][:6] for v in s["waypoints_rad"]],
        )
        for s in phases
    }
    assert len(arm["lift"]["waypoints"]) == 50 and set(arm) == {"lift", "hold"}
    freeze("arms/" + pair(a) + ".json", arm)
    return arm


@lru_cache(None)
def config(g: int, t: int) -> tuple:
    exp = dict(
        controller="coorgrasp",
        ratio=1.0,
        physical_mu=0.6,
        mpc_mu=0.6,
        torsion=0.02,
        overrides=dict(target_normal_force=float(t)),
    )
    cfg, settings, ctrl = physics.resolve(RUNTIME, exp, g)
    assert settings["target_normal_force"] == ctrl["final_sum_force"] == t > 0
    assert ctrl["desired_sum_force_as_traj"] and ctrl["use_desired_sum_force_ub"]
    assert ctrl["friction_cone_mu"] == 0.6 and not cfg["controller"]["hardware_enable"]
    return exp, cfg, settings, ctrl


def fixed(a: dict, t: int, src: str) -> dict:
    """Keep the physical plan, seed and collision configuration identical to A."""
    exp, cfg, settings, ctrl = config(a["mass_g"], t)
    assert all(cfg[k] == a["config"][k] for k in cfg if k != "mpc")
    timing = dict(a["closing"], increments=[t / 22 * min(3, 22 - i * 3) for i in range(8)] * 2 + [t * 3 / 22] * 44)
    z = dict(
        a,
        id=f"{pair(a)}_T{t:02d}",
        group="CG",
        method="coorgrasp",
        exp=exp,
        config=cfg,
        settings=settings,
        control=ctrl,
        source=src,
        closing=timing,
        protocol=sha(ROOT / "script/palm187/evaluation.py"),
        arm_sha256=sha(D / "arms" / (pair(a) + ".json")),
        paired_a=a["fingerprint"],
        kp=RUNTIME["coorgrasp"]["kp"],
        gains=RUNTIME["coorgrasp"]["gains"],
    )
    z.pop("parent_fingerprint", None)
    z["fingerprint"] = signature(z)
    return z


class MatchedCapture(trials.Capture):
    """Supply the historic 3x clock to the unmodified instance-local CoorGrasp policy."""

    def begin_mpc(self) -> None:
        if self.e.trial.method != "coorgrasp":
            super().begin_mpc()
            assert not self.decay and "palm187_excess_ratio" not in self.e.trial.options
            return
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
        meta = read(self.e.root / "case.json")
        path = D / "arms" / (pair(meta) + ".json")
        check(path, meta["arm_sha256"])
        arm = read(path)
        for s in self.e.plan["schedule"]["stages"][-2:]:
            ref = arm[s["phase"]]
            assert len(ref["waypoints"]) == len(s["waypoints_rad"])
            for v, q in zip(s["waypoints_rad"], ref["waypoints"]):
                v["right"][:6] = q
            s["arms"]["right"]["start_positions_rad"][:6] = ref["start"]
            s["arms"]["right"]["positions_rad"][:6] = ref["end"]
        tick = self.e.tick

        def matched_tick(stage: dict, *args: object, **kwargs: object) -> bool:
            # The generic handoff resets the first segment's start to the last actuator command.
            if stage["phase"] == "lift":
                stage["arms"]["right"]["start_positions_rad"][:6] = arm["lift"]["start"]
            return tick(stage, *args, **kwargs)

        self.e.tick = matched_tick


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
