"""Single-pass, simulation-only A1 mocap weld experiment. No stage iterator or MPC call."""

import os
import random
import traceback
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from ada_grasp_ctrl.pipeline.load_feedback import scene_friction
from ada_grasp_ctrl.pipeline.simulation_approach import execute_prefix, stable
from ada_grasp_ctrl.motion_planning.palm_approach import ARM, DT, Geometry, V, violation
from .batch import archive, digest
from .frozen import OUT, read, save
from .ideal_inputs import inputs
from .weld_scene import RUN as DEST, SOLREF, SOLIMP
from .ideal_run import errors
from ada_grasp_ctrl.pipeline.simulation_weld import WristWeld
from .weld_inputs import build


def run(row: dict) -> dict:
    """Run one verified approach, publishing an atomic replay even for a gate failure."""
    root = DEST / "trials" / (row["candidate"] + "_100")
    root.mkdir()
    random.seed(4)
    np.random.seed(4)
    e = build(row, root)
    sim = e.sim
    d = sim.data
    model = sim.model
    ref = e.approach
    end = len(ref["q"]) - 1
    b = int(ref["bound"])
    w = WristWeld(sim, ref)
    wrist = model.body("right_hand_flange").id
    frames = []
    pairs = []
    start_q = d.qpos.copy()
    start_v = d.qvel.copy()
    gains = model.actuator_gainprm.copy(), model.actuator_biasprm.copy()

    def observe(i: int, phase: str, g: Geometry, depth: np.ndarray, before: tuple | None) -> None:
        """Read independent post-step poses and the exact transmitted mocap samples."""
        assert len(frames) == i and before is None
        a = g.d
        info = (
            w.step_info
            if i
            else dict(
                weld_step=False,
                arm_force=np.zeros(6),
                iterations=0,
                eq_force=np.zeros(6),
                qacc=d.qacc.copy(),
                warning_count=int(sum(d.warning.number)),
            )
        )
        assert bool(d.eq_active[w.eq]) == (i < end)
        if 0 < i <= end:
            assert not info["arm_force"].any()
        jac = np.empty((3, model.nv))
        angular = np.empty_like(jac)
        mj.mj_jacBody(model, a, jac, angular, wrist)
        frames.append(
            dict(
                **info,
                time_s=d.time,
                phase=phase,
                qpos=d.qpos.copy(),
                qvel=d.qvel.copy(),
                weld_active=bool(d.eq_active[w.eq]),
                pd_active=bool(
                    np.array_equal(model.actuator_gainprm[w.act], w.gain)
                    and np.array_equal(model.actuator_biasprm[w.act], w.bias)
                ),
                command=d.ctrl[sim.actuators],
                torque=d.qfrc_actuator.copy(),
                grip=e.trial.grip,
                count=a.ncon,
                depth=depth,
                wrist=a.xpos[wrist].copy(),
                rotation=a.xmat[wrist].reshape(3, 3).copy(),
                mocap_pos=d.mocap_pos[w.mid].copy(),
                mocap_quat=d.mocap_quat[w.mid].copy(),
                velocity=jac @ a.qvel,
                angular=angular @ a.qvel,
                stable=i >= end and stable(d.qpos[28:56] - ref["q"][-1, 28:], d.qvel[28:56]),
            )
        )
        for (x, y), dist in zip(a.contact.geom, a.contact.dist):
            if dist < 0:
                pairs.append((i, int(x), int(y), g.policy.group(x, y), -float(dist) * 1000))

    error = ""
    with scene_friction(model, e.mpc_settings["physical_friction"]):
        e.initial_targets = sim.targets
        e.trial.initialize(e)
        try:
            e.trial.sample("approach", 0.0)
            np.testing.assert_array_equal(d.qpos, start_q)
            np.testing.assert_array_equal(d.qvel, start_v)
            with (root / "physics.jsonl").open("w") as f, w.scoped():
                execute_prefix(e, ref, f, lambda: None, weld=w, observe=observe)
        except (TimeoutError, ValueError) as exc:
            if str(exc) not in ("approach_handoff_timeout", "live_joint_limit_overshoot"):
                raise
            error = str(exc)
        finally:
            e.trial.close(root)
            if frames:
                archive({k: np.asarray([x[k] for x in frames]) for k in frames[0]}, root / "states.npz")
    assert not e.mpc_running and e.mpc is None and not e.mpc_records
    for live, original in zip((model.actuator_gainprm, model.actuator_biasprm), gains):
        np.testing.assert_array_equal(live, original)
    with np.load(root / "states.npz") as z:
        a = dict(z)
    if w.release is not None:
        save(root / "release.json", w.release)
    n = len(frames)
    idx = np.minimum(np.arange(n), end)
    t = a["time_s"] - a["time_s"][0]
    target = dict(
        q=ref["q"][idx],
        dq=ref["dq"][idx].copy(),
        wrist=ref["wrist"][idx],
        rotation=Rotation.from_quat(a["mocap_quat"], scalar_first=True).as_matrix(),
    )
    target["dq"][end + 1 :] = 0
    q = a["qpos"][:, ARM]
    v = a["qvel"][:, ARM]
    a["error"] = errors(a["wrist"], a["rotation"], q, v, target)
    a["mocap_error"] = errors(a["wrist"], a["rotation"], q, v, dict(target, wrist=a["mocap_pos"]))[:, :2]
    a.update(
        ref_q=target["q"],
        ref_v=target["dq"],
        ref_wrist=target["wrist"],
        pairs=np.asarray(pairs).reshape(-1, 5),
        limits=e.scene.robot.limits,
        initial_qpos=start_q,
        initial_qvel=start_v,
    )
    np.testing.assert_allclose(t, np.arange(n) * DT, atol=1e-9, rtol=0)
    np.testing.assert_array_equal(a["command"][1:, 28:], target["q"][1:, 28:])
    assert np.all(a["command"][:, :28] == e.initial_targets[:28])
    peak = np.linalg.norm(np.diff(a["wrist"], axis=0), axis=1) / np.diff(t) * 1000
    speed = float(max(peak[b - 1 : end])) if n > b else None
    collision = next(
        (dict(index=i, reason=violation(z, i > b)) for i, z in enumerate(a["depth"]) if violation(z, i > b)), None
    )
    handoff = e.result["approach"]["handoff"]
    arm_ok = np.all(abs(v) <= V + 1e-9) and np.all(abs(np.diff(q, axis=0) / np.diff(t)[:, None]) <= V + 1e-9)
    speed_ok = (
        speed is not None
        and speed <= 100 + 1e-6
        and arm_ok
        and np.linalg.norm(a["velocity"][b : end + 1], axis=1).max() <= 0.1 + 1e-9
    )
    reason = [
        r
        for r in (error, collision and collision["reason"], "speed" if speed is not None and not speed_ok else "")
        if r
    ]
    result = dict(
        candidate=row["candidate"],
        fingerprint=row["fingerprint"],
        mass_g=100,
        peak_mm=float(a["error"][: end + 1, 0].max()),
        peak_deg=float(a["error"][: end + 1, 1].max()),
        warnings=int(a["warning_count"].max()),
        frames=n,
        handoff=handoff,
        stable_s=float(t[-1] - t[end]) if n > end else None,
        collision_ok=collision is None,
        first_violation=collision,
        connector_peak_mm_s=speed,
        speed_ok=bool(speed_ok),
        passed=bool(handoff and not reason),
        reason=", ".join(reason),
        error=error,
    )
    archive(a, root / "replay.npz")
    save(
        root / "execution_report.json",
        dict(result=result, events=e.result["phase_events"], mpc_calls=0, stats=e.result["approach"]),
    )
    save(
        root / "done.json",
        dict(
            trajectory=row["trajectory"], row=result, sha256={f.name: digest(f) for f in root.iterdir() if f.is_file()}
        ),
    )
    return result


def main() -> int:
    """Run the verified population in order, with no retry or replacement."""
    rows = read(DEST / "verified.json")
    assert len(rows) == 50 and all(all(r[k] == v for k, v in original.items()) for r, original in zip(rows, inputs()))
    (DEST / "trials").mkdir()
    save(
        DEST / "run_manifest.yaml",
        dict(
            base=os.environ["WELD_COMMIT"],
            source=str(OUT),
            output=str(DEST),
            config=read(OUT / "config.json"),
            mass_g=100,
            scale=1,
            execution_seed=4,
            workers=1,
            mujoco=mj.__version__,
            approach="250 Hz FK to mocap, flange weld, right arm PD off until arrival",
            solref=SOLREF,
            solimp=SOLIMP,
            torquescale=1.0,
            dt=DT,
            reference_hz=50,
            hold="unmodified PD",
            mpc=False,
            source_hashes={
                str(p): digest(p)
                for p in [
                    Path(__file__),
                    *[
                        Path(__file__).with_name(x + ".py")
                        for x in ("weld_scene", "weld_inputs", "ideal_run", "ideal_inputs")
                    ],
                    Path(os.environ["S"]) / "pipeline/simulation_weld.py",
                    DEST / "models.json",
                    Path(os.environ["S"]) / "pipeline/simulation_approach.py",
                    DEST / "verified.json",
                ]
            },
        ),
    )
    results = []
    with (DEST / "failures.jsonl").open("w") as failures:
        import json

        for i, row in enumerate(rows):
            try:
                result = run(row)
                result["status"] = "success" if result["passed"] else "failure"
            except Exception:
                result = dict(candidate=row["candidate"], status="execution_error", error=traceback.format_exc())
                print(result["error"], flush=True)
                if i == 0:
                    raise
            if result["status"] != "success":
                print(json.dumps(result), file=failures, flush=True)
            results.append(result)
            save(DEST / "run_report.json", dict(finished=len(results), results=results))
            print(
                i + 1, result["candidate"], result["status"], result.get("reason"), result.get("stable_s"), flush=True
            )
    return int(any(x["status"] == "execution_error" for x in results))


if __name__ == "__main__":
    raise SystemExit(main())
