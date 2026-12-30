"""Gated A1 experiments, using the original Palm187 recorder and v5 reduction."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import sys
import random
import time
import traceback
from pathlib import Path
import numpy as np
import mujoco as mj

from .frozen import OUT, BY_ID, read, save, checked
from .batch import digest, table, signature, ROOT
from .preflight import approved_batch, build
from ada_grasp_ctrl.motion_planning.palm_approach import Contacts

BENCH = Path(os.environ["B"])
TOOLS = BENCH / "output/benchmark600_187/validated/tools"
EVAL = BENCH / "script/palm187"


def imports(output: Path = OUT):
    sys.path.extend([str(TOOLS), str(EVAL)])
    # The historical instrumentation reads these paths on import.
    os.environ.update(W=str(output), RUN="instrumentation")
    from observe import Observe
    from evaluation import assess

    return Observe, assess


def runtime_id():
    files = [Path(__file__), Path(__file__).with_name("preflight.py"), TOOLS / "observe.py", EVAL / "evaluation.py"]
    for folder in ("pipeline", "dual_mpc"):
        files += sorted((ROOT / "src/ada_grasp_ctrl" / folder).glob("*.py"))
    import hashlib

    return hashlib.sha256((signature() + "".join(map(digest, files))).encode()).hexdigest()


def name(v):
    return v["candidate"] + "_" + v["mass_g"]


def run_one(v, sig, output=OUT, *, executor_factory=None):
    start = time.monotonic()
    key = name(v)
    root = output / "trials" / key
    if root.exists():
        done = root / "done.json"
        if done.exists():
            old = read(done)
            if old["signature"] != sig or old["trajectory"] != v["trajectory"]:
                raise ValueError("Incompatible trial, archive before resuming")
            for file, h in old["sha256"].items():
                checked(root / file, h)
            return old["row"]
        root.rename(output / "archive" / f"{key}_partial_{time.time_ns()}")
    root.mkdir()
    try:
        Observe, assess = imports(output)
        random.seed(4)
        np.random.seed(4)
        e = (executor_factory or build)(v, root)
        weld = getattr(e, "approach_weld", None)
        job = e.scene.job
        save(root / "case.json", dict(job, approach_sha=v["trajectory"], signature=sig))
        sim = e.sim
        m = sim.model
        contact = Contacts(sim)
        initial = sim.data.qpos.copy(), sim.data.qvel.copy(), sim.data.time
        assert e.mpc_settings["physical_friction"] == 0.6 and e.trial.scene_mu == 0.6

        class Capture(Observe):
            runtime_mu = None

            def start(self):
                np.testing.assert_array_equal(sim.data.qpos, initial[0])
                np.testing.assert_array_equal(sim.data.qvel, initial[1])
                assert sim.data.time == initial[2]
                self.frame("approach", sim.targets)

            def frame(self, phase, nominal):
                super().frame(phase, nominal)
                d = self.buffer
                mj.mj_comPos(m, d)
                mj.mj_collision(m, d)
                if d.warning.number.any():
                    raise RuntimeError("replay collision memory")
                e.recording.rows[-1].update(
                    wrist=d.body("right_hand_flange").xpos.copy(), depth=contact.observe(d), count=d.ncon
                )

                if weld is not None:
                    live = sim.data
                    info = weld.step_info if phase in ("approach", "connector", "stabilize") else {}
                    e.recording.rows[-1].update(
                        rotation=d.body("right_hand_flange").xmat.copy().reshape(3, 3),
                        weld_step=info.get("weld_step", False),
                        weld_active=bool(live.eq_active[weld.eq]),
                        pd_active=bool(
                            np.array_equal(m.actuator_gainprm[weld.act], weld.gain)
                            and np.array_equal(m.actuator_biasprm[weld.act], weld.bias)
                        ),
                        mocap_pos=live.mocap_pos[weld.mid].copy(),
                        mocap_quat=live.mocap_quat[weld.mid].copy(),
                        eq_force=info.get("eq_force", np.zeros(6)),
                        iterations=int(live.solver_niter.max()),
                        warning_count=int(sum(live.warning.number)),
                    )

            def begin_mpc(self):
                if weld is not None:
                    assert weld.release and not sim.data.eq_active[weld.eq] and weld.release["pd_restored"]

                assert e.result["approach"]["handoff"]
                d = sim.data
                before = d.time, d.qpos.copy(), d.qvel.copy(), d.ctrl.copy()
                super().begin_mpc()
                assert d.time == before[0]
                for a, b in zip(before[1:], (d.qpos, d.qvel, d.ctrl)):
                    np.testing.assert_array_equal(a, b)
                ep = e.mpc
                ctrl = ep.runner.grasp_ctrl
                self.runtime_mu = ctrl.mu
                assert ctrl.parameters.friction_cone_mu == self.runtime_mu == ep.native.memory.mu == 0.6
                assert ep.native.lift_posture_group == "E" and ctrl.final_sum_force == 5
                assert len(ep.runner.path_approach) == len(ep.runner.path_squeeze) == 8
                assert ep.controller.wait_steps == 44 and ep.controller.max_steps() == 60
                np.testing.assert_array_equal(ctrl.Kp.diagonal(), job["kp"])

        with Capture(e, None, None) as obs:
            report = e.run(realtime=False, continue_hold=False)
        if weld is not None:
            save(root / "release.json", weld.release)
        if (
            report.get("error")
            and report["status"] == "motion_failed"
            and report["error"] != "approach_handoff_timeout"
        ):
            print("review motion failure", key, report["error"], flush=True)
        done = dict(
            status=report["status"],
            error=report.get("error"),
            elapsed=time.monotonic() - start,
            runtime_mu=obs.runtime_mu,
            frames=len(e.recording.rows),
        )
        score = assess(dict(job, settings=e.mpc_settings), root, done)
        stats = report["approach"]
        with np.load(root / "replay.npz") as f:
            phase = f["phase"]
            times = f["time_s"] - f["time_s"][0]
            prefix = np.isin(phase, ["approach", "connector", "stabilize"])
            z = f["depth"][prefix] * 1000
            b = int(e.approach["bound"])
            fast = z[: b + 1, :10].max()
            slow = z[b + 1 :, :5].max(initial=0)
            outer = z[:, 5:10].max()
            wrist = f["wrist"][prefix]
            speed = np.r_[0, np.linalg.norm(np.diff(wrist, axis=0), axis=1) / 0.004 * 1000]
            assert len(z) > 0

            def until(ph):
                ix = np.flatnonzero(phase == ph)
                return (
                    times[ix[-1]]
                    if len(ix) and any(x["phase"] == ph and "end_s" in x for x in report["phase_events"])
                    else None
                )

            task = int(score["v5_clean"] and stats["handoff"] and report["pipeline_completed"])
            row = dict(
                candidate=v["candidate"],
                mass_g=int(v["mass_g"]),
                fingerprint=v["fingerprint"],
                baseline=int(BY_ID[key]["v5_clean"]),
                task=task,
                status=done["status"],
                error=done["error"],
                reason=score["reason"],
                last_phase=score["last_phase"],
                frames=done["frames"],
                wall_s=done["elapsed"],
                approach_s=times[min(len(z), len(e.approach["q"])) - 1],
                stable_s=stats.get("wait_s"),
                handoff=stats["handoff"],
                grasp_s=score.get("grasp_s"),
                squeeze_s=score.get("squeeze_s"),
                squeeze_end_s=until("squeeze"),
                lift_end_s=until("lift"),
                hold_end_s=until("hold"),
                fast_mm=fast,
                slow_finger_mm=slow,
                other_mm=outer,
                collision_ok=stats["first_violation"] is None,
                first_violation=stats["first_violation"],
                connector_peak_mm_s=speed[b:].max(initial=0),
                peak_mm=stats["peak_mm"],
                peak_deg=stats["peak_deg"],
                handoff_mm=stats.get("handoff_mm"),
                handoff_deg=stats.get("handoff_deg"),
            )
        if weld is not None:
            row.update(
                pd=v["pd"],
                pd_reason=v["pd_reason"],
                prior_reason=v["prior_reason"],
                solver_degraded=int(score["solver_degraded"]),
            )
        for limit in (1, 2, 5):
            row[f"clean_{limit}"] = int(
                task and row["collision_ok"] and row["peak_mm"] <= limit and row["peak_deg"] <= limit
            )
        files = {f.name: digest(f) for f in root.iterdir() if f.is_file() and f.name != "done.json"}
        save(root / "done.json", dict(signature=sig, trajectory=v["trajectory"], sha256=files, row=row))
        return row
    except Exception:
        (root / "infra.log").write_text(traceback.format_exc())
        raise


def main():
    rows = approved_batch()
    assert read(OUT / "preflight.json") == dict(signature=signature(), executor_checks=200, dynamic_allowed=True)
    sig = runtime_id()
    imports()
    completed = {}

    def record(row):
        completed[row["fingerprint"]] = row
        table("execution_200.csv", [completed[v["fingerprint"]] for v in rows if v["fingerprint"] in completed])
        save(
            OUT / "progress.json",
            dict(
                signature=sig,
                finished=len(completed),
                task=sum(r["task"] for r in completed.values()),
                pending=[name(v) for v in rows if v["fingerprint"] not in completed],
            ),
        )
        print(
            len(completed),
            row["candidate"],
            row["mass_g"],
            row["status"],
            row["reason"],
            round(row["wall_s"], 2),
            flush=True,
        )

    with ProcessPoolExecutor(7) as pool:
        first = pool.submit(run_one, rows[0], sig)
        record(first.result())
        futures = [pool.submit(run_one, v, sig) for v in rows[1:]]
        for f in as_completed(futures):
            try:
                record(f.result())
            except Exception:
                traceback.print_exc()
    assert len(completed) == 200 and runtime_id() == sig


if __name__ == "__main__":
    main()
