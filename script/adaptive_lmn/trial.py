"""One fresh isolated v5 experiment, retaining the original executor and native validation."""

import os
import sys
import time
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mujoco as mj
from ada_grasp_ctrl.pipeline import load_feedback as lf
from ada_grasp_ctrl.pipeline.me231a_recording import Recording
from ada_grasp_ctrl.dual_mpc import grasp_controller as gc, load_adaptive as la
from ada_grasp_ctrl.dual_mpc.policy import _CoordinatedWrenchPolicy, StepControl
from adaptive_contact_trial import TrialExecutor, v5
from adaptive_contact_sweep import sha, read
from timing import STEP, schedule
from legacy import digit, OLD, DIGITS
from control import problem, parts, Memory, Recontact, WEIGHTS
from ada_grasp_ctrl.pipeline.mpc_episode import required_contact_fingers
from formula import State, world_z, convert


def run(out: Path, pose: str, mass: int, group: str) -> None:
    assert group in list("LMN") and mj.__version__ == "3.6.0"
    dest = out / "runs" / group / "P" / pose / str(mass) / "A"
    src = OLD / "runs/P" / pose / str(mass) / "A"
    frozen = read(OLD / "manifest.json")
    assert all(sha(Path(k)) == v for k, v in frozen["files"].items())
    plan = OLD / "plans/P" / f"mug_{pose}.json"
    dest.mkdir(parents=True, exist_ok=False)
    np.random.seed(0)
    capture0, control0, solve0, minimize0, collect0 = (
        Recording.capture,
        lf.Feedback.control,
        la.solve,
        gc.minimize,
        gc.GraspController._solve_control_problem,
    )
    from probe import Probe

    physics, decisions = Probe(), Probe()
    step0 = lf.Feedback.step

    def step(self, phase):
        physics.begin(self.sim.data)
        return step0(self, phase)

    states = []
    points = []
    offsets = [0]
    wrists = []
    com = []
    state = State()
    mem = Memory(STEP[group])
    search = None
    seen = {}

    def loaded(pts):
        return {DIGITS[digit(c["body1_name"])] for c in pts if c["contact_force"][0] > 1e-6}

    ramp = True
    joint = True
    extra = {}
    current_phase = "grasp"
    active = None
    opt_result = None
    policy0 = _CoordinatedWrenchPolicy.control

    def balance(ctrl, pts, index, obs):
        policy = active.mpc.controller.policy
        runner = active.mpc.runner
        ctrl.contact_establishment_only = False
        matrix = ctrl.compute_grasp_matrix(pts)
        start = len(ctrl.r_data["solver_diagnostics"])
        metric, _ = ctrl.check_wrench_balance(matrix, b_print_opt_details=False)
        checks = ctrl.r_data["solver_diagnostics"][start:]
        cfg = policy.control_config
        info = state.ramp(
            index,
            len(runner.qpos_path),
            len(runner.path_squeeze),
            metric,
            obs,
            bool(pts),
            cfg.stage2_after_full_path,
            cfg.free_stage_switch,
        )
        policy.stage, policy.desired_sum_force = state.stage, state.desired
        extra.update(info, balance_ok=checks[-1]["accepted"] if checks else None)
        return matrix

    class Executor(TrialExecutor):
        def begin_mpc(self) -> None:
            # The verified schedule iterator already holds these stage objects.
            # Update timing in place on the executor's private copy before Lift.
            runtime = schedule(self.plan, group)
            for original, updated in zip(self.plan["schedule"]["stages"][-2:], runtime["schedule"]["stages"][-2:]):
                original.update(updated)
            (dest / "runtime_schedule.json").write_text(json.dumps(self.plan["schedule"], indent=2))
            super().begin_mpc()

        def mpc_solve(self):
            nonlocal active, current_phase, extra
            active = self
            current_phase = self.mpc_stage["phase"]
            extra = {}
            super().mpc_solve()
            if current_phase == "squeeze" and self.mpc.grasp_complete:
                for name in self.mpc.info["native_completion"]["contacting_fingers"]:
                    seen[name.split("_")[1]] = float(self.sim.data.time)

    def approach(self, runner, step):
        if not ramp:
            return policy0(self, runner, step)
        ctrl = runner.grasp_ctrl
        pts = step.contacts
        for c in pts:
            c["track"] = lf.Track(-1, (), np.zeros(3))
        command, d = solve(
            ctrl,
            step.current_qpos_a,
            step.current_qpos_f,
            pts,
            active.sim.data.xipos[active.trial.obj].copy(),
            step.target_qpos_f,
            step.current_qpos_a,
            self.last_delta_qpos_a,
            "squeeze",
            0.0,
            np.zeros(len(pts)),
            active.trial.options,
            False,
        )
        self.last_delta_qpos_a = command - step.current_qpos_a
        d.update(stage=self.stage, balance_metric=extra["metric"], desired_sum_force=self.desired_sum_force)
        return StepControl(command, diagnostics=d)

    def control(self, executor, now, phase):
        decisions.begin(self.sim.data)
        decisions.capture(self)
        if phase in ("lift", "hold"):
            if mem.last is None:
                for t in self.tracks:
                    t.fired = False
                    t.pending.clear()
                    t.duration = 0.0
            fz = sum((c["contact_frame"] @ c["contact_force"][:3])[2] for c in self.last)
            extra.update(mem.decision(now, self.tracks, float(fz)))
        return control0(self, executor, now, phase)

    def solve(*args, **kw):
        ctrl, qd, q, pts, center, ref, current, prev, phase, floor, mins, opts, lock = args
        assert not kw and ctrl.mu == 0.5
        nonlocal search
        now = float(active.sim.data.time)
        if current_phase == "squeeze":
            seen.update({k: now for k in loaded(pts)})
        if states:
            extra["native_previous"] = prev.copy()
            prev = qd - states[-1]["qd"]
        ep = active.mpc
        required = {k.split("_")[1] for k in required_contact_fingers(ep.completion_mode, ep.side)}
        extra.update(required=sorted(required), loaded=sorted(loaded(pts)), ever=sorted(seen))

        if phase == "squeeze" and ramp:
            obs = sum(float(c["contact_force"][0]) for c in pts)
            matrix = balance(ctrl, pts, active.mpc.index, obs)
            floor = state.desired if pts else 0.0
            if state.stage == 1:
                start = time.perf_counter()
                res = ctrl.ctrl_opt(
                    stage=1,
                    dt=0.1,
                    curr_q_a=qd,
                    curr_q_f=q,
                    target_q_f=ref,
                    desired_sum_force=state.desired,
                    last_dq_a=prev,
                    ho_contacts=pts,
                    grasp_matrix=matrix,
                    b_use_arm_motion=True,
                    b_print_opt_details=False,
                )
                return res["q_a"], dict(
                    phase=current_phase,
                    stage=1,
                    nominal_reference=ref,
                    solver=ctrl.r_data["solver_diagnostics"][-1],
                    t_ctrl_opt=time.perf_counter() - start,
                    desired_sum_force=state.desired,
                )
        elif phase != "squeeze":
            mins = np.zeros(len(pts))
            floor = extra["base"] + extra["slip_n"]
            extra.update(mode="Soft", stage=3, wf=WEIGHTS[group])
            s = active.sim
            m = s.model
            block = active.trial.block
            if search is None:
                assert tuple(s.robot.joint_names[block]) == tuple(ep.names)
                groups = {
                    k: np.array([i for i, n in enumerate(ep.names) if i >= 6 and n.split("_")[1] == k], dtype=int)
                    for k in DIGITS[:5]
                }
                assert sorted(np.concatenate(list(groups.values()))) == list(range(6, 28))
                np.testing.assert_array_equal(ref[6:], active.mpc_held)
                search = Recontact(
                    required,
                    groups,
                    ep.runner.path_approach[-1],
                    ep.runner.path_squeeze[-1],
                    ref,
                    active.mpc_settings.get("squeeze_reference_ratio"),
                    s.robot.limits[block],
                    group == "K",
                )
                search.seen = seen.copy()
            act = s.actuators[block]
            joints = m.actuator_trnid[act, 0]
            caps = np.minimum(
                np.where(m.actuator_forcelimited[act], m.actuator_forcerange[act, 1], np.inf),
                np.where(m.jnt_actfrclimited[joints], m.jnt_actfrcrange[joints, 1], np.inf),
            )
            proposed, rows = search.update(now, loaded(pts), q, s.data.qfrc_actuator[s.qvel[block]], caps)
            np.testing.assert_array_equal(ref[6:], search.h[6:])
            if group == "K":
                ref[6:] = proposed[6:]
            extra["digits"] = rows
            extra["held"] = search.h[6:]
        command, d = solve0(ctrl, qd, q, pts, center, ref, current, prev, phase, floor, mins, opts, lock)
        z = states[-1]
        d.update(
            phase=current_phase,
            model_estimate=d["predicted"],
            predicted=z["prediction"] if z["accepted"] else None,
            predicted_wrench=z["G"] @ z["prediction"] if z["accepted"] else None,
            **extra,
        )
        return command, d

    def native(*args, **kw):
        nonlocal opt_result
        opt_result = minimize0(*args, **kw)
        return opt_result

    def collect(self, **kw):
        ctx = sys._getframe(1).f_locals
        original = kw["solver_name"] != "load_adaptive"
        if original:
            model = ctx["context"]
            qd = ctx["current_qpos_a"]
            ref = ctx["target_qpos_f"]
            z = dict(
                qd=qd.copy(),
                q=ctx["current_qpos_f"].copy(),
                ref=ref.copy(),
                previous=ctx["last_delta_qpos_a"].copy(),
                f=model.contact_forces,
                B=model.stiffness_jacobian,
                b=np.zeros_like(qd),
                minimum=np.zeros(model.num_contacts),
                floor=state.desired if ramp and model.num_contacts else 0.0,
                constraints=ctx["problem"].constraint_names,
                native_bounds=kw["bounds"],
                phase=current_phase,
            )
            if current_phase == "squeeze":
                fixed = qd[:6] - ref[:6]
                kw["constraints"].append(dict(type="eq", fun=lambda x: x[:6] + fixed, jac=lambda x: np.eye(6, len(x))))
            if not ramp:
                extra.update(mode=None, stage=1)
        else:
            model = ctx["model"]
            z = {
                k: np.copy(ctx[k])
                for k in (
                    "qd q com ref current previous floor minimum B f b J G W Q error R "
                    "lower upper lo hi phase rot C D limits"
                ).split()
                if k in ctx
            }
            convert(z, legacy=group in "AB")
        pts = ctx["contacts"]
        tracks = [c.get("track") for c in pts]
        par = self._require_parameters().command_solver
        z.update(
            contact_jac=model.contact_jacobian.copy(),
            sim_s=float(active.sim.data.time),
            mu=self.mu,
            ftol=par.ftol,
            maxiter=par.maxiter,
            seed=kw["initial_variables"].copy(),
            track=[t.key if t else -1 for t in tracks],
            link=[c["body1_name"] for c in pts],
            finger=[digit(c["body1_name"]) for c in pts],
            point=[c["contact_pos"] for c in pts],
            frame=np.array([c["contact_frame"] for c in pts]).reshape(-1, 3, 3),
            jn=model.contact_jacobian[::3, 6:].copy(),
            joint_weight=0.01 if group != "A" and not original else 0.0,
            stage=extra["stage"],
            mode=extra["mode"] or "",
            native=original,
            phase=current_phase,
        )
        for k in ("shear", "gamma", "retained", "until", "duration", "fired", "pair"):
            z[k] = [getattr(t, k) if t else 0 for t in tracks]
        if joint and not original:
            kw = problem(z, group)
            z["seed"] = kw["initial_variables"].copy()
        start = time.perf_counter()
        sol = collect0(self, **kw)
        elapsed = 1000 * (time.perf_counter() - start)
        diag = self.r_data["solver_diagnostics"][-1]
        cand = opt_result.x.copy()
        pred = sol["cf"] if original or joint else z["f"] + z["B"] @ (sol["dq_a"] - z["b"])
        z.update(
            candidate=cand,
            delta=sol["dq_a"].copy(),
            cmd=sol["q_a"].copy(),
            accepted=diag["accepted"],
            prediction=pred.copy() if diag["accepted"] else np.empty(0),
            solver=diag,
            elapsed=elapsed,
            meta=extra.copy(),
            candidate_slacks=np.concatenate([c["fun"](cand) for c in kw["constraints"]]),
            candidate_gradient=kw["jacobian"](cand),
        )
        if search is not None:
            search.commit(diag["accepted"], z["delta"])
        if not original:
            costs = parts(z, cand)
            total = kw["objective"](cand)
            np.testing.assert_allclose(sum(costs.values()), total, rtol=1e-8, atol=1e-8)
            z["meta"].update(
                costs=costs,
                total=total,
                mask=np.flatnonzero(z["velocity_mask"]).tolist(),
                equality_count=sum(c["type"] == "eq" for c in kw["constraints"]),
                active_ineq=sum(int(np.sum(c["fun"](cand) <= 1e-5)) for c in kw["constraints"] if c["type"] == "ineq"),
            )
        states.append(z)
        return sol

    def capture(self: object, phase: str, nominal: np.ndarray) -> None:
        capture0(self, phase, nominal)
        t = self.owner.trial
        d, m = t.sim.data, t.sim.model
        physics.capture(t)
        if phase in ("lift", "hold") and mem.last is not None:
            mem.sample(float(d.time), t.tracks, self.rows[-1]["hand_fz"])
        wrist = d.body("right_hand_flange")
        wrists.append(np.r_[wrist.xpos, wrist.xquat])
        com.append(d.xipos[t.obj].copy())
        for c in t.last:
            i = c["contact_id"]
            raw = d.contact[i]
            side = 1 if m.geom_bodyid[raw.geom[1]] == t.obj else -1
            basis = raw.frame.reshape(3, 3) * side
            wrench = np.empty(6)
            mj.mj_contactForce(m, d, i, wrench)
            force = wrench[:3] @ basis
            torque = wrench[3:] @ basis + np.cross(raw.pos - com[-1], force)
            track = c["track"]
            points.append(
                np.r_[
                    track.key,
                    digit(c["body1_name"]),
                    raw.pos,
                    basis[0],
                    wrench[0],
                    force,
                    torque,
                    track.fired,
                    c["speed"],
                    i,
                    raw.geom,
                    side,
                    wrench,
                    raw.frame,
                ]
            )
        offsets.append(len(points))

    with (
        patch.object(v5, "SimulationExecutor", Executor),
        patch.object(lf.Feedback, "step", step),
        patch.object(Recording, "capture", capture),
        patch.object(lf.Feedback, "control", control),
        patch.object(la, "solve", solve),
        patch.object(gc, "minimize", native),
        patch.object(gc.GraspController, "_solve_control_problem", collect),
        patch.object(_CoordinatedWrenchPolicy, "control", approach),
    ):
        try:
            v5.trial(plan, frozen["plans"][pose]["P"], dest, "load_adaptive", mass)
        finally:
            physics.save(dest / "native.npz")
            decisions.save(dest / "decisions.npz")
    (dest / "memory.json").write_text(json.dumps(v5.jsonable(mem.events), indent=2))
    case = read(dest / "case.json")
    print(case["status"], case.get("error"), len(states), flush=True)
    assert case["reset"] == read(src / "case.json")["reset"]
    md = read(dest / "model.json")
    np.testing.assert_array_equal(md["mapping"], np.eye(28))
    assert md["names_mpc"] == md["names"][28:]
    with np.load(dest / "replay.npz") as y:
        phase = y["phase"]
        command = y["command"]
        times = y["time_s"]
        assert len(offsets) == len(phase) + 1 and active.sim.model.opt.disableflags & mj.mjtDisableBit.mjDSBL_GRAVITY
        assert np.isclose(active.sim.model.opt.timestep, 0.004)
        p = np.asarray(points).reshape(-1, 36)
        ids = np.repeat(np.arange(len(phase)), np.diff(offsets))
        for field, col in (("normal_n", 8), ("vertical_n", 11)):
            actual = np.zeros((len(phase), 6))
            np.add.at(actual, (ids, p[:, 1].astype(int)), p[:, col])
            np.testing.assert_allclose(actual, y[field], atol=1e-10)
    np.savez_compressed(dest / "contacts.npz", offsets=offsets, points=p, com=com, wrist=wrists)
    ep = read(dest / "mpc_episode.json")
    ticks = [s["diagnostics"] for s in ep["steps"] if s.get("command") is not None]
    assert len(states) == len(ticks) > 0 and any(z["phase"] == "squeeze" for z in states)
    (dest / "matrices").mkdir()
    with (dest / "ticks.jsonl").open("w") as stream:
        for i, (z, t) in enumerate(zip(states, ticks)):
            u = np.array(t["bounded_command"]) - z["qd"]
            diag = z.pop("solver")
            meta = z.pop("meta")
            if not z["accepted"]:
                np.testing.assert_allclose(u, 0, atol=1e-8)
            same = bool(np.allclose(u, z["delta"], rtol=0, atol=1e-12))
            valid = z["accepted"] and same and len(z["f"]) > 0
            f = z["f"]
            model = f + z["B"] @ (u - z["b"])
            pred = z["prediction"] if valid else None
            target = float(z["floor"]) if z["mode"] else None
            rec = dict(
                meta,
                tick_id=i,
                time_s=z["sim_s"],
                phase=z["phase"],
                solver=diag,
                solve_ms=z["elapsed"],
                stage=z["stage"],
                mode=z["mode"] or None,
                target=target,
                predicted_n=float(pred[::3].sum()) if valid else None,
                source=("native" if z["native"] else "joint" if joint else "eliminated") if valid else "NA",
                predicted=pred,
                model_estimate=model,
                measured=f,
                fz=world_z(z["frame"], f),
                finger=z["finger"],
                tracks=z["track"],
                gamma=z["gamma"],
                shear=z["shear"],
                minimum_n=z["minimum"],
                floor_n=None if z["mode"] == "Soft" else target,
                applied=u,
                cmd=t["bounded_command"],
                clipped=not same,
                control_index=t["control_index"],
                balance_metric=meta.get("metric", t.get("balance_metric")),
                balance_checks=[d for d in t.get("solver_outcomes", []) if d["solver"] == "wrench_balance"],
            )
            stream.write(json.dumps(v5.jsonable(rec), allow_nan=False) + "\n")
            np.savez_compressed(dest / "matrices" / f"{i:03}.npz", **z, applied=u, model_estimate=model)
            j = round((z["sim_s"] - times[0]) * 250)
            k = min(25, len(times) - 1 - j)
            np.testing.assert_allclose(
                command[j + 1 : j + 1 + k, 28:], z["qd"] + np.arange(1, k + 1)[:, None] * u / 25, rtol=0, atol=1e-12
            )
    info = dict(
        run_id=f"{out.name}/{pose}/{mass}/{group}",
        pose=pose,
        mass=mass,
        group=group,
        frames=len(phase),
        reset=case["reset"],
        ticks=len(ticks),
        status=case["status"],
        error=case.get("error"),
        rejected=sum(not z["accepted"] for z in states),
    )
    assert not info["error"] or info["error"].startswith(
        ("MPC completed", "live_collision", "live_joint_limit", "drop:", "missing_grasp", "squeeze_timeout")
    ), info
    pending = dest / "ready.tmp"
    pending.write_text(json.dumps(info, indent=2))
    pending.replace(dest / "ready.json")
    print(info, flush=True)
    if info["rejected"]:
        raise SystemExit(1)


if __name__ == "__main__":
    run(Path(os.environ["LMN_ROOT"]), sys.argv[1], int(sys.argv[2]), sys.argv[3])
