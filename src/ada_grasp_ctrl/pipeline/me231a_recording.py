"""Capture actual MuJoCo states and actuator diagnostics without stepping a second simulation."""

import json
from pathlib import Path

import mujoco
import numpy as np


class Recording:
    """Store full physics history and publish the replay index only after the last frame."""

    def __init__(self, owner: object) -> None:
        self.owner = owner
        sim = owner.sim
        self.original = sim.robot.limits.copy()
        self.rows = []
        self.peak = np.zeros(len(self.original))
        self.first = None
        self.phase = ""
        self.slips = self.event_index = 0

    def start(self) -> None:
        e = self.owner
        mujoco.mj_saveModel(e.sim.model, str(e.root / "scene.mjb"), None)
        self.capture("pregrasp", e.sim.targets)

    def capture(self, phase: str, nominal: np.ndarray) -> None:
        e = self.owner
        s, trial = e.sim, e.trial
        d = s.data
        q, ctrl = d.qpos[s.qpos], d.ctrl[s.actuators]
        measured = np.maximum(self.original[:, 0] - q, q - self.original[:, 1])
        self.peak = np.maximum(self.peak, measured)
        active = s.robot.limits
        excess = np.maximum(active[:, 0] - q, q - active[:, 1])
        opt = np.full_like(ctrl, np.nan)
        candidate = opt.copy()
        info = {}
        target = np.nan
        if e.mpc_running and e.mpc_records:
            step = e.mpc_records[-1]
            if step.get("command") is not None:
                opt[trial.block] = step["command"]
            info = step["diagnostics"]
            raw = info.get("solver", {}).get("candidate_rad")
            if raw is not None:
                candidate[trial.block] = raw
            if phase == "release_1" and "grip_target" in info:
                target = info["grip_target"]
            elif phase == "squeeze" and trial.method == "coorgrasp":
                target = e.mpc_settings["target_normal_force"]
        if self.first is None and excess.max() > np.deg2rad(5):
            i = int(excess.argmax())
            self.first = dict(
                joint=s.robot.joint_names[i],
                index=i,
                time_s=d.time,
                phase=phase,
                original_rad=self.original[i].tolist(),
                active_rad=active[i].tolist(),
                nominal_rad=nominal[i],
                candidate_rad=float(candidate[i]) if np.isfinite(candidate[i]) else None,
                optimizer_rad=float(opt[i]) if np.isfinite(opt[i]) else None,
                applied_rad=ctrl[i],
                actual_rad=q[i],
                velocity_rad_s=d.qvel[s.qvel[i]],
                active_excess_deg=np.degrees(excess[i]),
                original_excess_deg=np.degrees(measured[i]),
            )
        self.slips += sum(event["kind"] == "slip" for event in trial.events[self.event_index :])
        self.event_index = len(trial.events)
        hand = sum((c["contact_frame"] @ c["contact_force"][:3])[2] for c in trial.last)
        self.rows.append(
            dict(
                time_s=d.time,
                phase=phase,
                qpos=d.qpos.copy(),
                qvel=d.qvel.copy(),
                nominal=nominal.copy(),
                optimizer=opt,
                candidate=candidate,
                command=ctrl,
                grip=trial.grip,
                grip_target=target,
                hand_fz=hand,
                table_fz=trial.table,
                slips=self.slips,
                support=trial.support,
                torque=d.qfrc_actuator[s.qvel],
                constraint_torque=d.qfrc_constraint[s.qvel],
            )
        )
        if e.mpc_settings.get("squeeze_strategy"):
            self.rows[-1]["actuator_force"] = d.actuator_force[s.actuators].copy()
            self.rows[-1]["object_xpos"] = d.xpos[trial.obj].copy()
        if "v4" in trial.meta:
            from .me231a_v4 import measurements

            self.rows[-1].update(measurements(trial))
        if "v6" in trial.meta:
            from .me231a_v6 import capture

            self.rows[-1].update(capture(trial, info if phase == "release_1" else {}))
        if e.mpc_settings.get("adaptive_placement"):
            solver = info.get("solver", {})
            self.rows[-1].update(
                grip_target=info.get(
                    "grip_target", info.get("fmin", info.get("desired_sum_force", info.get("desired", target)))
                ),
                slip_n=info.get("slip_n", 0.0),
                sliding=any(track.fired for track in trial.tracks),
                solver_status=solver.get("decision", "inactive"),
            )
        if e.plan.get("workflow") == "me231a_grasp" or e.mpc_settings.get("adaptive_placement"):
            contacts = sum(
                {s.body_labels[int(i)] for i in s.model.geom_bodyid[c.geom]} == {"object", "table"} for c in d.contact
            )
            self.rows[-1].update(
                table_contacts=contacts,
                hand_contacts=len(trial.last),
                object_force_n=d.xfrc_applied[trial.obj, :3].copy(),
            )
        if e.config.get("slow_descent"):
            slow = trial.slow
            label = phase
            if phase == "place" and slow and d.time - e.mpc_stage_began > slow.start + 1e-9:
                label = "slow_descent"
            if phase == "release_1":
                label = "alignment" if d.time - e.mpc_stage_began <= trial.options["align_s"] + 1e-9 else "unloading"
            points = [
                c.pos.tolist()
                for c in d.contact
                if {s.body_labels[int(i)] for i in s.model.geom_bodyid[c.geom]} == {"object", "table"}
            ]
            self.rows[-1].update(
                control_phase=label,
                extra_mm=5 * slow.travel if slow else 0.0,
                interrupted=slow.interruptions if slow else 0,
                support_ms=1000 * trial.support_time,
                table_points=json.dumps(points),
                paused=bool(slow and slow.paused and phase == "place"),
            )
        self.phase = phase

    def finish(self, root: Path) -> None:
        e = self.owner
        s, t = e.sim, e.trial
        if s.data.time > self.rows[-1]["time_s"]:
            self.capture(self.phase, self.rows[-1]["nominal"])
        frames = {k: np.asarray([r[k] for r in self.rows]) for k in self.rows[0]}
        if "v4" in t.meta:
            from .me231a_v4 import add_fk

            add_fk(t, frames)
        if e.plan.get("workflow") == "me231a_grasp":
            limits = np.array([g["force_nm"] for g in t.meta["gains"]])
            joints = np.array([g["joint_force_nm"] for g in t.meta["gains"]])
            cap = np.minimum(
                np.where(limits[:, 1] > 0, limits[:, 1], np.inf), np.where(joints[:, 1] > 0, joints[:, 1], np.inf)
            )
            frames["saturated"] = np.abs(frames["torque"][:, t.block][:, 6:]) >= cap - 1e-8
        np.savez_compressed(root / "replay.npz", **frames)
        limits = s.robot.limits
        cmd = frames["command"]
        excess = np.maximum(limits[:, 0] - cmd, cmd - limits[:, 1])
        outcome = e.result.get("error") or e.result["status"]
        if outcome == "completed" and np.any(np.isin(frames["phase"], ["lift", "hold"]) & (frames["grip"] == 0)):
            outcome = "grasp_lost"
        version = "v4 " + t.meta["v4"] if "v4" in t.meta else "v3" if e.config.get("me231a_v3") else "Original"
        if e.mpc_settings.get("adaptive_placement"):
            version = "Adaptive Placement · Round 1"
        if e.config.get("slow_descent"):
            version = "Adaptive Placement · Round 2 · Slow Descent"
        if e.plan.get("workflow") == "me231a_grasp":
            version = "v5 " + e.plan["fixture"]
        if "v6" in t.meta:
            version = "v6 " + t.meta["v6"]
        if "tilt_deg" in e.plan:
            version += f" · {e.plan['tilt_deg']:g}° descent"
            t.meta["tilt_deg"] = e.plan["tilt_deg"]
        meta = dict(
            schema_version=1,
            version=version,
            method=t.method,
            mass_g=round(1000 * t.mass),
            frames=len(self.rows),
            end_s=s.data.time,
            outcome=outcome,
            first_violation=self.first,
            urdf=str(s.robot.urdf_path),
            joint_names=list(s.robot.joint_names),
            qpos_indices=s.qpos.tolist(),
            qvel_indices=s.qvel.tolist(),
            original_rad=self.original.tolist(),
            active_rad=limits.tolist(),
            peak_original_deg=np.degrees(self.peak).tolist(),
            command_excess_deg=float(np.degrees(max(0, excess.max()))),
            extension_deg=e.config.get("pinky_deg", 0),
            experiment=t.meta,
            gravity=e.result["gravity_environment"],
        )
        tmp = root / "replay.tmp"
        tmp.write_text(json.dumps(meta, indent=2, allow_nan=False))
        tmp.replace(root / "replay.json")
