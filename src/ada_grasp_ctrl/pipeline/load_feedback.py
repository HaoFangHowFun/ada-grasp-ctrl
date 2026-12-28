"""Simulation-only material velocities, support sensing and local slip memory."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import mujoco
import numpy as np

from ada_grasp_ctrl.contact.force_display import FINGERS
from ada_grasp_ctrl.contact.mujoco_adapter import MuJoCoContactAdapter, simulation_body_sets
from ada_grasp_ctrl.experiments.simulated_object_cloud import body_pose
from ada_grasp_ctrl.robot_environment.model import side_slice

CARRY = ("lift", "hold", "reorient", "transport", "place", "settle")


@contextmanager
def scene_friction(model: mujoco.MjModel, sliding: float | None) -> Iterator[None]:
    """Scope the uniform simulation material to one execution, even on failure.

    MuJoCo combines geom friction before generating contacts. Explicit contact
    pairs bypass that combination, so both sources must agree before step1.
    """
    if sliding is None:
        yield
        return
    collision = (model.geom_contype | model.geom_conaffinity) != 0
    geoms = model.geom_friction[collision].copy()
    pairs = model.pair_friction.copy()
    try:
        model.geom_friction[collision] = [sliding, 0.02, 0.0001]
        model.pair_friction[:] = [sliding, sliding, 0.02, 0.0001, 0.0001]
        yield
    finally:
        model.geom_friction[collision] = geoms
        model.pair_friction[:] = pairs


@dataclass
class Track:
    key: int
    pair: tuple
    point: np.ndarray
    gamma: float = 1.2
    shear: float = 0.0
    before: float = 0.0
    duration: float = 0.0
    fired: bool = False
    until: float = 0.0
    retained: float = 0.0
    pending: list = field(default_factory=list)

    def update(self, speed: float, shear: float, dt: float, now: float) -> dict | None:
        """Debounce on physics time, preserving the last pre-onset measurement."""
        event = None
        if speed > 0.005:
            if not self.duration:
                self.before = self.shear
            self.duration += dt
            if not self.fired and self.duration >= 0.03 - 1e-10:
                self.fired = True
                event = dict(kind="slip", time_s=now, track=self.key, pre_shear=self.before, action_s=None)
                self.pending.append(event)
        else:
            self.fired = False
            self.duration = 0.0
        self.shear = shear
        return event

    def reference(self, now: float, apply: bool = False) -> float:
        if apply:
            for event in self.pending:
                self.gamma = min(2.0, self.gamma + 0.2)
                self.retained = event["pre_shear"]
                self.until = now + 0.5
                event.update(action_s=now, gamma=self.gamma)
            self.pending.clear()
        return max(self.shear, self.retained) if now < self.until else self.shear


def match(previous: list[Track], samples: list[tuple], radius: float = 0.003) -> dict:
    """Greedy one-to-one nearest neighbors on each geom pair in the hand link frame."""
    edges = sorted(
        (np.linalg.norm(t.point - point), i, j)
        for i, (pair, point) in enumerate(samples)
        for j, t in enumerate(previous)
        if pair == t.pair
    )
    assigned, used = {}, set()
    for distance, i, j in edges:
        if distance <= radius and i not in assigned and j not in used:
            assigned[i] = previous[j]
            used.add(j)
    return assigned


def material_velocity(model: object, data: object, body: int, point: np.ndarray) -> np.ndarray:
    velocity = np.empty(6)
    # mjOBJ_BODY uses the inertial frame, whose origin is xipos.
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
    return velocity[3:] + np.cross(velocity[:3], point - data.xipos[body])


def table_force(sim: object) -> float:
    """Upward world component exerted by the table on the object only."""
    total = 0.0
    for i, c in enumerate(sim.data.contact):
        a, b = (sim.body_labels[int(k)] for k in sim.model.geom_bodyid[c.geom])
        if {a, b} == {"object", "table"}:
            wrench = np.zeros(6)
            mujoco.mj_contactForce(sim.model, sim.data, i, wrench)
            total += float(c.frame.reshape(3, 3)[:, 2] @ wrench[:3]) * (1 if b == "object" else -1)
    return total


def extend_pinky(sim: object, degrees: int) -> dict:
    """Synchronize this replay's one verified hinge, actuator, planner and reduced MPC source."""
    name = "right_pinky_CMC"
    robot = sim.robot
    index = robot.joint_names.index(name)
    joint = sim.model.joint(name)
    actuator = sim.model.actuator(int(sim.actuators[index]))
    if (
        joint.type[0] != mujoco.mjtJoint.mjJNT_HINGE
        or actuator.trnid[0] != joint.id
        or actuator.name != name + "_position"
        or not actuator.ctrllimited[0]
        or actuator.gear[0] != 1
    ):
        raise ValueError("Unexpected right pinky CMC mapping")
    old = robot.limits[index].copy()
    active = old + np.deg2rad(degrees) * np.array([-1.0, 1.0])
    pin = robot.pin_q[index]
    robot.pin_model.lowerPositionLimit[pin], robot.pin_model.upperPositionLimit[pin] = active
    robot.limits[index] = active
    joint.range[:] = active
    actuator.ctrlrange[:] = active
    return dict(
        joint=name,
        index=index,
        original_rad=old.tolist(),
        active_rad=active.tolist(),
        extension_deg=degrees,
        actuator=actuator.name,
        ctrlrange=actuator.ctrlrange.tolist(),
        gain=actuator.gainprm[0],
        simulation_only=True,
    )


class Feedback:
    """Per-trial measurements shared by the controller and the experiment log."""

    def __init__(self, executor: object) -> None:
        self.sim = sim = executor.sim
        self.side = executor.plan["active_arms"][0]
        self.block = side_slice(self.side)
        self.method = executor.mpc_info["controller"]
        self.options = dict(
            support_n=0.2,
            support_s=0.03,
            align_s=0.5,
            ramp_s=1.0,
            release_n=1.0,
            timeout_s=2.0,
            z_limit_m=0.003,
            rp_limit_rad=0.06,
        )
        self.options.update(executor.config.get("load_feedback", {}))
        self.adapter = MuJoCoContactAdapter(sim.model, sim.data, **simulation_body_sets(sim, self.side))
        self.obj = sim.model.body("object").id
        self.normal = np.array(executor.plan.get("target", executor.plan)["table_plane_world"][:3])
        self.base = body_pose(sim)[:3, :3].T @ self.normal
        if executor.plan.get("me231a") and "core_mug_a3cd44" in executor.scene.config["object"]["name"]:
            self.base = np.array([0.0, 1.0, 0.0])
        self.memory = None
        self.tracks = []
        self.events = []
        self.serial = 0
        self.release_ready_since = None
        self.support_time = 0.0
        self.support = False
        self.grip = 0.0
        self.last = []
        self.table = 0.0
        self.first_support = None
        self.stream = None
        self.squeeze_stop = {}
        self.initial_grip = None
        self.vertical = bool(executor.plan.get("me231a"))
        self.mass = (
            float(executor.config.get("mass_kg", 0.4)) if self.vertical else float(sim.model.body_mass[self.obj])
        )
        self.mu_seen = set()
        self.scene_mu = executor.mpc_settings.get("physical_friction")
        self.meta = executor.result["experiment"] = dict(
            method=self.method,
            mass_kg=self.mass,
            settings=self.options,
            sensing="MuJoCo object/table contact forces and local material velocities",
            base_axis=self.base.tolist(),
        )

    def initialize(self, executor: object) -> None:
        sim = self.sim
        if self.vertical:
            model = sim.model
            if not np.isfinite(self.mass) or self.mass <= 0:
                raise ValueError("Object mass must be positive")
            if executor.config.get("v6_row"):
                from .me231a_v6 import configure

                configure(self, executor.config["v6_row"])
            elif executor.config.get("v4_row"):
                from .me231a_v4 import configure_trial

                configure_trial(self, executor.config["v4_row"])
            if executor.config.get("pinky_deg"):
                if self.side != "right":
                    raise ValueError("The diagnosed CMC joint is on the right hand")
                self.meta["range_test"] = extend_pinky(sim, executor.config["pinky_deg"])
            model.body_inertia[self.obj] *= self.mass / model.body_mass[self.obj]
            model.body_mass[self.obj] = self.mass
            mujoco.mj_setConst(model, mujoco.MjData(model))
            executor.scene.apply_forces()
            if executor.scene.gravity_mode == "object_only":
                executor.result["gravity_environment"]["object_force_world_n"] = [0.0, 0.0, -10 * self.mass]
            self.meta.update(inertia=model.body_inertia[self.obj].tolist(), com=model.body_ipos[self.obj].tolist())
        self.forward()
        self.stream = (executor.root / "measurements.jsonl").open("w")

    def contacts(self) -> None:
        """Only historical profiles need a hand/object override after contact generation."""
        if self.scene_mu is not None:
            return
        m, d = self.sim.model, self.sim.data
        changed = False
        for c in d.contact:
            a, b = m.geom_bodyid[c.geom]
            if (a == self.obj and b in self.adapter.hand_ids) or (b == self.obj and a in self.adapter.hand_ids):
                c.friction[:2] = 0.5
                changed = True
        if changed:
            mujoco.mj_makeConstraint(m, d)
            mujoco.mj_island(m, d)
            mujoco.mj_projectConstraint(m, d)
            mujoco.mj_fwdVelocity(m, d)

    def forward(self) -> None:
        m, d = self.sim.model, self.sim.data
        mujoco.mj_step1(m, d)
        self.contacts()
        mujoco.mj_fwdActuation(m, d)
        mujoco.mj_fwdAcceleration(m, d)
        mujoco.mj_fwdConstraint(m, d)

    def step(self, phase: str) -> None:
        """Use MuJoCo split stepping so unrelated contact pairs keep their model friction."""
        m, d = self.sim.model, self.sim.data
        mujoco.mj_step1(m, d)
        self.contacts()
        mujoco.mj_step2(m, d)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise RuntimeError("MuJoCo produced nonfinite state")
        self.sample(phase, m.opt.timestep)
        if self.memory is not None and phase in ("lift", "hold"):
            self.memory.sample(float(d.time), self.tracks, self.hand_load())

    def sample(self, phase: str, dt: float) -> None:
        sim = self.sim
        m, d = sim.model, sim.data
        now = float(d.time)
        self.table = table_force(sim)
        self.support_time = self.support_time + dt if self.table > self.options["support_n"] else 0.0
        self.support = self.support_time >= self.options["support_s"] - 1e-10
        if phase == "place" and "v6" in self.options and "first_contact_s" not in self.meta:
            if any({sim.body_labels[int(i)] for i in m.geom_bodyid[c.geom]} == {"object", "table"} for c in d.contact):
                self.meta["first_contact_s"] = now
        if phase == "place" and self.table > self.options["support_n"] and self.first_support is None:
            self.first_support = dict(time_s=now, angle_deg=self.angle())
            self.meta["first_support"] = self.first_support
        contacts = [c for c in self.adapter.observe().contacts if c["normal_force"] > 1e-6]
        self.grip = sum(c["normal_force"] for c in contacts)
        # A brief loss of support or re-grasp between gate checks breaks continuity.
        if phase == "release_1" and self.options.get("dwell_s") and not self.release_ready():
            self.release_ready_since = None
        keys = [(tuple(sorted(c["geom_ids"])), c["contact_pos_local"].ravel()) for c in contacts]
        assigned = match(self.tracks, keys)
        tracks = []
        for i, c in enumerate(contacts):
            pair, pt = keys[i]
            track = assigned.get(i)
            if track is None:
                self.serial += 1
                track = Track(self.serial, pair, pt)
                self.events.append(dict(kind="new_contact", time_s=now, track=track.key, pair=pair))
            track.point = pt
            tracks.append(track)
            self.mu_seen.update(map(float, d.contact[c["contact_id"]].friction[:2]))
            if self.mu_seen != {self.scene_mu if self.scene_mu is not None else 0.5}:
                raise ValueError("Unexpected hand-object sliding friction")
            p = c["contact_pos"]
            v = material_velocity(m, d, m.body(c["body1_name"]).id, p) - material_velocity(m, d, self.obj, p)
            speed = float(np.linalg.norm(c["contact_frame"][:, 1:].T @ v))
            shear = float(np.linalg.norm(c["contact_force"][1:3]))
            if phase in CARRY and dt:
                event = track.update(speed, shear, dt, now)
                if event:
                    self.events.append(event)
            else:
                track.shear = shear
            c.update(speed=speed, track=track)
        kept = {t.key for t in tracks}
        for t in self.tracks:
            if t.key not in kept:
                self.events.append(dict(kind="lost_contact", track=t.key, time_s=now, pending=len(t.pending)))
        self.tracks = tracks
        self.last = contacts

    def angle(self) -> float:
        return float(np.rad2deg(np.arccos(np.clip(self.normal @ body_pose(self.sim)[:3, :3] @ self.base, -1, 1))))

    def record(self, executor: object, nominal: np.ndarray, wrist: np.ndarray) -> None:
        now = float(self.sim.data.time)
        pose = body_pose(self.sim)
        loads = dict.fromkeys((*FINGERS, "palm"), 0.0)
        contacts = []
        hand = 0.0
        for c in self.last:
            name = c["body1_name"].split("_")[1]
            finger = name if name in FINGERS else "palm"
            loads[finger] += c["normal_force"]
            world = c["contact_frame"] @ c["contact_force"][:3]
            hand += world[2]
            t = c["track"]
            contacts.append(
                dict(
                    id=t.key,
                    link=c["body1_name"],
                    normal=c["normal_force"],
                    shear=t.shear,
                    speed=c["speed"],
                    gamma=t.gamma,
                    tref=t.reference(now),
                    world=world.tolist(),
                    point=c["contact_pos"].tolist(),
                )
            )
        palm = self.sim.data.body(self.side + "_hand_C_MC")
        transform = np.eye(4)
        transform[:3, :3] = palm.xmat.reshape(3, 3)
        transform[:3, 3] = palm.xpos
        row = dict(
            time_s=now,
            phase=executor.latest["phase"],
            method=self.method,
            mass_kg=self.mass,
            hand_fz=hand,
            table_fz=self.table,
            grip=self.grip,
            fingers=loads,
            contacts=contacts,
            height=pose[2, 3],
            lift=executor.latest["lift_height_m"],
            angle_deg=self.angle(),
            wrist=wrist.tolist(),
            nominal_wrist=self.sim.robot.fk(nominal, self.side).tolist(),
            relative=np.linalg.solve(transform, pose).tolist(),
            command=self.sim.targets[self.block].tolist(),
            nominal=nominal[self.block].tolist(),
            supported=self.support,
        )
        self.stream.write(json.dumps(row, allow_nan=False) + "\n")

    def close(self, root: object) -> None:
        if self.stream is not None:
            self.stream.close()
        self.meta["sliding_friction"] = sorted(self.mu_seen)
        (root / "events.json").write_text(json.dumps(self.events, indent=2))

    def unloading_cost(self, elapsed: float) -> dict:
        """Latch measured grip once at the first solve after alignment, independently of SLSQP."""
        opts = self.options
        if "grip_weight" not in opts:
            return {}
        if elapsed < opts["align_s"] - 1e-9 and not ("v6" in opts and self.meta["active_hold"]):
            return {}
        if self.initial_grip is None:
            self.initial_grip = self.grip
            self.meta.update(grip_latch_n=self.grip, grip_latch_elapsed_s=elapsed)
        a = float(np.clip((elapsed - opts["align_s"]) / opts["ramp_s"], 0, 1))
        return dict(
            grip_target=(1 - a) * self.initial_grip,
            grip_weight=opts["grip_weight"],
            finger_factor=1 - a + a * opts["finger_end_factor"],
        )

    def hand_load(self) -> float:
        """Measured world Z component, independent of configured mass."""
        return float(sum((c["contact_frame"] @ c["contact_force"][:3])[2] for c in self.last))

    def control(self, executor: object, now: float, phase: str) -> dict:
        """Build references from the same plan clock and latest applied endpoint."""
        from ada_grasp_ctrl.dual_mpc.load_adaptive import solve
        from .simulation_plan import reference

        episode = executor.mpc
        now_q = self.sim.targets[self.block]
        elapsed = now - executor.mpc_stage_began
        stage = executor.mpc_stage
        current = reference(executor.plan, stage, elapsed)[self.block]
        ref = reference(executor.plan, stage, elapsed + 0.1)[self.block]
        floor = executor.mpc_settings["target_normal_force"]
        options = self.options
        contacts = self.last
        mins = np.zeros(len(contacts))
        native = getattr(episode, "native", None)
        if native and phase == "squeeze":
            path = episode.runner.path_squeeze
            ref = path[min(len(path) - 1, episode.index - len(episode.runner.path_approach))].copy()
        elif phase == "squeeze":
            path = episode.runner.path_squeeze
            alpha = min(1, (episode.index - len(episode.runner.path_approach) + 1) / len(path))
            grasp = episode.runner.path_approach[-1]
            ref = path[min(len(path) - 1, episode.index - len(episode.runner.path_approach))].copy()
            # Close free fingers along the original reference until they make contact.
            for c in contacts:
                digit = c["body1_name"].split("_")[1]
                self.squeeze_stop.setdefault(digit, alpha)
            for j, name in enumerate(episode.names[6:], 6):
                fraction = min(1.0, self.squeeze_stop.get(name.split("_")[1], 1.0) / alpha + 0.1)
                ref[j] = grasp[j] + fraction * (ref[j] - grasp[j])
            search = getattr(episode, "search", None)
            if search is not None and search.strategy == "C":
                ref = search.ref.copy()
            floor = floor if contacts else 0.0
        elif phase == "release_1":
            if "v6" in options:
                from .me231a_v6 import schedule

                elapsed = now - self.meta["support_s"]
                alpha, options = schedule(self, elapsed)
            else:
                alpha = np.clip((elapsed + 0.1 - options["align_s"]) / options["ramp_s"], 0, 1)
            ref = self.frozen.copy()
            ref[6:] = (1 - alpha) * executor.mpc_held + alpha * np.asarray(executor.plan["release_grasp_fingers"])
            floor *= 1 - alpha
        else:
            if not contacts:
                raise ValueError("drop: no loaded hand contacts")
            ref[6:] = executor.mpc_held
            if native:
                if self.memory is None:
                    self.memory = native.memory
                    for track in self.tracks:
                        track.fired = False
                        track.pending.clear()
                        track.duration = 0.0
                load = self.memory.decision(now, self.tracks, self.hand_load())
                floor = load["base"] + load["slip_n"]
            else:
                for i, t in enumerate(self.tracks):
                    mins[i] = t.reference(now, True) * t.gamma / 0.5
        previous = now_q - episode.previous_command if episode.previous_command is not None else np.zeros_like(now_q)
        episode.previous_command = now_q.copy()
        if "v4" in self.meta and "mpc_kp" not in self.meta:
            from .me231a_v4 import verify_controller

            verify_controller(self, episode)
        if native:
            command, details = native.solve(
                episode,
                now_q,
                self.sim.configuration()[self.block],
                contacts,
                self.sim.data.xipos[self.obj].copy(),
                ref,
                current,
                phase,
                floor,
                options,
            )
            if phase != "squeeze":
                details.update(load, hand_fz=self.hand_load())
        else:
            command, details = solve(
                episode.runner.grasp_ctrl,
                now_q,
                self.sim.configuration()[self.block],
                contacts,
                self.sim.data.xipos[self.obj].copy(),
                ref,
                current,
                previous,
                phase,
                floor,
                mins,
                options,
                executor.mpc_settings["lock_rp"] or options.get("v6") == "L",
                **(self.unloading_cost(elapsed) if phase == "release_1" else {}),
            )
        if "v6" in options and phase == "release_1":
            details.update(
                elapsed_s=elapsed,
                alpha=alpha,
                weights=options["v4"],
                predicted_grip=float(np.sum(details["predicted"][::3])),
            )
        if "audit" in details:
            from .me231a_v4 import moments

            details["audit"]["physical"] = moments(self, True)
        episode.index += 1
        details.update(
            time_s=now,
            current_sum_force=self.grip,
            gamma=[t.gamma for t in self.tracks],
            shear=[t.shear for t in self.tracks],
            cap_hits=[t.key for t in self.tracks if t.gamma >= 2 - 1e-9],
        )
        return dict(
            command=command.tolist(), complete=False, grasp_complete=episode.grasp_complete, diagnostics=details
        )

    def release_ready(self) -> bool:
        if "v6" in self.options:
            return self.support and self.grip < self.options["release_n"]
        return self.support and self.grip <= self.options["release_n"]

    def release_done(self, elapsed: float) -> bool:
        ramp = self.options["align_s"] + self.options["ramp_s"]
        if "v6" in self.options and elapsed >= 1.5 - 1e-9 and self.support and self.grip <= 1.0:
            self.meta.setdefault("legacy_gate_elapsed_s", elapsed)
        if elapsed >= ramp - 1e-9 and self.release_ready():
            dwell = self.options.get("dwell_s", 0.0)
            if not dwell:
                return True
            if self.release_ready_since is None:
                self.release_ready_since = elapsed
            if elapsed - self.release_ready_since >= dwell - 1e-9:
                self.meta["release_ready_elapsed_s"] = self.release_ready_since
                return True
        else:
            self.release_ready_since = None
        if elapsed >= ramp + self.options["timeout_s"] - 1e-9:
            self.meta["residual_grip"] = self.grip
            raise TimeoutError(f"unloading_timeout: grip={self.grip:.3f} N, support={self.support}")
        return False
