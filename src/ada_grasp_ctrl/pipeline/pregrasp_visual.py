"""Independent translucent goal meshes; never writes display or physics state."""

import xml.etree.ElementTree as ET

import mujoco
import trimesh

from .simulation_visuals import visual_transform


class PregraspVisual:
    """Update goal geometry only at a revision/candidate/branch endpoint change."""

    def __init__(self, server: object, display: object) -> None:
        self.model, self.robot = display.model, display.robot
        self.data = mujoco.MjData(self.model)
        self.qpos = display.qpos
        self.frames, self.meshes, self.hands = {}, {}, set()
        self.key, self.active, self.failed = None, [], None
        self.show_hand = server.gui.add_checkbox("Show Pregrasp Hand", initial_value=True)
        self.show_arm = server.gui.add_checkbox("Show Pregrasp Arm", initial_value=False)
        self.show_hand.on_update(lambda _: self.visibility())
        self.show_arm.on_update(lambda _: self.visibility())
        for link in ET.parse(self.robot.urdf_path).getroot().findall("link"):
            name = link.get("name")
            if not name.startswith(("left_", "right_")):
                continue
            body = self.model.body(name).id
            pieces = []
            for visual in link.findall("visual"):
                mesh = visual.find("geometry/mesh")
                if mesh is None:
                    continue
                part = trimesh.load(self.robot.directory / mesh.get("filename"), process=False)
                part.apply_transform(visual_transform(visual))
                pieces.append(part)
            if not pieces:
                continue
            combined = trimesh.util.concatenate(pieces)
            frame = server.scene.add_frame(f"/pregrasp_goal/{name}", show_axes=False, visible=False)
            handle = server.scene.add_mesh_simple(
                f"/pregrasp_goal/{name}/mesh",
                vertices=combined.vertices,
                faces=combined.faces,
                color=(40, 220, 80),
                opacity=0.35,
            )
            self.frames[name], self.meshes[name] = frame, handle
            if body in display.hand_body_ids:
                self.hands.add(name)

    def clear(self) -> None:
        """Hide stale goals on cancel, reset or candidate changes."""
        self.key, self.active, self.failed = None, [], None
        self.visibility()

    def visibility(self) -> None:
        """Toggle goal hands and complete goal arms without moving the actual robot."""
        for name, frame in self.frames.items():
            frame.visible = bool(
                name in self.failed
                if self.failed is not None
                else name.split("_")[0] in self.active
                and (self.show_arm.value or (self.show_hand.value and name in self.hands))
            )

    def update(self, revision: int, snapshot: dict) -> None:
        """Consume only the owning UI's revision-checked immutable snapshot."""
        q = snapshot.get("pregrasp_goal_q56")
        if q is None:
            self.clear()
            return
        key = (revision, snapshot.get("candidate_id"), snapshot.get("seed_index"), tuple(q))
        if key == self.key:
            return
        self.key, self.active, self.failed = key, snapshot["active_arms"], None
        self.pose(q, (40, 220, 80))
        self.visibility()

    def pose(self, q: object, color: tuple) -> None:
        """Run FK in private MjData and publish mesh transforms only."""
        self.data.qpos[self.qpos] = q
        mujoco.mj_forward(self.model, self.data)
        for name, frame in self.frames.items():
            frame.position = self.data.body(name).xpos.copy()
            frame.wxyz = self.data.body(name).xquat.copy()
            self.meshes[name].color = color

    def failure(self, evidence: dict) -> None:
        """Highlight rejected links at the preserved measured failure frame."""
        key = ("failure", evidence["time_s"])
        if self.key == key:
            return
        self.key = key
        self.failed = {b for r in evidence["rejected_contacts"] for b in r.get("bodies", [])}
        self.pose(evidence["q56"], (255, 30, 30))
        self.visibility()
