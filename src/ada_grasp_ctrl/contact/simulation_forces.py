"""Live simulation-only per-contact forces, independent of controller activation."""

from dataclasses import dataclass
from html import escape
from math import fsum

import mujoco
import numpy as np

from ada_grasp_ctrl.utils.hand_util import canonicalize_contact_frame_wrench
from .force_display import BLUE, GREEN, SIDES, update_arrow
from .mujoco_adapter import MuJoCoContactAdapter, simulation_body_sets

CLASSES = {
    "hand_object": ("Hand–Object", BLUE),
    "object_table": ("Object–Table", GREEN),
    "robot_table": ("Robot–Table", (255, 40, 40)),
}


@dataclass(frozen=True)
class DisplayContact:
    """One actual contact with force on object or robot, in world coordinates."""

    contact_id: int
    category: str
    side: str | None
    position: tuple
    force: tuple
    normal_load: float
    body_names: tuple[str, ...] = ()
    geom_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class SimulationForceSnapshot:
    """All classes share one physics timestamp; failure is never a measured zero."""

    timestamp: float
    contacts: tuple[DisplayContact, ...]
    errors: tuple[str, ...] = ()

    @property
    def totals(self) -> dict:
        result = dict(left=None, right=None, object_table=None, robot_table=None)
        if self.errors:
            return result
        for key in result:
            result[key] = fsum(
                c.normal_load
                for c in self.contacts
                if (c.category == "hand_object" and c.side == key) or c.category == key
            )
        return result


def unavailable(timestamp: float, error: str) -> SimulationForceSnapshot:
    """Publish an explicitly unavailable sample."""
    return SimulationForceSnapshot(timestamp, (), (error,))


class SimulationForceSource:
    """Read existing live model/data without a physics step or model mutation."""

    def __init__(self, sim: object) -> None:
        self.sim = sim
        self.adapters = {
            side: MuJoCoContactAdapter(sim.model, sim.data, **simulation_body_sets(sim, side)) for side in SIDES
        }

    def sample(self) -> SimulationForceSnapshot:
        """Copy every compressive contact using the MPC's exact wrench convention."""
        sim, rows = self.sim, []
        now = float(sim.data.time)
        try:
            for side, adapter in self.adapters.items():
                observation = adapter.observe()
                for contact in observation.contacts:
                    if contact["normal_force"] > 0:
                        rows.append(
                            DisplayContact(
                                contact["contact_id"],
                                "hand_object",
                                side,
                                tuple(contact["contact_pos"]),
                                tuple(contact["contact_frame"] @ contact["contact_force"][:3]),
                                contact["normal_force"],
                                (contact["body1_name"], contact["body2_name"]),
                                tuple(contact["geom_ids"]),
                            )
                        )
            for index, contact in enumerate(sim.data.contact):
                bodies = [int(sim.model.geom_bodyid[g]) for g in contact.geom]
                labels = [sim.body_labels[b] for b in bodies]
                if "table" not in labels:
                    continue
                other = labels[1] if labels[0] == "table" else labels[0]
                category = "object_table" if other == "object" else "robot_table" if other in SIDES else None
                if category is None:
                    continue
                raw = np.zeros(6)
                mujoco.mj_contactForce(sim.model, sim.data, index, raw)
                # Canonicalize table as the exerting body, exactly as hand->object.
                frame, wrench = canonicalize_contact_frame_wrench(
                    contact.frame, raw, hand_is_geom1=labels[0] == "table"
                )
                if not np.isfinite(contact.pos).all() or wrench[0] < -1e-7:
                    raise ValueError("Invalid table contact")
                if wrench[0] > 0:
                    rows.append(
                        DisplayContact(
                            index,
                            category,
                            other if other in SIDES else None,
                            tuple(contact.pos),
                            tuple(frame @ wrench[:3]),
                            float(wrench[0]),
                            tuple(sim.model.body(body).name for body in bodies),
                            tuple(int(g) for g in contact.geom),
                        )
                    )
            return SimulationForceSnapshot(now, tuple(rows))
        except Exception as error:
            return unavailable(now, f"{type(error).__name__}: {str(error)[:180]}")


class SimulationForceOverlay:
    """Pool actual contact markers/arrows and replace the simulation fingertip HUD."""

    def __init__(self, server: object) -> None:
        self.server = server
        self.root = server.scene.add_frame("/contact_forces", show_axes=False, visible=False)
        self.hud = server.gui.add_html("", visible=False)
        self.groups = []
        self.target = None
        self.mpc_enabled = False
        with server.gui.add_folder("Contact Forces", expand_by_default=False):
            self.enabled = server.gui.add_checkbox("Enable contact forces", initial_value=True)
            self.classes = {
                key: server.gui.add_checkbox(label, initial_value=True) for key, (label, _) in CLASSES.items()
            }
            self.scale = server.gui.add_slider("Force scale (m/N)", min=0.001, max=0.1, step=0.001, initial_value=0.01)

    def clear(self) -> None:
        """Clear stale contacts, including on reset and failed sampling."""
        self.root.visible = self.hud.visible = False
        self.hud.content = ""
        for marker, arrow in self.groups:
            marker.visible = arrow.visible = False

    def update(self, snapshot: SimulationForceSnapshot | None) -> None:
        """Render one marker and resultant arrow per measured contact, with live totals."""
        failure = None
        with self.server.atomic():
            try:
                self._update(snapshot)
            except Exception as error:
                # This Viser version's atomic context does not unwind on an
                # exception. Exit it normally before propagating to the app's
                # display-error boundary, or all viewport messages stay blocked.
                failure = error
                try:
                    self.clear()
                except Exception:
                    pass
        if failure is not None:
            raise failure

    def _update(self, snapshot: SimulationForceSnapshot | None) -> None:
        """Replace the display inside the exception-contained atomic boundary."""
        self.clear()
        if snapshot is None:
            return
        totals = snapshot.totals
        labels = dict(
            left="Left Whole-hand ΣFn",
            right="Right Whole-hand ΣFn",
            object_table="Object–Table ΣFn",
            robot_table="Robot–Table ΣFn",
        )
        fields = []
        for key, label in labels.items():
            color = CLASSES["hand_object" if key in SIDES else key][1]
            value = f"{totals[key]:.3f} N" if totals[key] is not None else "UNAVAILABLE"
            fields.append(f'<div style="color:rgb{color};font-weight:600">{escape(label)}: {value}</div>')
        target = f"{self.target:g} N" if self.target is not None else "unavailable"
        status = [f"MPC target: {target}" if self.mpc_enabled else "MPC OFF", f"Simulation {snapshot.timestamp:.3f} s"]
        status.extend(snapshot.errors)
        fields.extend(f"<div>{escape(line)}</div>" for line in status)
        self.hud.content = (
            '<div id="contact-force-overlay" style="position:fixed;top:16px;left:16px;pointer-events:none;'
            "z-index:1000;background:#18202eee;color:white;padding:14px 18px;border-radius:10px;"
            'font-family:sans-serif;font-size:15px;line-height:1.6">' + "".join(fields) + "</div>"
        )
        self.hud.visible = True
        if snapshot.errors or not self.enabled.value:
            return
        for index, contact in enumerate(snapshot.contacts):
            color = CLASSES[contact.category][1]
            if index == len(self.groups):
                name = f"/contact_forces/contact_{index}"
                self.groups.append(
                    (
                        self.server.scene.add_icosphere(name + "/point", radius=0.002, color=color, visible=False),
                        self.server.scene.add_arrows(
                            name + "/force",
                            points=np.zeros((1, 2, 3)),
                            colors=color,
                            shaft_radius=0.001,
                            head_radius=0.003,
                            head_length=0.008,
                            visible=False,
                        ),
                    )
                )
            marker, arrow = self.groups[index]
            if not self.classes[contact.category].value:
                continue
            marker.position = np.asarray(contact.position)
            marker.color = color
            arrow.colors = np.asarray(color, dtype=np.uint8)
            marker.visible = True
            update_arrow(arrow, np.asarray(contact.position), np.asarray(contact.force), self.scale.value)
        self.root.visible = True
