"""All actual contact classes, force direction and viewer lifecycle."""

from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

import numpy as np

from ada_grasp_ctrl.contact.simulation_forces import (
    SimulationForceSource,
    SimulationForceOverlay,
    SimulationForceSnapshot,
    simulation_force_overlay,
)
from test_fingertip_forces import fake_server, native_scene
from ada_grasp_ctrl.contact.force_display import FINGERS, SIDES, normal_load_totals
from ada_grasp_ctrl.pipeline.fingertip_forces import FingertipForceSource


def fixture():
    names = ["left_tip", "left_PP", "right_palm", "object", "table", "left_arm", "irrelevant"]
    bodies = [NS(id=i, name=n) for i, n in enumerate(names)]
    model = NS(
        geom_bodyid=np.arange(len(names)),
        body=lambda key: bodies[key] if isinstance(key, int) else bodies[names.index(key)],
    )
    labels = {0: "left", 1: "left", 2: "right", 3: "object", 4: "table", 5: "left", 6: "environment"}
    pairs = [(0, 3), (3, 1), (2, 3), (4, 3), (5, 4), (1, 4), (6, 3)]
    frame = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    data = NS(
        time=1.0,
        xmat=np.tile(np.eye(3).ravel(), (7, 1)),
        xpos=np.zeros((7, 3)),
        contact=[
            NS(geom=pair, frame=frame.ravel(), pos=np.array([i, 0.0, 0.0]), dist=-0.001) for i, pair in enumerate(pairs)
        ],
    )
    sim = NS(model=model, data=data, body_labels=labels, hand_body_ids={0, 1, 2})

    def forces(model, data, index, raw):
        raw[:] = [index + 1, 0.25, -0.1, 0, 0, 0]

    return sim, forces


class SimulationForcesTests(unittest.TestCase):
    def test_light_hud_whole_hand_sum_zero_unavailable_and_mpc(self):
        for left, right in (
            (15.25, 0.0),
            (0.0, 3.25),
            (8.0, 7.25),
            (0.0, 0.0),
            (None, 3.25),
            (3.25, None),
            (None, None),
        ):
            for enabled in (False, True):
                with self.subTest(left=left, right=right, enabled=enabled):
                    totals = dict(left=left, right=right, object_table=2.45, robot_table=0.0)
                    snapshot = NS(totals=totals, timestamp=12.84, errors=())
                    before = totals.copy()
                    html = simulation_force_overlay(snapshot, enabled, 8.5)
                    self.assertEqual(totals, before)
                    self.assertIn("Total Whole-hand Contact Force", html)
                    headline = "UNAVAILABLE" if left is None or right is None else f"{left + right:.2f} N"
                    self.assertIn(f'color:#c45b00">{headline}</div>', html)
                    for text in (
                        "rgba(255,255,255,.96)",
                        "pointer-events:none",
                        "font-size:34px",
                        "Left Hand",
                        "Right Hand",
                        "Simulation · 12.84 s",
                        "2.45 N",
                        "0.00 N",
                    ):
                        self.assertIn(text, html)
                    self.assertIn("MPC ON" if enabled else "MPC OFF", html)
                    self.assertEqual("MPC target" in html, enabled)
                    if enabled:
                        self.assertIn("8.50 N", html)
        html = simulation_force_overlay(SimulationForceSnapshot(0, (), ("<sample failed>",)), True, None)
        self.assertIn("&lt;sample failed&gt;", html)
        self.assertNotIn("0.00 N", html)
        self.assertEqual(html.count("UNAVAILABLE"), 6)

    def test_real_viser_color_updates_and_failed_render_release_atomic_buffer(self):
        import socket
        import time

        import viser
        from websockets.sync.client import connect
        from test_object_placement_web import receive

        # OS-assigned port: never claim the user's running 8089 viewer.
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        server = viser.ViserServer(host="127.0.0.1", port=port, verbose=False)
        self.addCleanup(server.stop)
        overlay = SimulationForceOverlay(server)
        buffer = server._websock_server.get_message_buffer()
        sim, forces = fixture()
        with patch("mujoco.mj_contactForce", side_effect=forces):
            snapshot = SimulationForceSource(sim).sample()
        overlay.update(snapshot)
        self.assertEqual(buffer.atomic_counter, 0)
        self.assertTrue(overlay.root.visible)
        self.assertEqual(overlay.groups[0][1].colors.dtype, np.dtype(np.uint8))
        # Recycle a blue hand-contact slot for a green table-contact arrow.
        table = next(c for c in snapshot.contacts if c.category == "object_table")
        overlay.update(SimulationForceSnapshot(2, (table,)))
        np.testing.assert_array_equal(overlay.groups[0][1].colors, [30, 210, 60])
        with patch.object(overlay, "_update", side_effect=RuntimeError("render failure")):
            with self.assertRaisesRegex(RuntimeError, "render failure"):
                overlay.update(snapshot)
        self.assertEqual(buffer.atomic_counter, 0)
        self.assertFalse(overlay.root.visible)
        self.assertFalse(overlay.hud.visible)
        overlay.update(snapshot)
        self.assertTrue(overlay.root.visible)
        self.assertEqual(buffer.atomic_counter, 0)
        # Check what a newly connected viewer actually receives after recovery,
        # including updates to the initially zero-length pooled arrows.
        with connect(
            f"ws://127.0.0.1:{server.get_port()}", subprotocols=[f"viser-v{viser.__version__}"], max_size=None
        ) as ws:
            arrows, visible, html = {}, {}, ""
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                for message in receive(ws):
                    name = message.get("name", "")
                    if message["type"] == "ArrowMessage":
                        arrows[name] = message["props"]
                    elif message["type"] == "SceneNodeUpdateMessage" and name in arrows:
                        arrows[name].update(message["updates"])
                    elif message["type"] == "SetSceneNodeVisibilityMessage":
                        visible[name] = message["visible"]
                    elif message["type"] == "GuiHtmlMessage":
                        html = message["props"]["content"]
                if visible.get("/contact_forces") and len(arrows) == len(snapshot.contacts):
                    break
            self.assertTrue(visible.get("/contact_forces"))
            self.assertEqual(len(arrows), len(snapshot.contacts))
            for index, contact in enumerate(snapshot.contacts):
                name = f"/contact_forces/contact_{index}/force"
                self.assertTrue(visible[name])
                np.testing.assert_allclose(
                    arrows[name]["points"].reshape(2, 3),
                    [contact.position, np.asarray(contact.position) + overlay.scale.value * np.asarray(contact.force)],
                    atol=1e-7,
                )
            self.assertIn("top:16px;left:16px", html)
            for color in ("#17212b", "#087b51", "#c83232"):
                self.assertIn(color, html)

    def test_real_mujoco_whole_hand_includes_palm_and_distal_both_geom_orders(self):
        for object_first in (False, True):
            model, data = native_scene(object_first)
            members = {side: {model.body(f"{side}_{finger}_elastomer").id for finger in FINGERS} for side in SIDES}
            members["left"].add(model.body("left_hand_C_MC").id)
            members["right"].add(model.body("right_index_DP").id)
            labels = dict.fromkeys(range(model.nbody), "environment")
            for side, bodies in members.items():
                labels.update(dict.fromkeys(bodies, side))
            labels[model.body("object").id] = "object"
            labels[model.body("simulation_table").id] = "table"
            sim = NS(model=model, data=data, body_labels=labels, hand_body_ids=members["left"] | members["right"])
            source = SimulationForceSource(sim)
            snapshot = source.sample()
            self.assertFalse(snapshot.errors)
            pads = normal_load_totals(FingertipForceSource(model, data).sample())
            for i, side in enumerate(SIDES):
                self.assertGreater(snapshot.totals[side], pads[i])
                self.assertAlmostEqual(
                    snapshot.totals[side], sum(c["normal_force"] for c in source.adapters[side].observe().contacts)
                )
            self.assertGreater(snapshot.totals["object_table"], 0)

    def test_same_time_mpc_sums_nonsensing_tangents_and_reverse_order(self):
        sim, forces = fixture()
        source = SimulationForceSource(sim)
        with patch("mujoco.mj_contactForce", side_effect=forces):
            snapshot = source.sample()
            self.assertFalse(snapshot.errors)
            self.assertEqual(snapshot.totals, dict(left=3, right=3, object_table=4, robot_table=11))
            for side in ("left", "right"):
                observed = source.adapters[side].observe()
                self.assertEqual(observed.timestamp, snapshot.timestamp)
                self.assertEqual(sum(c["normal_force"] for c in observed.contacts), snapshot.totals[side])
            for row in snapshot.contacts:
                raw = np.zeros(6)
                forces(sim.model, sim.data, row.contact_id, raw)
                sign = -1 if row.contact_id in (1, 4, 5) else 1
                expected = sign * sim.data.contact[row.contact_id].frame.reshape(3, 3).T @ raw[:3]
                np.testing.assert_allclose(row.force, expected)
            self.assertGreater(snapshot.contacts[3].force[2], 0)
            self.assertEqual(sim.data.time, 1.0)

    def test_empty_failure_disappearance_reset_and_toggles(self):
        sim, forces = fixture()
        source = SimulationForceSource(sim)
        with patch("mujoco.mj_contactForce", side_effect=forces):
            snapshot = source.sample()
        overlay = SimulationForceOverlay(fake_server())
        overlay.update(snapshot)
        count = len(overlay.groups)
        self.assertEqual(count, 6)
        overlay.classes["robot_table"].value = False
        overlay.update(snapshot)
        self.assertFalse(overlay.groups[4][1].visible)
        self.assertIn("11.00 N", overlay.hud.content)
        overlay.update(SimulationForceSnapshot(2, ()))
        self.assertTrue(all(not marker.visible and not arrow.visible for marker, arrow in overlay.groups))
        overlay.update(snapshot)
        self.assertEqual(len(overlay.groups), count)
        overlay.enabled.value = False
        overlay.update(snapshot)
        self.assertTrue(overlay.hud.visible)
        overlay.update(None)
        self.assertFalse(overlay.hud.visible)
        with patch("mujoco.mj_contactForce", side_effect=RuntimeError("failed sample")):
            failed = source.sample()
        self.assertTrue(failed.errors)
        self.assertTrue(all(value is None for value in failed.totals.values()))
        sim.data.contact = []
        self.assertEqual(source.sample().totals, dict(left=0, right=0, object_table=0, robot_table=0))
