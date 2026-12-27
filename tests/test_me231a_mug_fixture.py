"""Exercise the ME231A fixture independently of the caller's checkout location."""

import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import torch  # noqa: F401  # Initialize before Pinocchio.
from ada_grasp_ctrl.pipeline.simulation_plan import verify_plan
from script import run_me231a_mug_regression as mug


class MugFixtureTest(unittest.TestCase):
    def test_prepare_and_verify(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mug test ") as directory:
            inputs = Path(directory) / "inputs"
            mug.prepare(inputs)
            plan = json.loads((inputs / mug.PLAN).read_text())
            verify_plan(plan)
            self.assertEqual(
                (plan["workflow"], plan["candidate_id"], plan["seed_index"], plan["tilt_deg"]),
                ("grasp_to_place", "right:right_full:c0263", 2, 10),
            )
            self.assertFalse(list(inputs.rglob("*.mjb")))
            self.assertIn(str(mug.INDEX), plan["references"])
            self.assertEqual(
                json.loads((inputs / "ramp_2.5.yaml").read_text())["base_config"], str(inputs / "effective_config.yaml")
            )
            meshes = {
                inputs / "robot" / m.attrib["filename"] for m in ET.parse(inputs / "robot/model.urdf").iter("mesh")
            }
            self.assertEqual(len(meshes), 64)
            self.assertTrue(all(str(mesh) in plan["references"] for mesh in meshes))
            source = inputs / "source"
            endpoint = json.loads((source / "placement/target_0001/placement_endpoint_preview.json").read_text())
            self.assertIn(str(source / "settled_state.npz"), endpoint["references"])
            self.assertTrue(endpoint["references"].items() <= plan["references"].items())
            with self.assertRaises(FileExistsError):
                mug.prepare(inputs)
            mesh = min(meshes)
            mesh.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Stale reviewed source"):
                verify_plan(plan)

    def test_digest_rejects_changed_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            mug.checked(mug.INDEX, "0" * 64)
