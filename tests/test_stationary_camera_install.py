"""Explicit pending installation policy and RealSense root composition contracts."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from ada_grasp_ctrl.calibration import DEFAULT_CALIBRATION
from ada_grasp_ctrl.paths import configure_runtime_roots, reset_runtime_roots, resolve_from_root
from ada_grasp_ctrl.experiments.fixed_camera_geometry import file_hash
from ada_grasp_ctrl.experiments.multi_camera import DEFAULT_CONFIG, load_config
from ada_grasp_ctrl.experiments.multi_camera_calibration import load_cameras
from ada_grasp_ctrl.experiments.stationary_camera_install import entry_digest, installed_master, pose_matrix
from ada_grasp_ctrl.experiments.stationary_camera_tf import root_transform


class StationaryCameraInstallTests(unittest.TestCase):
    def setUp(self):
        reset_runtime_roots()
        self.addCleanup(reset_runtime_roots)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.master = json.loads(resolve_from_root(DEFAULT_CALIBRATION).read_text())
        self.master["authoritative"].pop("stationary_cameras", None)
        self.config = load_config(resolve_from_root(DEFAULT_CONFIG))
        self.config.pop("accepted_pending_calibrations", None)
        self.pose = dict(
            zip(
                ("x", "y", "z", "qx", "qy", "qz", "qw"),
                [0.7, -0.3, 0.2, *Rotation.from_euler("xyz", [0.2, -0.6, 0.9]).as_quat()],
            )
        )
        # Convert numpy scalars for safe YAML serialization.
        self.pose = {key: float(value) for key, value in self.pose.items()}
        result = self.root / "result.yaml"
        result.write_text(yaml.safe_dump(dict(converged=True, camera_mount_to_camera=self.pose)))
        self.entries = {}
        for side in ("left", "right"):
            role = "wrist_" + side
            self.entries[role] = dict(
                serial=self.config["cameras"][role]["serial"],
                reference_frame="left_base_link",
                calibrated_optical_frame=role + "_color_optical_frame",
                transform_direction="optical_to_leftbase",
                unit="m",
                mounting="stationary",
                status="pending_independent_validation",
                T_leftbase_optical=pose_matrix(self.pose).tolist(),
                quality=dict(solver_converged=True, independent_validation_passed=False, sample_count=20),
                provenance=dict(solver_result=dict(path=str(result), sha256=file_hash(result))),
            )
        self.path = self.root / "master.json"
        self.path.write_text(json.dumps(installed_master(self.master, self.entries)))

    def test_pending_requires_exact_selection_and_keeps_status(self):
        with self.assertRaisesRegex(ValueError, "independent"):
            load_cameras(self.path, self.config)
        self.config["accepted_pending_calibrations"] = {
            role: entry_digest(entry) for role, entry in self.entries.items()
        }
        cameras = load_cameras(self.path, self.config)
        for role in self.entries:
            self.assertFalse(cameras[role]["independent_validation_passed"])
            self.assertEqual(cameras[role]["status"], "pending_independent_validation")
            np.testing.assert_allclose(cameras[role]["matrix"], pose_matrix(self.pose))
        self.entries["wrist_left"]["T_leftbase_optical"][0][3] += 0.1
        self.path.write_text(json.dumps(installed_master(self.master, self.entries)))
        with self.assertRaisesRegex(ValueError, "independent"):
            load_cameras(self.path, self.config)

    def test_relative_provenance_uses_runtime_data_root(self):
        for entry in self.entries.values():
            entry["provenance"]["solver_result"]["path"] = "result.yaml"
        self.config["accepted_pending_calibrations"] = {
            role: entry_digest(entry) for role, entry in self.entries.items()
        }
        self.path.write_text(json.dumps(installed_master(self.master, self.entries)))
        configure_runtime_roots(asset_root=self.root, data_root=self.root, output_root=self.root)
        self.assertEqual(set(load_cameras(self.path, self.config)), {"fixed", "wrist_left", "wrist_right"})

    def test_pinned_entry_cannot_hide_changed_or_failed_solver(self):
        self.config["accepted_pending_calibrations"] = {
            role: entry_digest(entry) for role, entry in self.entries.items()
        }
        result = self.root / "result.yaml"
        result.write_text(yaml.safe_dump(dict(converged=False, camera_mount_to_camera=self.pose)))
        with self.assertRaisesRegex(ValueError, "changed calibration source"):
            load_cameras(self.path, self.config)
        for entry in self.entries.values():
            entry["provenance"]["solver_result"]["sha256"] = file_hash(result)
        self.config["accepted_pending_calibrations"] = {
            role: entry_digest(entry) for role, entry in self.entries.items()
        }
        self.path.write_text(json.dumps(installed_master(self.master, self.entries)))
        with self.assertRaisesRegex(ValueError, "converged solver"):
            load_cameras(self.path, self.config)

    def test_additive_install_preserves_all_legacy_geometry(self):
        before = deepcopy(self.master)
        installed = installed_master(self.master, self.entries)
        installed["authoritative"].pop("stationary_cameras")
        self.assertEqual(installed, before)
        self.assertEqual(self.master, before)

    def test_root_attachment_reconstructs_calibrated_optical_pose(self):
        base_optical = pose_matrix(self.pose)
        optical = dict(self.pose, x=0.012, y=-0.004, z=0.003)
        root_optical = pose_matrix(optical)
        base_root = root_transform(base_optical, root_optical)
        np.testing.assert_allclose(base_root @ root_optical, base_optical, atol=1e-12)
        point = np.array([0.1, 0.2, 0.4, 1.0])
        np.testing.assert_allclose(base_root @ root_optical @ point, base_optical @ point, atol=1e-12)

    def test_malformed_pose_and_policy_rejected(self):
        for pose in (dict(self.pose, qw=float("nan")), dict(self.pose, qw=2)):
            with self.assertRaises(ValueError):
                pose_matrix(pose)
        config = self.root / "bad.yaml"
        config.write_text(yaml.safe_dump({**self.config, "accepted_pending_calibrations": True}))
        with self.assertRaisesRegex(ValueError, "accepted_pending"):
            load_config(config)

    def prepare_cube_selection(self):
        """Build a synthetic one-fit/two-check cube record with exact provenance."""
        reference = np.array(self.master["authoritative"]["camera"]["T_leftbase_color_optical"]["matrix_4x4"])
        fixed_cube = np.eye(4)
        fixed_cube[2, 3] = 0.5
        observation = {"fixed": dict(success=True, T_color_cube=fixed_cube.tolist())}
        result = dict(
            fit_capture="fit",
            check_capture="check1",
            reference_frame="left_base_link",
            transform_direction="color_optical_to_reference",
            unit="m",
            cameras={},
        )
        for role, entry in self.entries.items():
            matrix = np.array(entry["T_leftbase_optical"])
            observation[role] = dict(
                success=True, T_color_cube=(np.linalg.inv(matrix) @ reference @ fixed_cube).tolist()
            )
            result["cameras"][role] = dict(
                T_world_color=matrix.tolist(), calibrated_optical_frame=entry["calibrated_optical_frame"]
            )
            entry["calibration_method"] = "rgbd_cube_reference_v1"
            entry["quality"].update(sample_count=1, validation_count=2)
        payloads = dict(
            solver_result=result,
            previous_calibration=self.master,
            fit_report=dict(fits={"fit": observation, "check1": observation}),
        )
        for name, payload in payloads.items():
            (self.root / (name + ".json")).write_text(json.dumps(payload))
        result_hash = file_hash(self.root / "solver_result.json")
        check = dict(observation_id="check2", calibration_refit=False, candidate_sha256=result_hash, fits=observation)
        (self.root / "validation_report.json").write_text(json.dumps(check))
        selection = dict(
            schema_version=1,
            method="rgbd_cube_reference_v1",
            operator_confirmed=True,
            basis="Synthetic operator selection for tests only",
            solver_result_sha256=result_hash,
            fit_report_sha256=file_hash(self.root / "fit_report.json"),
            validation_report_sha256=file_hash(self.root / "validation_report.json"),
            fit_observation_ids=["fit"],
            validation_observation_ids=["check1", "check2"],
        )
        (self.root / "operator_selection.json").write_text(json.dumps(selection))
        for entry in self.entries.values():
            entry["provenance"] = {
                name: dict(path=str(self.root / (name + ".json")), sha256=file_hash(self.root / (name + ".json")))
                for name in (*payloads, "validation_report", "operator_selection")
            }
        self.pin_entries()

    def pin_entries(self):
        self.config["accepted_pending_calibrations"] = {
            role: entry_digest(entry) for role, entry in self.entries.items()
        }
        self.path.write_text(json.dumps(installed_master(self.master, self.entries)))

    def test_cube_selection_keeps_true_counts_and_pending_state(self):
        self.prepare_cube_selection()
        cameras = load_cameras(self.path, self.config)
        for role in self.entries:
            self.assertFalse(cameras[role]["independent_validation_passed"])
            self.assertEqual(cameras[role]["status"], "pending_independent_validation")
            self.assertEqual(self.entries[role]["quality"]["sample_count"], 1)
            np.testing.assert_allclose(cameras[role]["matrix"], pose_matrix(self.pose))
        self.config.pop("accepted_pending_calibrations")
        with self.assertRaisesRegex(ValueError, "independent"):
            load_cameras(self.path, self.config)

    def test_cube_changed_source_and_repinned_geometry_rejected(self):
        self.prepare_cube_selection()
        source = self.root / "solver_result.json"
        original = source.read_bytes()
        source.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "changed calibration source"):
            load_cameras(self.path, self.config)
        source.write_bytes(original)
        self.entries["wrist_left"]["T_leftbase_optical"][0][3] += 0.01
        self.pin_entries()
        with self.assertRaisesRegex(ValueError, "Cube transform differs"):
            load_cameras(self.path, self.config)

    def test_cube_reused_check_or_missing_operator_selection_rejected(self):
        self.prepare_cube_selection()
        path = self.root / "operator_selection.json"
        original = json.loads(path.read_text())
        for update in (dict(validation_observation_ids=["fit", "check2"]), dict(operator_confirmed=False)):
            path.write_text(json.dumps({**original, **update}))
            for entry in self.entries.values():
                entry["provenance"]["operator_selection"]["sha256"] = file_hash(path)
            self.pin_entries()
            with self.assertRaisesRegex(ValueError, "Cube operator selection"):
                load_cameras(self.path, self.config)

    def test_cube_changed_ego_reference_rejected(self):
        self.prepare_cube_selection()
        self.master["authoritative"]["camera"]["T_leftbase_color_optical"]["matrix_4x4"][0][3] += 0.01
        self.pin_entries()
        with self.assertRaisesRegex(ValueError, "Cube D415 reference changed"):
            load_cameras(self.path, self.config)

    def test_legacy_app_still_requires_three_fit_observations(self):
        for entry in self.entries.values():
            entry["quality"]["sample_count"] = 1
        self.pin_entries()
        with self.assertRaisesRegex(ValueError, "at least three fit observations"):
            load_cameras(self.path, self.config)


if __name__ == "__main__":
    unittest.main()
