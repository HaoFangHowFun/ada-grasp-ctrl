"""Offline nominal planning contracts; no ROS initialization, sensors or robot motion."""

from copy import deepcopy
from itertools import product
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ada_grasp_ctrl.experiments.right_ros_contract import side_names
from ada_grasp_ctrl.motion_planning.placement_collision import Observation
from ada_grasp_ctrl.pipeline.nominal_placement import PHASES, plan_nominal, preview_nominal
from ada_grasp_ctrl.placement.observation import ObjectObservation
from ada_grasp_ctrl.placement.session import PlacementCandidate, PlacementSession
from ada_grasp_ctrl.placement.target import TargetGeometry, collision_support, transform_points
from ada_grasp_ctrl.robot_environment.model import side_slice
from ada_grasp_ctrl.ros_execution.shared_stream import SharedStageStream
from shared_executor_fixtures import packet, limits, feedback
from test_bimanual_placement import CartesianRobot


def cloud():
    return np.array(list(product((-0.01, 0.01), (-0.015, 0.015), (0.0, 0.04))))


def target_fixture(root, *, plane=None):
    observation = ObjectObservation.from_points(cloud())
    plane = plane or dict(normal_xyz=[0, 0, 1], d=0.0)
    table = dict(center_xy_m=[0, 0], half_extents_xy_m=[1, 1], thickness_m=0.05)
    geometry = TargetGeometry.from_observation(observation, plane, table)
    session = PlacementSession(Path(root), observation.points, observation.sha256, dict(snapshot_sha256="fixture"))
    return observation, geometry, session


class GeometryTests(unittest.TestCase):
    def test_identity_rotation_tilt_and_no_accumulation(self):
        with tempfile.TemporaryDirectory() as root:
            for normal in ([0, 0, 1], np.array([0.1, -0.2, 1]) / np.linalg.norm([0.1, -0.2, 1])):
                obs, geometry, session = target_fixture(root, plane=dict(normal_xyz=list(normal), d=-0.13))
                first = geometry.resolve(session, [0.1, 0.1], 1)
                session.candidates.append(
                    PlacementCandidate(
                        "P01",
                        "uop_net",
                        Rotation.from_euler("xyz", [0.2, 0.4, 0.1]).as_matrix().tolist(),
                        obs.sha256,
                        instance_id=1,
                        inlier_count=8,
                        inlier_ratio=1.0,
                    )
                )
                session.select("P01")
                turned = geometry.resolve(session, [0.1, 0.1], 2)
                transformed = transform_points(obs.points, turned)
                self.assertAlmostEqual(np.min(transformed @ normal - 0.13), 0.0, places=12)
                session.select("P00")
                np.testing.assert_allclose(geometry.resolve(session, [0.1, 0.1], 3)["Delta_T"], first["Delta_T"])
                np.testing.assert_array_equal(obs.points, cloud())
                with self.assertRaises(ValueError):
                    obs.points.setflags(write=True)
                with self.assertRaisesRegex(ValueError, "footprint|outside"):
                    geometry.resolve(session, [0.999, 0], 4)
                session.points = session.points + [0.001, 0, 0]
                with self.assertRaisesRegex(ValueError, "immutable"):
                    geometry.resolve(session, [0.1, 0.1], 5)

    def test_compiled_mesh_support_and_winding(self):
        obs = ObjectObservation.from_points(cloud() + [0.4, -0.3, 0.12])
        for face in obs.faces:
            a, b, c = obs.vertices[face]
            self.assertGreater(np.dot(np.cross(b - a, c - a), (a + b + c) / 3), 0)
        spec = mujoco.MjSpec()
        obs.install(spec)
        model = spec.compile()
        data = mujoco.MjData(model)
        with patch.object(mujoco, "mj_step", side_effect=AssertionError("No physics")):
            mujoco.mj_forward(model, data)
            support = collision_support(SimpleNamespace(sim=SimpleNamespace(model=model, data=data)))
        np.testing.assert_allclose(support.min(0), obs.points.min(0), atol=1e-7)
        np.testing.assert_allclose(support.max(0), obs.points.max(0), atol=1e-7)

    def test_invalid_clouds_have_no_fallback(self):
        for points in (np.zeros((8, 3)), cloud() * [1, 1, 0], [[0, 0, np.nan]] * 4, [[0, 0, 0]]):
            with self.assertRaises(ValueError):
                ObjectObservation.from_points(points)


class NominalScene:
    """Analytic FK and collision fixture; no simulated or manufactured grasp evidence."""

    def __init__(self, sides):
        self.sides = sides
        self.robot = CartesianRobot()
        self.robot.joint_names = tuple(sum((list(sum(side_names(s), ())) for s in ("left", "right")), []))
        self.arm = np.concatenate([np.arange(56)[side_slice(s, True)] for s in sides])
        self.data = None
        self.queries = 0
        self.fail = None
        self.history = []

    def configure(self, q, mode, pose, **kwargs):
        self.fixed, self.mode, self.pose = q.copy(), mode, pose.copy()
        self.attachment = kwargs.get("attachment")
        self.object_path_pose = None
        self.history.append((mode, pose.copy(), self.attachment))

    def query(self, q):
        self.queries += 1
        bad = [dict(category="fixture_collision")] if self.mode == self.fail else []
        return Observation({}, {}, bad, hand_clearance=self.hand_object_distances())

    def hand_object_distances(self):
        return {(1, 2): 0.003}

    def full(self, arm):
        q = self.fixed.copy()
        q[self.arm] = arm
        return q

    def clearance_pose(self, data, plane, height, *, pose):
        target = pose.copy()
        target[2, 3] += max(0, height - (target[2, 3] - 0.02))
        return target


def winner(sides, target):
    stages = {}
    for phase, finger in (("pregrasp", 0.01), ("grasp", 0.02), ("squeeze", 0.03)):
        q = np.zeros(56)
        for side in sides:
            q[side_slice(side)][6:] = finger
        stages[phase] = dict(q56=q.tolist())
    return dict(
        required_arms=sides,
        candidate_id="synthetic",
        effort=0.0,
        stages=stages,
        placement=dict(
            accepted=True,
            target_revision=target["target_revision"],
            target_sha256=target["target_sha256"],
            q56=stages["squeeze"]["q56"],
            source_held_q56=stages["squeeze"]["q56"],
        ),
    )


class NominalPlannerTests(unittest.TestCase):
    def test_configured_clearance_applies_to_lift_transport_and_preplace(self):
        with tempfile.TemporaryDirectory() as root:
            obs, geometry, session = target_fixture(root)
            target = geometry.resolve(session, [0.02, 0.01], 1)
            for sides in (["left"], ["right"], ["left", "right"]):
                scene = NominalScene(sides)
                with patch.object(scene, "configure", wraps=scene.configure) as configure:
                    plan = plan_nominal(
                        scene,
                        winner(sides, target),
                        target,
                        obs.source_pose,
                        np.zeros(56),
                        {"hardware_placement": {"clearance_m": 0.10}},
                    )
                stages = {s["phase"]: s for s in plan["schedule"]["stages"]}
                for phase in ("lift", "transport"):
                    self.assertAlmostEqual(stages[phase]["nominal_object_end"][2][3] - 0.02, 0.10)
                np.testing.assert_allclose(stages["place"]["nominal_object_end"], plan["target_object_pose"])
                carry = [call.kwargs for call in configure.call_args_list if call.args[1] == "carry"]
                self.assertEqual([c["object_table_clearance"] for c in carry], [0.0, 0.10, 0.0])
                self.assertEqual([c["table_clearance"] for c in carry], [0.0, 0.005, 0.0])
                self.assertEqual(plan["clearance_settings"]["transport_object_min_m"], 0.10)
                for side in set(("left", "right")) - set(sides):
                    for stage in stages.values():
                        np.testing.assert_array_equal(np.array(stage["fixed_q56"])[side_slice(side)], 0)

    def test_invalid_clearance_is_rejected_before_path_search(self):
        with tempfile.TemporaryDirectory() as root:
            obs, geometry, session = target_fixture(root)
            target = geometry.resolve(session, [0.02, 0], 1)
            for value in (-0.1, 0, 0.01, True, "0.1", float("nan"), float("inf")):
                scene = NominalScene(["left"])
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "clearance_m"):
                    plan_nominal(
                        scene,
                        winner(["left"], target),
                        target,
                        obs.source_pose,
                        np.zeros(56),
                        {"hardware_placement": {"clearance_m": value}},
                    )
                self.assertEqual(scene.queries, 0)

    def test_complete_single_and_paired_schedules(self):
        with tempfile.TemporaryDirectory() as root:
            obs, geometry, session = target_fixture(root)
            target = geometry.resolve(session, [0.02, 0.01], 1)
            for sides in (["left"], ["right"], ["left", "right"]):
                scene = NominalScene(sides)
                selected = winner(sides, target)
                plan = plan_nominal(scene, selected, target, obs.source_pose, np.zeros(56), {})
                self.assertEqual(plan["execution_phases"], list(PHASES))
                self.assertEqual(plan["pending_segments"], [])
                self.assertFalse(plan["execution_ready"])
                cursor = 0.0
                previous = np.zeros(56)
                for stage in plan["schedule"]["stages"]:
                    np.testing.assert_array_equal(stage["fixed_q56"], previous)
                    self.assertEqual(stage["stage_start_time"], cursor)
                    self.assertEqual(set(stage["required_durations_s"].values()), {stage["duration_s"]})
                    for side in sides:
                        previous[side_slice(side)] = stage["arms"][side]["positions_rad"]
                    cursor = stage["settled_time"]
                    if stage["phase"] in ("lift", "transport", "place", "settle"):
                        for side in sides:
                            np.testing.assert_allclose(previous[side_slice(side)][6:], 0.03)
                    if stage["phase"].startswith("release") or stage["phase"] == "retreat":
                        self.assertFalse(stage["object_attached"])
                        np.testing.assert_allclose(stage["nominal_object_end"], plan["target_object_pose"])
                    if stage["phase"] == "release_2":
                        self.assertTrue(stage["hand_arrival_required"])
                        for side in sides:
                            np.testing.assert_array_equal(previous[side_slice(side)][6:], 0)
                            np.testing.assert_array_equal(
                                previous[side_slice(side, True)], np.array(stage["fixed_q56"])[side_slice(side, True)]
                            )
                for side in sides:
                    np.testing.assert_array_equal(previous[side_slice(side, True)], np.zeros(6))
                    np.testing.assert_allclose(previous[side_slice(side)][6:], 0.0)
                for side in set(("left", "right")) - set(sides):
                    np.testing.assert_array_equal(previous[side_slice(side)], np.zeros(28))
                np.testing.assert_array_equal(obs.points, cloud())
                self.assertGreater(scene.queries, len(PHASES))
                final_q, final_object = preview_nominal(plan, scene.robot, 100)
                np.testing.assert_allclose(final_q, previous, atol=1e-12)
                np.testing.assert_allclose(final_object, plan["target_object_pose"])
                for stage in plan["schedule"]["stages"]:
                    progress = 100 * (stage["stage_start_time"] + stage["duration_s"] / 2) / cursor
                    q, pose = preview_nominal(plan, scene.robot, progress)
                    self.assertEqual(q.shape, (56,))
                    if stage["object_attached"]:
                        for side in sides:
                            np.testing.assert_allclose(
                                scene.robot.fk(q, side), pose @ plan["attachments"][side], atol=1e-9
                            )
                changed = deepcopy(plan)
                changed["schedule"]["stages"][0]["duration_s"] += 1
                with self.assertRaisesRegex(ValueError, "identity"):
                    preview_nominal(changed, scene.robot, 0)

    def test_collision_cancellation_or_identity_failure_returns_no_plan(self):
        with tempfile.TemporaryDirectory() as root:
            obs, geometry, session = target_fixture(root)
            target = geometry.resolve(session, [0.02, 0], 1)
            selected = winner(["left", "right"], target)
            for mode in ("approach", "squeeze", "carry", "release", "retreat"):
                scene = NominalScene(["left", "right"])
                scene.fail = mode
                with self.subTest(mode=mode), self.assertRaises(ValueError):
                    plan_nominal(scene, selected, target, obs.source_pose, np.zeros(56), {})
            with self.assertRaises((ValueError, InterruptedError)):
                plan_nominal(
                    NominalScene(["left", "right"]),
                    selected,
                    target,
                    obs.source_pose,
                    np.zeros(56),
                    {},
                    canceled=lambda: True,
                )
            changed = deepcopy(target)
            changed["Delta_T"][0][3] += 0.01
            with self.assertRaisesRegex(ValueError, "identity"):
                plan_nominal(NominalScene(["left", "right"]), selected, changed, obs.source_pose, np.zeros(56), {})
            moved_source = obs.source_pose.copy()
            moved_source[0, 3] += 0.001
            with self.assertRaisesRegex(ValueError, "centroid"):
                plan_nominal(NominalScene(["left", "right"]), selected, target, moved_source, np.zeros(56), {})

    def test_stream_blocker_is_observable_without_publishers(self):
        stream = SharedStageStream(packet(), limits())
        positions = {s: [0.0] * 28 for s in ("left", "right")}
        stream.start(feedback(0, positions), 0)
        frame = stream.tick(0.01, feedback(0.01, positions))
        self.assertTrue(any(frame["commands"][side] != frame["reference"][side] for side in stream.arms))

    def test_hardware_route_requires_hierarchical_selector_before_capture(self):
        from ada_grasp_ctrl.pipeline import dual_runner

        with tempfile.TemporaryDirectory() as root, patch.object(dual_runner, "Processes") as processes:
            result = dual_runner.main(
                [
                    "--environment",
                    "hardware",
                    "--placement-aware",
                    "--placement-execute",
                    "--placement-planner",
                    "rrt_connect",
                    "--output-root",
                    str(Path(root) / "not-created"),
                ]
            )
            self.assertEqual(result, 2)
            processes.assert_not_called()
            self.assertFalse((Path(root) / "not-created").exists())


class CompiledNominalTests(unittest.TestCase):
    def test_real_calibrated_model_selection_and_complete_plan_without_physics(self):
        from ada_grasp_ctrl.calibration import calibrated_snapshot
        from ada_grasp_ctrl.experiments.simulated_object_cloud import initial_configuration
        from ada_grasp_ctrl.grasp_selection.adapters.dexlearn import read_json
        from ada_grasp_ctrl.motion_planning.placement_collision import PlanningScene
        from ada_grasp_ctrl.pipeline.dual_runner import configuration
        from ada_grasp_ctrl.pipeline.dual_selection import select_live_hierarchical
        from ada_grasp_ctrl.pipeline.grasp_models import SOURCE_MODES
        from ada_grasp_ctrl.pipeline.hardware_placement import prepare_geometry, select_endpoints
        from ada_grasp_ctrl.robot_environment import DualArmModel
        from test_native_paired import paired
        from test_phase2_pipeline import candidate

        config = configuration("src/ada_grasp_ctrl/config/experiments/dual_grasp_pipeline.yaml")
        if not Path(config["robot_snapshot"]).is_dir() or not Path(config["table_plane"]).exists():
            self.skipTest("Local calibrated robot/table fixtures unavailable")
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(mujoco, "mj_step", side_effect=AssertionError("No physics")),
        ):
            robot = DualArmModel.load(calibrated_snapshot(config["robot_snapshot"], Path(root) / "robot"))
            initial = initial_configuration(robot, {})
            plane = read_json(Path(config["table_plane"]))
            xy, n = np.array([0.45, -0.45]), np.array(plane["normal_xyz"])
            z = (-plane["d"] - n[:2] @ xy) / n[2]
            points = cloud() + [*xy, z]
            points[:, 2] += max(0, -np.min(points @ n + plane["d"])) / n[2]
            state = dict(full_joint_names=list(robot.joint_names), full_positions_rad=initial.tolist())
            observation, geometry, scene = prepare_geometry(robot, state, points, plane, config)
            before = scene.data.qpos.copy()
            session = PlacementSession(Path(root), points, observation.sha256, dict(snapshot_sha256="fixture"))
            target = geometry.resolve(session, xy, 1)
            for sides in (["right"], ["left", "right"]):
                row = candidate("right", 0) if len(sides) == 1 else paired()
                native = None
                if len(sides) == 1:
                    row["provenance"].update(
                        generator="right_full", checkpoint={"sha256": "fixture"}, metadata={"fixture": True}
                    )
                else:
                    native = dict(
                        availability_scores=dict.fromkeys(SOURCE_MODES, 1.0), ranked_available_modes=["both_full"]
                    )
                for side in sides:
                    for phase in ("pregrasp", "grasp", "squeeze"):
                        row["targets"][side][phase]["T_world_hand"] = robot.fk(initial, side).tolist()
                baseline, _, _ = select_live_hierarchical(
                    robot,
                    scene,
                    [row],
                    config["enabled_arms"],
                    initial,
                    config["hierarchical_selector"],
                    native_diagnostics=native,
                )
                selected, _, _ = select_endpoints(
                    scene, observation, state, [row], target, config, native_diagnostics=native
                )
                self.assertIsNotNone(selected["selected"])
                self.assertEqual(selected["selected"]["candidate_id"], baseline["selected"]["candidate_id"])
                self.assertEqual(selected["selected"]["effort"], baseline["selected"]["effort"])
                checker = PlanningScene(scene, sides)
                plan = plan_nominal(checker, selected["selected"], target, observation.source_pose, initial, config)
                self.assertEqual(plan["execution_phases"], list(PHASES))
                self.assertTrue(all(r["status"] == "success" for r in plan["planning_reports"]))
                np.testing.assert_array_equal(scene.data.qpos, before)
                self.assertEqual(scene.data.time, 0)
                # Kinematic fixture has distant hands, not a physical grasp-success claim.
                self.assertFalse(plan["physical_validation"])


if __name__ == "__main__":
    unittest.main()
