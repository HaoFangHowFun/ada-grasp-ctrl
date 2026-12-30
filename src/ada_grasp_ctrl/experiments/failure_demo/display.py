"""Display-only scene with original CRX materials, measured table and placement ghost."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import yaml

from ada_grasp_ctrl.paths import resolve_from_root
from ada_grasp_ctrl.pipeline.simulation_scene import install_table
from ada_grasp_ctrl.pipeline.simulation_visuals import visual_transform
from ada_grasp_ctrl.robot_environment.model import DualArmModel
from .episode import read

CAMERA = dict(lookat=[0.50, -0.42, 0.085], distance=1.30, azimuth=132.0, elevation=-18.0)


def display_model(directory: Path) -> mujoco.MjModel:
    case = read(directory / "case.json")
    cfg = yaml.safe_load((Path(case["source"]) / "scene_config.yaml").read_text())
    robot = DualArmModel.load(resolve_from_root(cfg["scene"]["robot_snapshot"]))
    spec = robot.spec.copy()
    install_table(spec, cfg["scene"]["table_plane"], cfg["scene"]["table"])
    original = resolve_from_root("robot/crx5ia_sharpa_wave_left/model.urdf", "asset")
    links = ET.parse(original).getroot()
    current = ET.parse(robot.urdf_path).getroot()
    for stem in ("base_link", *(f"J{i}_link" for i in range(1, 7))):
        parts = links.find(f"link[@name='left_{stem}']").findall("visual")
        for side in ("left", "right"):
            name = f"{side}_{stem}"
            visuals = current.find(f"link[@name='{name}']").findall("visual")
            for visual in visuals:
                spec.geom(visual.get("name")).group = 3
            mapping = visual_transform(visuals[0]) @ np.linalg.inv(visual_transform(parts[0]))
            for i, part in enumerate(parts):
                mesh = trimesh.load(original.parent / part.find("geometry/mesh").get("filename"), process=False)
                vertices = trimesh.transform_points(mesh.vertices, mapping @ visual_transform(part))
                key = f"color_{name}_{i}"
                spec.add_mesh(name=key, uservert=vertices.flatten(), userface=mesh.faces.flatten())
                spec.body(name).add_geom(
                    type=mujoco.mjtGeom.mjGEOM_MESH,
                    meshname=key,
                    group=1,
                    contype=0,
                    conaffinity=0,
                    mass=0,
                    rgba=np.fromstring(part.find("material/color").get("rgba"), sep=" "),
                )
    spec.add_mesh(name="display_object", file=str((directory / "geometry/visual.stl").resolve()))
    obj = spec.worldbody.add_body(name="object")
    obj.add_freejoint(name="object_free")
    obj.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="display_object", group=2, rgba=[0.25, 0.65, 0.35, 1])
    pose = np.asarray(case["target_pose"])
    ghost = spec.worldbody.add_body(
        name="target", pos=pose[:3, 3], quat=Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]
    )
    ghost.add_geom(
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="display_object",
        group=2,
        rgba=[0.13, 0.53, 0.96, 0.27],
        contype=0,
        conaffinity=0,
    )
    spec.add_texture(
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.34, 0.41, 0.47],
        rgb2=[0.81, 0.84, 0.86],
        width=64,
        height=384,
    )
    model = spec.compile()
    for side in ("left", "right"):
        for stem in ("base_link", *(f"J{i}_link" for i in range(1, 7))):
            model.geom(f"{side}_{stem}_visual_0").group = 3
    model.geom("simulation_table_surface").rgba[:] = [0.64, 0.61, 0.54, 1]
    model.vis.global_.offwidth = 1920
    model.vis.global_.offheight = 1080
    model.vis.headlight.ambient[:] = 0.5
    return model
