"""Display-only original CRX materials, independent of physics and canonical assets."""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from ada_grasp_ctrl.paths import resolve_from_root


def visual_transform(visual: ET.Element) -> np.ndarray:
    """Read the URDF mesh-to-link affine transform, including mesh scale."""
    origin = visual.find("origin")
    mesh = visual.find("geometry/mesh")
    transform = np.eye(4)
    if origin is not None:
        transform[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")).as_matrix()
        transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
    transform[:3, :3] *= np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
    return transform


class SimulationArmVisuals:
    """Load original material parts once and attach them to current display link poses.

    Args:
        server: Existing Viser server.
        display: Independent SceneBuilder display simulation, never the physics owner.

    Only replaced visual geoms in this private display model become invisible.
    The current snapshot's per-side visual origins map the retained material parts
    into their respective link frames; neither base calibration nor FK is copied.
    """

    def __init__(self, server: object, display: object) -> None:
        source = resolve_from_root("robot/crx5ia_sharpa_wave_left/model.urdf", "asset")
        original = ET.parse(source).getroot()
        current = ET.parse(display.robot.urdf_path).getroot()
        self.frames = {}
        for stem in ("base_link", *(f"J{i}_link" for i in range(1, 7))):
            original_visuals = original.find(f"link[@name='left_{stem}']").findall("visual")
            source_frame = visual_transform(original_visuals[0])
            parts = []
            for visual in original_visuals:
                mesh = trimesh.load(source.parent / visual.find("geometry/mesh").get("filename"), process=False)
                vertices = trimesh.transform_points(mesh.vertices, visual_transform(visual))
                rgba = np.fromstring(visual.find("material/color").get("rgba"), sep=" ")
                parts.append((vertices, mesh.faces, rgba))
            for side in ("left", "right"):
                name = f"{side}_{stem}"
                visuals = current.find(f"link[@name='{name}']").findall("visual")
                mapping = visual_transform(visuals[0]) @ np.linalg.inv(source_frame)
                frame = server.scene.add_frame(f"/crx_materials/{name}", show_axes=False)
                self.frames[name] = frame
                # One vertex-colored mesh per link retains the original material
                # boundaries without adding a draw call for every material part.
                colored = []
                for vertices, faces, rgba in parts:
                    part = trimesh.Trimesh(
                        vertices=trimesh.transform_points(vertices, mapping), faces=faces, process=False
                    )
                    part.visual.face_colors = np.tile(np.rint(rgba * 255).astype(np.uint8), (len(faces), 1))
                    colored.append(part)
                server.scene.add_mesh_trimesh(
                    f"/crx_materials/{name}/visual",
                    mesh=trimesh.util.concatenate(colored),
                    cast_shadow=False,
                    receive_shadow=0.2,
                )
                for visual in visuals:
                    display.model.geom(visual.get("name")).rgba[3] = 0
        self.update(display.data)

    def update(self, data: object) -> None:
        """Update only link poses at edit, preview, execution and reset boundaries."""
        for name, handle in self.frames.items():
            handle.position = data.body(name).xpos.copy()
            handle.wxyz = data.body(name).xquat.copy()
