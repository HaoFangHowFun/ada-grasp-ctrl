"""Shared display-only URDF visual transforms, independent of physics."""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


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
