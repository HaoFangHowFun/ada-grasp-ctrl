"""Opt-in right palm collision geometry for the validated CRX/Sharpa snapshot."""

import hashlib
from pathlib import Path

import mujoco
import numpy as np

from ada_grasp_ctrl.grasp_selection.adapters.dexlearn import file_hash

PALM_SHA256 = "8c52941db271e9331f0b32ec581c078af7f8cb372fb97f021d5b1dec2d2426ae"
# Hash the actual MuJoCo input, independent of NPZ compression and ZIP metadata.
HULLS_SHA256 = "71e2aba151b27a4213f7270b63a8053e45120d9151112da6bd88cf5887d87f47"
PIECES = 187


def verify_hulls(parts: list[np.ndarray]) -> None:
    """Check the ordered, metre-scale vertex arrays against the tested decomposition.

    Args:
        parts: One vertex array per convex region in declaration order.

    Raises:
        ValueError: The partition differs from the validated right palm.
    """
    digest = hashlib.sha256()
    for part in parts:
        if part.ndim != 2 or part.shape[1] != 3:
            raise ValueError("Expected N x 3 palm vertices")
        digest.update(len(part).to_bytes(4, "little"))
        digest.update(np.asarray(part, dtype="<f4").tobytes())
    if len(parts) != PIECES or digest.hexdigest() != HULLS_SHA256:
        raise ValueError("Expected the validated 187-piece right palm partition")


def install_right_palm(spec: mujoco.MjSpec, snapshot: Path, archive: Path) -> dict:
    """Replace the right palm collision hull in a private, contact-profiled scene.

    Args:
        spec: Scene copy before compilation.
        snapshot: Robot directory containing the original URDF and collision mesh.
        archive: Local NPZ produced by script/build_sharpa_palm.py.

    Returns:
        Geometry provenance for the scene metadata.

    Raises:
        ValueError: The source palm or partition does not match the tested model.
    """
    original = spec.geom("right_hand_C_MC_collision_0")
    if original is None or original.parent.name != "right_hand_C_MC" or not original.parent.explicitinertial:
        raise ValueError("Expected a right palm collision mesh with explicit body inertia")
    mesh = spec.mesh(original.meshname)
    if (
        mesh is None
        or not np.array_equal(mesh.scale, [1, 1, 1])
        or np.any(original.pos)
        or not np.array_equal(original.quat, [1, 0, 0, 0])
        or file_hash(snapshot / mesh.file) != PALM_SHA256
    ):
        raise ValueError("Incompatible right palm collision mesh or transform")
    with np.load(archive, allow_pickle=False) as data:
        if set(data.files) != {f"arr_{i}" for i in range(PIECES)}:
            raise ValueError("Expected 187 numbered palm hulls")
        parts = [data[f"arr_{i}"] for i in range(PIECES)]
    verify_hulls(parts)

    # Reuse the first geom so the old single convex envelope cannot still collide.
    attributes = ("friction", "solref", "solimp", "condim", "margin", "gap", "priority", "contype", "conaffinity")
    contact = {key: getattr(original, key) for key in attributes}
    for i, vertices in enumerate(parts):
        name = f"palm_b_{i:02d}"
        spec.add_mesh(name=name, uservert=vertices.ravel())
        if i == 0:
            original.meshname = name
        else:
            original.parent.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=name,
                mass=0,
                group=original.group,
                solmix=original.solmix,
                **contact,
            )
    return dict(pieces=PIECES, source_sha256=PALM_SHA256, vertices_sha256=HULLS_SHA256)
