"""Rebuild the private right palm geometry offline with the experiment's manifold3d 3.5.4.

Run with PYTHONPATH=src and pass the snapshot's m043_right_hand_C_MC.STL and
a fresh output NPZ. Set simulation.right_palm_hulls to that file for new
scenes, or scene.right_palm_hulls in an explicit ObjectScene configuration.
Existing scenes without the field retain their original collision model.
"""

import argparse
from collections.abc import Iterator
from pathlib import Path

import manifold3d
import numpy as np
from scipy.spatial import ConvexHull
import trimesh

from ada_grasp_ctrl.experiments.sharpa_palm import PALM_SHA256, verify_hulls
from ada_grasp_ctrl.grasp_selection.adapters.dexlearn import file_hash
from ada_grasp_ctrl.paths import resolve_from_root


def _split(shape: manifold3d.Manifold) -> Iterator[tuple[np.ndarray, float]]:
    """Bisect solid regions in millimetres, refining the concavity near the thumb."""
    vertices = shape.to_mesh64().vert_properties[:, :3]
    hull = ConvexHull(vertices)
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    size = hi - lo
    volume = shape.volume()
    near_thumb = hi[0] > 7 and hi[1] > 10 and lo[1] < 35 and hi[2] > 20 and lo[2] < 60
    span, excess = (6, 0.0002) if near_thumb else (14, 0.009)
    if max(size) > span and hull.volume - volume > max(0.01, volume * excess):
        for axis in np.argsort(-size):
            if size[axis] < 4:
                continue
            halves = shape.split_by_plane(np.eye(3)[axis], float((lo[axis] + hi[axis]) / 2))
            if min(piece.volume() for piece in halves) > 1:
                for piece in halves:
                    yield from _split(piece)
                return
    yield vertices[hull.vertices] / 1000, volume


def build(source: Path, output: Path) -> None:
    """Generate and verify the partition before creating an archive.

    Args:
        source: Snapshot collision STL in metres.
        output: New local archive for the simulation.

    Raises:
        ValueError: Input identity, volume conservation or output geometry differs.
        FileExistsError: The output already exists.
    """
    if file_hash(source) != PALM_SHA256:
        raise ValueError("Expected the validated right palm collision STL")
    mesh = trimesh.load(source, force="mesh")
    solid = manifold3d.Manifold(
        manifold3d.Mesh64(vert_properties=np.array(mesh.vertices * 1000), tri_verts=np.array(mesh.faces, np.uint64))
    )
    parts, volumes = zip(*_split(solid))
    if not np.isclose(sum(volumes), mesh.volume * 1e9, atol=1e-6, rtol=1e-10):
        raise ValueError("Right palm partition lost volume")
    verify_hulls(list(parts))
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("xb") as stream:
        np.savez(stream, *parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    args = parser.parse_args()
    build(resolve_from_root(args.source, "asset"), resolve_from_root(args.output, "output"))
