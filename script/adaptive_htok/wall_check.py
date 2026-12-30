"""Cup-local X ray intersections for every sampled pad hull vertex."""

import os
import csv
from pathlib import Path
import numpy as np
import mujoco as mj
from frames import Run, folder
from scipy.spatial import ConvexHull

root = Path(os.environ["HTOK_ROOT"])


def check(r: Run, source: Path) -> list:
    m = mj.MjModel.from_binary_path(str(source / "scene.mjb"))
    with np.load(source / "native.npz") as z:
        R = z["xmat"][:, 98].reshape(-1, 3, 3)
        origin = z["xpos"][:, 98]
        T = z["geom_xmat"]
        P = z["geom_xpos"]
    assert m.body(98).name == "object"

    def local(g):
        mesh = m.geom_dataid[g]
        i = m.mesh_vertadr[mesh]
        v = m.mesh_vert[i : i + m.mesh_vertnum[mesh]].astype(float)
        h = m.mesh_faceadr[mesh]
        face = m.mesh_face[h : h + m.mesh_facenum[mesh]]
        return v, face

    def project(g, v, idx):
        return (
            (v @ T[idx, g].reshape(-1, 3, 3).transpose(0, 2, 1) + (P[idx, g] - origin[idx])[:, None, :]) @ R[idx]
        ) * 1000

    mug, faces = local(145)
    tri = project(145, mug, slice(0, 1))[0][faces]
    v, _ = local(121)
    ids = ConvexHull(v).vertices
    assert 747 in ids
    pos = project(121, v[ids], slice(r.lift, None))
    xyz = pos.reshape(-1, 3)
    p, q, s = tri.transpose(1, 0, 2)
    a, b = q - p, s - p
    det = a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1]
    iy, iz = np.floor(xyz[:, 1:].T / 2).astype(int)
    bucket = iy * 1000 + iz
    sort = np.argsort(bucket)
    groups, starts = np.unique(bucket[sort], return_index=True)
    low = tri.min(axis=1)
    high = tri.max(axis=1)
    inner = np.full(len(xyz), np.nan)
    outer = inner.copy()
    for start, end in zip(starts, np.r_[starts[1:], len(sort)]):
        ii = sort[start:end]
        y, z = xyz[ii, 1:].T
        possible = (
            (abs(det) > 1e-10)
            & (high[:, 0] > 0)
            & (high[:, 1] >= min(y))
            & (low[:, 1] <= max(y))
            & (high[:, 2] >= min(z))
            & (low[:, 2] <= max(z))
        )
        ray = []
        for j in np.flatnonzero(possible):
            dy, dz = y - p[j, 1], z - p[j, 2]
            u = (dy * b[j, 2] - dz * b[j, 1]) / det[j]
            w = (dz * a[j, 1] - dy * a[j, 2]) / det[j]
            x = p[j, 0] + u * a[j, 0] + w * b[j, 0]
            ray.append(np.where((u >= 0) & (w >= 0) & (w + u <= 1) & (x > 0), x, np.nan))
        if not ray:
            continue
        ray = np.sort(np.stack(ray), axis=0)
        ok = np.isfinite(ray).sum(axis=0) == 2
        if ok.any():
            inner[ii[ok]] = ray[0, ok]
            outer[ii[ok]] = ray[1, ok]
    margin = (xyz[:, 0] - inner).reshape(pos.shape[:2])
    rows = []
    for i, vals in enumerate(margin):
        j = int(np.nanargmin(vals)) if np.isfinite(vals).any() else 0
        k = i * len(ids) + j
        vertex = int(np.flatnonzero(ids == 747)[0])
        rows.append(
            dict(
                group=r.group,
                frame=r.lift + i,
                lift_ms=i * 4,
                sampled=len(ids),
                two_hits=int(np.isfinite(vals).sum()),
                inner_crossings=int(sum(vals < 0)),
                min_clearance_mm=vals[j],
                vertex=int(ids[j]),
                x=xyz[k, 0],
                y=xyz[k, 1],
                z=xyz[k, 2],
                inner=inner[k],
                outer=outer[k],
                v747_margin=vals[vertex],
            )
        )
    print(
        r.group, len(rows), len(ids), np.nanmin(margin), np.nanmin(margin[:126]), np.isfinite(margin).mean(), flush=True
    )
    return rows


def main() -> None:
    rows = []
    for g in "EHIJK":
        path = folder(
            root if g != "E" else root.parents[1] / "adaptive_contact_diagnosis/E_c0249_800_20261221_142239/run",
            "c0249",
            800,
            g,
        )
        rows.extend(check(Run(path), path))
    with (root / "wall.csv").open("w") as s:
        w = csv.DictWriter(s, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
