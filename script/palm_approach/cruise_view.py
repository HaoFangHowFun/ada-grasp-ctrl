"""Local, read-only paired replay. Publish the current clocks exclusively."""

from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import gzip
import json
import struct
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
import trimesh

from .cruise_metrics import speeds, statistics
from .cruise_geometry import ROOT, METHODS, PathData, read, checked, augmented

ROWS = {v["candidate"]: v for v in read(ROOT / "population.json")}


def packet(meta: dict, arrays: list) -> bytes:
    header = json.dumps(meta, default=lambda v: v.tolist(), allow_nan=False).encode()
    header += b" " * (-len(header) % 4)
    return gzip.compress(
        struct.pack("<I", len(header)) + header + b"".join(a.tobytes() for a in arrays), compresslevel=2
    )


def visible(m: mj.MjModel) -> list:
    return [m.geom(j) for j in range(m.ngeom) if m.geom_group[j] in (1, 2) and m.geom_rgba[j, 3] > 0]


@lru_cache(10)
def mesh(key: str) -> bytes:
    m = augmented(next(r for r in ROWS.values() if r["key"] == key)).sim.model
    meshes = []
    arrays = []
    for g in visible(m):
        if g.type[0] == mj.mjtGeom.mjGEOM_BOX:
            shape = trimesh.creation.box(2 * g.size)
        else:
            part = m.mesh(g.dataid[0])
            i, j = part.vertadr[0], part.faceadr[0]
            shape = trimesh.Trimesh(
                m.mesh_vert[i : i + part.vertnum[0]], m.mesh_face[j : j + part.facenum[0]], process=False
            )
        rot = Rotation.from_quat(g.quat, scalar_first=True)
        points = rot.apply(shape.vertices) + g.pos
        normals = rot.apply(shape.vertex_normals)
        name = m.body(g.bodyid[0]).name
        color = [0.79, 0.84, 0.89] if "left" in name else [0.86, 0.91, 0.96] if "_J" in name else [0.24, 0.33, 0.44]
        if "object" == name:
            color = [1.0, 0.60, 0.20]
        if "table" in g.name:
            color = [0.50, 0.62, 0.71]
        if (
            "hand" in name
            or "thumb" in name
            or "index" in name
            or "ring" in name
            or "pinky" in name
            or "middle" in name
        ):
            color = [0.34, 0.45, 0.56] if "left" in name else [0.10, 0.51, 0.59]
        meshes.append([len(points), shape.faces.size, color, name])
        arrays.extend([np.column_stack([points, normals]).astype("<f4"), np.asarray(shape.faces, dtype="<u4")])
    return packet(dict(meshes=meshes), arrays)


@lru_cache(8)
def data(name: str) -> bytes:
    row = ROWS[name]
    p = PathData(row)
    scene = augmented(row)
    m, d = scene.sim.model, scene.sim.data
    ids = np.array([g.bodyid[0] for g in visible(m)])
    tracks = []
    arrays = []
    for method in METHODS:
        folder = ROOT / method
        plan = folder / "plans" / name
        meta = read(plan / "plan.json")
        root = folder / "trials" / (name + "_100")
        done = read(root / "done.json")
        with np.load(checked(root / "replay.npz", done["sha256"]["replay.npz"])) as z:
            q, t, w, ref = (z[k] for k in ("qpos", "time_s", "wrist", "ref_wrist"))
        t = t - t[0]
        v = speeds(w, t)
        vc = meta["mean_ref"]
        n = len(t)
        stats = statistics(v, t, meta["lo"], meta["hi"], vc)
        with np.load(checked(plan / "ref.npz", done["trajectory"])) as f:
            progress = np.pad(f["s"] / p.end, (0, max(0, n - len(f["s"]))), mode="edge")[:n]
        tracks.append(
            dict(
                n=n,
                release=meta["reference_s"],
                via=meta["via_s"],
                lo=meta["lo"],
                hi=meta["hi"],
                vc=vc,
                passed=done["row"]["handoff"],
                **stats,
            )
        )
        state = np.empty((n, len(ids), 7), "<f4")
        for i, pt in enumerate(q):
            d.qpos[:] = pt
            mj.mj_kinematics(m, d)
            state[i, :, :3] = d.xpos[ids]
            state[i, :, 3:] = d.xquat[ids]
        arrays.extend([np.array([t, progress, v, speeds(ref, t)], dtype="<f4"), state])
    return packet(
        dict(key=row["key"], tracks=tracks, parts=len(ids), start=p.lo / p.end, stop=p.hi / p.end, via=p.via / p.end),
        arrays,
    )


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        typ = "application/octet-stream"
        zipped = True
        if path == "/":
            typ = "text/html; charset=utf-8"
            content = Path(__file__).with_name("cruise.html").read_bytes()
            zipped = False
        elif path == "/list":
            content = json.dumps(
                dict(ids=list(ROWS), ready=[k for k in ROWS if (ROOT / "pairs" / (k + ".json")).exists()])
            ).encode()
            typ = "application/json"
            zipped = False
        elif path.startswith("/pair/") and path[6:] in ROWS and (ROOT / "pairs" / (path[6:] + ".json")).exists():
            content = data(path[6:])
        elif path.startswith("/mesh/") and path[6:] in {v["key"] for v in ROWS.values()}:
            content = mesh(path[6:])
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", typ)
        self.send_header("Content-Length", str(len(content)))
        if zipped:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(content)
        except (BrokenPipeError, ConnectionResetError):
            return


if __name__ == "__main__":
    print("Prepared", len(mesh("book")))
    ThreadingHTTPServer(("127.0.0.1", 8089), Handler).serve_forever()
