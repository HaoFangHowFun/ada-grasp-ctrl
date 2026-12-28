"""Read-only verification of the approved archive and the published Palm187 matrix."""

import csv
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import mujoco as mj


def read(p: Path) -> dict:
    return json.loads(p.read_text())


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(p: Path, expected: str) -> None:
    if sha(p) != expected:
        raise ValueError(f"Checksum mismatch: {p}")


def verify_files(folder: Path, done: dict) -> None:
    if set(done["sha256"]) != {f.name for f in folder.iterdir() if f.is_file()} - {"done.json"}:
        raise ValueError(f"Unexpected file set: {folder}")
    for f, h in done["sha256"].items():
        check(folder / f, h)


def inputs(b: Path) -> dict:
    check(b / "baselines/environment.json", "1f876bb620bec60bfd16c6dc5aa33488704d732805e5b12ea14f5aa6dd9e2dbb")
    env = read(b / "baselines/environment.json")
    check(b / "contract.json", env["contract"])
    check(b / "matrix.json", "5260da8113d96162774b0d7bea80747d0f6560416eb00f7ae50f13e57b813a05")
    check(b / "summary_600.csv", "1e3835bb699578ed2dcb6692678b816d238a804372072b53cdb1ffea1146a0a7")
    check(b / "models/palm187.npz", env["palm_sha256"])
    check(b / "dependencies.txt", env["environment"])
    for name, h in read(b / "contract.json")["tools"].items():
        check(b / "tools" / name, h)
    for key, h in env["models"].items():
        check(b / "models" / (key + ".mjb"), h)
    r = b / "review"
    check(r / "SHA256SUMS", "5a94c556eea1f06bf838bbfc1ca931a96373e092508e383d058a0553167414b6")
    for line in (r / "SHA256SUMS").read_text().splitlines():
        h, f = line.split("  ", 1)
        check(r / f, h)
    return env


def audit(b: Path) -> dict:
    """Verify all files and measure historical sliding friction by contact pair."""
    env = inputs(b)
    check(b / "ANALYSIS.sha256", "c28e46c7e6f45d32ba3f81847c3fcf48bbd33a6ff39274d3daae068f2b75adec")
    for line in (b / "ANALYSIS.sha256").read_text().splitlines():
        h, f = line.split("  ", 1)
        check(b / f, h)
    matrix = read(b / "matrix.json")
    assert len(matrix) == len({r["id"] for r in matrix}) == 600
    assert {i.name for i in (b / "cases").iterdir()} == {r["id"] for r in matrix}
    with (b / "summary_600.csv").open() as f:
        summary = {i["id"]: i for i in csv.DictReader(f)}
    masks = {}
    for key in env["models"]:
        m = mj.MjModel.from_binary_path(str(b / "models" / (key + ".mjb")))
        obj = m.geom_bodyid == m.body("object").id
        hand = np.array([m.body(i).name.startswith("right_") for i in m.geom_bodyid])
        masks[key] = (obj, hand)
        assert np.all(m.geom_friction[(m.geom_contype | m.geom_conaffinity) != 0, 0] == 0.8)

    def trial(row: dict) -> dict:
        name = row["id"]
        root = b / "cases" / name
        check(root / "done.json", summary[name]["done_sha256"])
        done = read(root / "done.json")
        assert done["contract"] == env["contract"] and done["id"] == name
        verify_files(root, done)
        case = read(root / "case.json")
        assert case["plan"] == row["plan"] and case["pre"] == summary[name]["pre"]
        obj, hand = masks[row["key"]]
        with np.load(root / "contacts.npz") as z:
            geom = z["geom"]
            mask = obj[geom].any(axis=1) & hand[geom].any(axis=1)
            mu = z["friction"][:, :2]
            assert (mu[mask] == 0.5).all() and (mu[~mask] == 0.8).all(), name
        return dict(id=name, hand_object=int(mask.sum()), other=int((~mask).sum()), files=len(done["sha256"]))

    with ThreadPoolExecutor(5) as pool:
        rows = list(pool.map(trial, matrix))
    return dict(
        rows=rows,
        files=sum(i["files"] for i in rows),
        hand_mu=0.5,
        other_mu=0.8,
        hand_contacts=sum(i["hand_object"] for i in rows),
        other_contacts=sum(i["other"] for i in rows),
    )
