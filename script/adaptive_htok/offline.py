"""Check the portable samples using only Python, NumPy and the extracted handoff."""

from pathlib import Path
import csv
import json
import hashlib
import numpy as np

root = Path(__file__).resolve().parent.parent


def verify() -> None:
    for line in (root / "SHA256SUMS").read_text().splitlines():
        expected, path = line.split("  ", 1)
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == expected, path
    rows = list(csv.DictReader((root / "trials.csv").open()))
    assert len({(r["group"], r["pose"], r["mass"]) for r in rows}) == 60
    for g in "HIJK":
        sample = [x for x in rows if x["group"] == g]
        print(g, sum(x["clean"] == "True" for x in sample), "/", len(sample))
    for path in sorted((root / "examples").glob("*/window.npz")):
        with np.load(path) as data, np.load(path.with_name("replay_window.npz")) as replay:
            np.testing.assert_array_equal(data["frame_id"], replay["frame_id"])
            md = json.loads(path.with_name("model.json").read_text())
            np.testing.assert_array_equal(data["qpos"], replay["qpos"])
            np.testing.assert_allclose(data["ctrl"][:, md["actuator"]], replay["command"], atol=1e-10)
            a, b = data["geom"].T
            pick = ((a >= 145) & (b >= 2) & (b < 144)) | ((b >= 145) & (a >= 2) & (a < 144))
            force = data["wrench"][:, :3]
            pick &= force[:, 0] > 1e-6
            world = np.einsum("ij,ijk->ik", force, data["frame"].reshape(-1, 3, 3)) * np.where(b >= 145, 1, -1)[:, None]
            ids = np.repeat(np.arange(len(data["frame_id"])), np.diff(data["offsets"]))
            for actual, label in [(force[:, 0], "grip"), (world[:, 2], "hand_fz")]:
                sums = np.bincount(ids[pick], weights=actual[pick], minlength=len(data["frame_id"]))
                np.testing.assert_allclose(sums, replay[label], atol=1e-9)
            print(path.parent.name, len(data["frame_id"]), "frames verified")


if __name__ == "__main__":
    verify()
