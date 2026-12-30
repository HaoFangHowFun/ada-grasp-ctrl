"""Compare raw observations through the first policy difference."""

import os
import csv
from pathlib import Path
import numpy as np
from frames import Run, folder, POSES, GROUPS
from adaptive_contact_sweep import sha

root = Path(os.environ["HTOK_ROOT"])


def verify() -> None:
    out = []
    for p in POSES:
        for m in [400, 600, 800]:
            paths = [folder(root, p, m, g) for g in GROUPS]
            runs = {r.group: r for r in [Run(path) for path in paths if (path / "ready.json").exists()]}
            if not runs:
                continue
            a = runs["I"]
            for g, b in runs.items():
                if g == "I":
                    continue
                assert a.info["reset"] == b.info["reset"] and a.md == b.md
                assert a.lift == b.lift
                trigger = next(
                    (
                        int(i)
                        for i, t in zip(b.starts, b.ticks)
                        if any(row["triggered"] for row in t.get("digits", {}).values())
                    ),
                    None,
                )
                bound = trigger if g == "K" else b.lift
                if bound is None:
                    assert a.end == b.end
                n = bound if bound is not None else b.end
                for k in a.f:
                    np.testing.assert_array_equal(a.f[k][: n + 1], b.f[k][: n + 1], err_msg=str((p, m, g, k)))
                np.testing.assert_array_equal(a.points[: a.offsets[n + 1]], b.points[: b.offsets[n + 1]])
                for i, t in zip(b.starts, b.ticks):
                    if i > n:
                        break
                    z = a.ticks[t["tick_id"]]
                    for k in ["time_s", "measured", "tracks", "finger", "phase", "fz", "stage"]:
                        assert t[k] == z[k], (k, i, g)
                    if i < n:
                        assert t["cmd"] == z["cmd"]
                    if i == n:
                        with (
                            np.load(a.path / "matrices" / f"{t['tick_id']:03}.npz") as left,
                            np.load(b.path / "matrices" / f"{t['tick_id']:03}.npz") as r,
                        ):
                            for k in "qd q previous frame point f seed B".split():
                                np.testing.assert_array_equal(left[k], r[k])

                def normalized(r):
                    return (r.path / "scene.mjb").read_bytes().replace(str(r.path).encode(), b"TRIAL")

                assert normalized(a) == normalized(b)
                rec = dict(
                    run=b.info["run_id"],
                    reference=a.info["run_id"],
                    lift=b.lift,
                    trigger=trigger,
                    boundary=n,
                    max_err=0,
                    fields=len(a.f),
                    model_hash=sha(b.path / "model.json"),
                    scene_normalized_equal=True,
                    raw_scene_equal=sha(a.path / "scene.mjb") == sha(b.path / "scene.mjb"),
                )
                print(rec, flush=True)
                out.append(rec)
    with (root / "prelift.csv").open("w") as s:
        w = csv.DictWriter(s, list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    verify()
