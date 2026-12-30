"""Independently audit the matrices actually delivered to SLSQP."""

import csv
import os
from pathlib import Path
import numpy as np
from frames import read, Run
from check import numerical
from control import parts, problem, WEIGHTS
from adaptive_contact_sweep import sha


def audit() -> None:
    root = Path(os.environ["HTOK_ROOT"])
    manifest = read(root / "manifest.json")
    for name, expected in manifest["settings"]["code"].items():
        assert sha(Path(__file__).with_name(name)) == expected
    assert len(manifest["rows"]) == 60 and len({x["run_id"] for x in manifest["rows"]}) == 60
    grads = set()
    out = []
    for row in manifest["rows"]:
        r = Run(Path(row["run_path"]))
        errors = []
        last = None
        arms = set()
        speed = 0
        diffs = []
        for k, t in enumerate(r.ticks):
            with np.load(r.path / "matrices" / f"{k:03}.npz") as z:
                if last is not None:
                    np.testing.assert_allclose(z["previous"], last, atol=1e-12, rtol=0)
                last = z["applied"]
                speed = max(speed, np.max(np.abs(last[6:])))
                assert speed <= 0.2 + 1e-8 and z["ftol"] == 1e-6 and z["maxiter"] == 200
                if not z["accepted"]:
                    assert t["predicted_n"] is None and not np.any(last)
                assert not t["clipped"]
                if t["stage"] == 1:
                    continue
                carry = t["stage"] == 3
                assert z["wf"] == (WEIGHTS[r.group] if carry else 0)
                np.testing.assert_array_equal(z["W"], [1, 1, int(not carry), 1, 1, 1])
                np.testing.assert_array_equal(z["velocity_mask"], z["contact_jac"].any(axis=0))
                np.testing.assert_array_equal(z["position_mask"][6:], z["velocity_mask"][6:])
                np.testing.assert_array_equal(z["jn"], z["contact_jac"][::3, 6:])
                arms.update(np.flatnonzero(z["velocity_mask"][:6]).tolist())
                if len(z["f"]):
                    R = z["rot"]
                    axes = R @ z["frame"]
                    arm = (z["point"] - z["com"]) @ R.T
                    expected = np.cross(arm[:, None, :], axes.transpose(0, 2, 1)).transpose(0, 2, 1)
                    np.testing.assert_allclose(z["G"][3:], np.hstack(expected) * 100, atol=1e-10)
                if not carry:
                    assert t["mode"] == ("=" if len(z["f"]) else None)
                else:
                    assert t["mode"] == "Soft" and not z["minimum"].any()
                    diff = z["ref"][6:] - t["held"]
                    diffs.append(np.max(np.abs(diff)))
                    if r.group != "K":
                        assert not np.any(diff)
                    for name, digit in t["digits"].items():
                        ix = [i for i, n in enumerate(r.md["names"][34:]) if n.split("_")[1] == name]
                        np.testing.assert_allclose(diff[ix], digit["ref_delta"], atol=1e-12)
                        if np.any(diff[ix]):
                            assert (
                                digit["eligible"] and digit["lost_s"] >= 0.1 - 1e-8 and digit["ratio_cmd"] <= 2 + 1e-10
                            )
                errors.append(abs(sum(t["costs"].values()) - t["solver"]["fun"]))
                if t["predicted_n"] is None:
                    continue
                label = (
                    "Stage 2"
                    if not carry
                    else "Lift"
                    if t["phase"] == "lift" and t["target"] > t["predicted_n"] + 0.01
                    else "Hold"
                    if t["phase"] == "hold" and t["target"] < t["predicted_n"] - 0.01
                    else None
                )
                if label and label not in grads:
                    v = dict(z)
                    args = problem(v, r.group)
                    np.testing.assert_allclose(args["jacobian"](v["candidate"]), v["candidate_gradient"], atol=1e-9)
                    np.testing.assert_allclose(sum(parts(v, v["candidate"]).values()), t["solver"]["fun"], atol=1e-8)
                    numerical(v, r.group, label + " " + r.info["run_id"] + " " + str(k))
                    grads.add(label)
        assert max(errors) < 1e-6
        out.append(
            dict(
                run_id=row["run_id"],
                ticks=len(r.ticks),
                max_cost_error=max(errors),
                max_speed_step=speed,
                arm_mask=sorted(arms),
                max_ref_delta=max(diffs, default=None),
                rejected=row["rejected"],
                replay_sha=sha(r.path / "replay.npz"),
                native_sha=sha(r.path / "native.npz"),
                scene_sha=sha(r.path / "scene.mjb"),
            )
        )
    assert len(grads) == 3
    with (root / "audit.csv").open("w") as file:
        w = csv.DictWriter(file, list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(
        "PASS",
        len(out),
        "trials",
        sum(x["ticks"] for x in out),
        "ticks",
        "max cost error",
        max(x["max_cost_error"] for x in out),
    )


if __name__ == "__main__":
    audit()
