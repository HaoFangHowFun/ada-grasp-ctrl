"""Extract compact windows that keep original frame and tick identifiers."""

from pathlib import Path
import os
import csv
import json
import shutil
import re
import numpy as np
from frames import Run, folder
from adaptive_contact_sweep import sha

root = Path(os.environ["HTOK_ROOT"])
base = root.parents[1] / "adaptive_mpc_atog/20261221_125057"


def extract(r: Run, events: list) -> None:
    dest = root / "examples" / f"{r.info['pose']}_{r.info['mass']}_{r.group}"
    dest.mkdir(parents=True, exist_ok=True)
    centers = {"lift": r.lift, "force": int(r.f["grip"].argmax())}
    with np.load(r.path / "geometry_stats.npz") as g:
        centers["penetration"] = int(g["hand"].argmax())
    for key, column in [("loss", "start"), ("trigger", "first_trigger"), ("return", "post_reacquired")]:
        valid = [int(e[column]) for e in events if e["run_id"] == r.info["run_id"] and e[column] != "NA"]
        if valid:
            centers[key] = min(valid)
    if r.reject is not None:
        centers["reject"] = r.reject
    want = np.unique(
        np.concatenate([np.arange(max(0, i - 30), min(i + 31, r.end + 1)) for i in centers.values() if i is not None])
    )
    (dest / "centers.json").write_text(json.dumps(centers, indent=2))
    for f in ["model.json", "ready.json", "memory.json", "ticks.jsonl", "events.json"]:
        shutil.copyfile(r.path / f, dest / f)
    with np.load(r.path / "native.npz") as z:
        off = z["offsets"]
        ids = np.concatenate([np.arange(off[i], off[i + 1]) for i in want])
        info = {
            k: z[k][want]
            for k in "start end q0 v0 qpos qvel ctrl qacc xfrc_applied geom_xpos geom_xmat xpos xmat xipos".split()
        }
        info.update({k: z[k][ids] for k in "geom pos frame wrench dist cid track".split()})
        np.savez_compressed(dest / "window.npz", frame_id=want, offsets=np.r_[0, np.cumsum(np.diff(off)[want])], **info)
    np.savez_compressed(dest / "replay_window.npz", frame_id=want, **{k: v[want] for k, v in r.f.items()})
    for j in sorted(set(r.ids[want])):
        if j >= 0:
            shutil.copyfile(r.path / "matrices" / f"{j:03}.npz", dest / f"{j:03}.npz")


def browser() -> None:
    evidence = json.loads((root / "browser_evidence.json").read_text())
    r = Run(folder(root, "c0249", 800, "I"))
    ds = {int(t["tick"]): t for t in csv.DictReader((root / "decisions.csv").open()) if t["run_id"] == r.info["run_id"]}
    fs = {
        int(t["frame"]): t for t in csv.DictReader((root / "force_trace.csv").open()) if t["run_id"] == r.info["run_id"]
    }
    out = []
    for rid, frame, j, txt in evidence:
        if frame not in [1200, 1201, 1225, 1250, 1550] or any(q["frame"] == frame for q in out):
            continue
        d = ds[j]
        val = [
            float(re.search(p, txt)[1])
            for p in [
                r"Target Squeeze Force Soft ×[0-9.]+ ([0-9.]+)",
                r"Predicted ([0-9.]+)",
                r"Actual ([0-9.]+)",
                r"Depth ([0-9.]+)",
            ]
        ]
        true = [float(d["target"]), float(d["pred"]), float(fs[frame]["actual_n"]), float(fs[frame]["hand_mm"])]
        err = np.abs(np.array(val) - true)
        assert np.all(err <= [0.005001] * 3 + [0.000501]) and r.ids[frame] == j
        with np.load(r.path / "matrices" / f"{j:03}.npz") as z:
            np.testing.assert_allclose(
                true[:3], [float(z["floor"]), sum(z["prediction"][::3]), r.f["grip"][frame]], atol=1e-8
            )
        out.append(
            dict(
                run_id=rid,
                frame=frame,
                tick=j,
                hud=val,
                raw=true,
                err_target=err[0],
                err_pred=err[1],
                err_actual=err[2],
                err_mm=err[3],
            )
        )
    assert len(out) >= 4
    with (root / "hud_checks.csv").open("w") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(
        "browser",
        len(out),
        max(max(q["err_actual"], q["err_pred"], q["err_target"]) for q in out),
        max(q["err_mm"] for q in out),
    )


def main() -> None:
    events = list(csv.DictReader((root / "recontact.csv").open()))
    for pose, mass, groups in [
        ("c0249", 800, "HIJK"),
        ("c0263", 600, "IK"),
        ("c0255", 400, "HIJK"),
        ("c0255", 800, "I"),
    ]:
        for g in groups:
            extract(Run(folder(root, pose, mass, g)), events)
    e = folder(base, "c0249", 800, "E") / "matrices/050.npz"
    shutil.copyfile(e, root / "examples/E_050.npz")
    shutil.copyfile(base / "trials.csv", root / "historical_trials.csv")
    rows = list(csv.DictReader((root / "raw_index.csv").open()))
    by_run = {x["run_id"]: x for x in csv.DictReader((root / "audit.csv").open())}
    for row in rows:
        item = by_run[row["run_id"]]
        x = Path(row["run_path"])
        row.update(
            exit_code=int(int(row["rejected"]) > 0),
            model_sha=sha(x / "model.json"),
            **{k: v for k, v in item.items() if k.endswith("_sha")},
        )
    with (root / "raw_index.csv").open("w") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    browser()


if __name__ == "__main__":
    main()
