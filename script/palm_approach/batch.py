"""Plan, independently revalidate, publish atomically and guard the dynamic batch."""

import os
import csv
import hashlib
import json
import time
import traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from ada_grasp_ctrl.motion_planning.palm_approach import (
    Geometry,
    check,
    search,
    diagnostic,
    Rejected,
    V,
    ACC,
    JERK,
    DT,
    EPS,
    CHANNELS,
)
from .frozen import BY_ID, OUT, ROWS, AUDIT, MASSES, NAMES, FrozenScene, checked, read, save

from ada_grasp_ctrl.motion_planning import continuous_approach as a1

A1 = os.getenv("PALM_APPROACH") == "A1"
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src/ada_grasp_ctrl"
CONFIG = dict(
    seed=187,
    workers=7,
    dt=DT,
    vel_rad_s=V.tolist(),
    acc=ACC.tolist(),
    jerk=JERK.tolist(),
    eps_m=EPS,
    offsets_mm=[30, 40, 50],
    terminal_mm=30,
    terminal_mm_s=100,
    penetration_mm=2,
    validation_step_rad=0.01,
    channels=CHANNELS,
    rrt_trials=4,
    rrt_iterations=1200,
    rrt_wall_s=12,
    detour_ratio=1.5,
)


if A1:
    CONFIG.pop("offsets_mm")
    CONFIG.pop("terminal_mm")
    CONFIG.update(mode="A1", rrt_trials=a1.OPTIONS["rrt_attempts"], local=a1.OPTIONS)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def signature():
    src = [
        SRC / x
        for x in (
            "motion_planning/palm_approach.py",
            "motion_planning/placement_collision.py",
            "motion_planning/rrt_connect.py",
            "robot_environment/model.py",
            "robot_environment/kinematics.py",
            "robot_environment/simulation.py",
            "pipeline/simulation_plan.py",
            "pipeline/simulation_executor.py",
            "pipeline/simulation_approach.py",
            "pipeline/bimanual_placement.py",
        )
    ]
    files = [*src, Path(__file__), Path(__file__).with_name("frozen.py"), AUDIT / "pairing_200.csv"]
    if A1:
        files.append(SRC / "motion_planning/continuous_approach.py")
    return hashlib.sha256((json.dumps(CONFIG, sort_keys=True) + "".join(map(digest, files))).encode()).hexdigest()


def table(name, rows):
    path = OUT / name
    tmp = path.with_suffix(".partial")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def archive(data, path):
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, **data)
    path.with_suffix(".tmp").replace(path)
    return digest(path)


def one(name, sig):
    root = OUT / "plans" / name
    root.mkdir(exist_ok=True)
    seed = CONFIG["seed"] + NAMES.index(name) * 100
    first = BY_ID[name + "_100"]
    g = Geometry(FrozenScene(first))
    g.scene.check_support()
    planner = a1.search if A1 else search
    row, data = planner(g, seed)
    row.update(candidate=name, key=first["key"], seed=seed, signature=sig, plan=first["plan"])
    row["sha256"] = archive(data, root / "ref.npz")
    val = []
    for mass in MASSES:
        r = BY_ID[name + "_" + str(mass)]
        assert all(
            first[k] == r[k]
            for k in (
                "pre_q",
                "grasp_q",
                "squeeze_q",
                "plan",
                "asset",
                "model",
                "filters",
                "robot",
                "table",
                "calibration",
            )
        )
        scene = FrozenScene(r)
        scene.check_support()
        geo = Geometry(scene)
        v = dict(
            candidate=name,
            key=r["key"],
            mass_g=mass,
            fingerprint=r["fingerprint"],
            model=r["model"],
            reset=r["reset"],
            plan=r["plan"],
            trajectory=row["sha256"],
            signature=sig,
            status="fail",
            replanned=0,
            error="",
            file="ref.npz",
        )
        if row["status"] == "pass":
            try:
                with np.load(root / "ref.npz") as a:
                    info, _ = a1.certify(geo, a) if A1 else check(geo, a["q"], int(a["bound"]), int(a["outer"]))
                v.update(info, status="pass")
            except Rejected as e:
                v.update(replanned=1, shared_failure=str(e))
                alt, y = planner(geo, seed + mass)
                f = f"ref_{mass}.npz"
                v.update(trajectory=archive(y, root / f), file=f, error=alt["error"])
                save(root / f"attempt_{mass}.json", alt)
                if alt["status"] == "pass":
                    info, _ = a1.certify(geo, y) if A1 else check(geo, y["q"], y["bound"], y["outer"])
                    v.update(info, status="pass")
        else:
            if A1:
                diag = data
                detail = dict(boundary_mm=0.0)
                error = row["error"]
            else:
                _, diag, detail, error = diagnostic(geo, 30)
            v.update(detail, error=error or row["error"])
            f = f"diagnostic_{mass}.npz"
            v.update(trajectory=archive(diag, root / f), file=f)
        v["queries"] = geo.calls
        val.append(v)
    row["conditions_pass"] = sum(v["status"] == "pass" for v in val)
    save(root / "result.json", dict(plan=row, validation=val))
    return name, row["status"], row.get("method"), row["error"], row["conditions_pass"], round(row["wall_s"], 3)


def validate_inputs():
    baseline = Path(ROWS[0]["model_path"]).parents[3]
    for file, group in [("position", "LA06x3"), ("closing", "C")]:
        with (baseline / f"palm187_{file}_speed/analysis/raw_index.csv").open() as f:
            hits = [r for r in csv.DictReader(f) if r["group"] == group]
        ix = {r["fingerprint"]: r for r in hits}
        assert len(ix) == len(hits) == 200
        for r in ROWS:
            assert all(
                ix[r["fingerprint"]][k] == r[k]
                for k in ("candidate", "key", "mass_g", "reset", "pre", "plan", "path", "done_sha256")
            )
    assert [sum(int(r["v5_clean"]) for r in ROWS if int(r["mass_g"]) == m) for m in MASSES] == [48, 44, 40, 35]


def collect(sig, final=False):
    plans = []
    validation = []
    pending = []
    for name in NAMES:
        folder = OUT / "plans" / name
        path = folder / "result.json"
        if not path.exists() or read(path)["plan"]["signature"] != sig:
            pending.append(name)
            continue
        p = read(path)
        row = dict(p["plan"])
        assert row["candidate"] == name
        checked(folder / "ref.npz", row["sha256"])
        row["attempt_count"] = len(row["attempts"])
        row["attempts"] = json.dumps(row["attempts"], ensure_ascii=False)
        plans.append(row)
        for v in p["validation"]:
            r = BY_ID[name + "_" + str(v["mass_g"])]
            assert v["signature"] == sig and v["fingerprint"] == r["fingerprint"] and v["candidate"] == name
            checked(folder / v["file"], v["trajectory"])
            validation.append(v)
    ok = sum(r["status"] == "pass" for r in plans)
    n = sum(r["status"] == "pass" for r in validation)
    gate = dict(
        signature=sig,
        unique_grasps=len(plans),
        conditions=len(validation),
        planned=ok,
        validated=n,
        initial_without_rrt=sum(r["initial_direct"] for r in plans),
        replanned=sum(v["replanned"] for v in validation),
        pending=pending,
        failed=[r["candidate"] for r in plans if r["status"] != "pass"],
        dynamic_allowed=False,
    )
    if plans:
        table("planning_50.csv", plans)
    if validation:
        table("validation_200.csv", validation)
    if final and not pending:
        assert (
            signature() == sig
            and len(plans) == 50
            and len(validation) == 200
            and len({r["fingerprint"] for r in validation}) == 200
        )
        gate["dynamic_allowed"] = ok == 50 and n == 200
        assert read(OUT / "config.json") == json.loads(json.dumps(CONFIG))
        gate["tables"] = {f: digest(OUT / f) for f in ["planning_50.csv", "validation_200.csv", "config.json"]}
        gate["results"] = {n: digest(OUT / "plans" / n / "result.json") for n in NAMES}
    save(OUT / "gate.json", gate)
    return gate


def run():
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions")
    start = time.perf_counter()
    sig = signature()
    save(OUT / "gate.json", dict(dynamic_allowed=False, signature=sig))
    validate_inputs()
    save(OUT / "config.json", CONFIG)
    pending = collect(sig)["pending"]
    if A1:
        prior = read(Path(os.environ["F"]) / "gate.json")["failed"]
        pending.sort(key=lambda n: n not in prior)
    if pending:
        with ProcessPoolExecutor(CONFIG["workers"]) as pool:
            tasks = {pool.submit(one, name, sig): name for name in pending}
            for t in as_completed(tasks):
                try:
                    print(t.result(), flush=True)
                except Exception:
                    traceback.print_exc()
                collect(sig)
    gate = collect(sig, True)
    print({k: v for k, v in gate.items() if k != "results"}, "elapsed", time.perf_counter() - start, flush=True)
    return 0 if gate["dynamic_allowed"] else 2


if __name__ == "__main__":
    raise SystemExit(run())
