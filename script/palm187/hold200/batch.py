"""Isolated, resumable Palm187 experiment. No changes to controller modules."""

import fcntl
import csv
import json
import sys
import traceback
from multiprocessing import get_context
from pathlib import Path
from collections import deque
from dataclasses import asdict, is_dataclass
import tempfile
import numpy as np
import mujoco as mj
from runner import ROOT, completed, case, digest, signature, write
from provenance import sha, read, check

OLD = ROOT.parent / "palm187_overgrip"
HIST = OLD / "output/palm187_min_target_01"
PRE = ROOT / "output/rotation_ablation_01"
D = ROOT / "output/palm187_hold200_01"
ARCH = ROOT.parent / "palm187_fb63f81/output/palm187_closing_speed"
sys.path.append(str(OLD / "script/palm187/min_target"))
from prepare import base, verify_scene, R, B  # noqa: E402
import trials  # noqa: E402


def plain(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (deque, list, tuple)):
        return [plain(i) for i in v]
    if is_dataclass(v):
        return plain(asdict(v))
    if isinstance(v, dict):
        return {str(k): plain(i) for k, i in v.items() if not callable(i)}
    return v


def snap(e):
    sim = e.sim
    spec = mj.mjtState.mjSTATE_INTEGRATION
    phys = np.empty(mj.mj_stateSize(sim.model, spec))
    mj.mj_getState(sim.model, sim.data, phys, spec)
    ep = e.mpc
    return dict(
        integration=phys,
        ctrl=sim.data.ctrl,
        command=sim.targets,
        qacc=sim.data.qacc,
        warmstart=sim.data.qacc_warmstart,
        solver=dict(
            index=ep.index,
            last_qd=ep.native.last_qd,
            previous=ep.previous_command,
            posture=ep.hand_posture_reference,
            ramp=vars(ep.native.ramp),
            delta=ep.controller.policy.last_delta_qpos_a,
        ),
        interpolation={
            k: getattr(e, k)
            for k in ["mpc_started", "mpc_next", "mpc_stage_began", "mpc_target", "mpc_anchor", "mpc_held"]
        },
        tracks=e.trial.tracks,
        memory=vars(ep.native.memory),
        events=e.trial.events,
        reference=e.plan["schedule"]["stages"][-2:],
    )


class Record(trials.Capture):
    consecutive = 0
    switched = False

    def frame(self, phase, nominal):
        super().frame(phase, nominal)
        if phase not in ("lift", "hold") or self.switched:
            return
        e = self.e
        table = e.recording.rows[-1]["table_contacts"]
        self.consecutive = 0 if table else self.consecutive + 1
        if self.consecutive != 25:
            return
        self.switched = True
        j = read(e.root / "case.json")
        group = j["group"]
        n = len(e.recording.rows) - 1
        state = plain(snap(e))
        write(
            e.root / "switch.json",
            dict(
                index=n,
                first=n - 24,
                S=e.trial.memory.slip,
                M=e.trial.memory.snapshot,
                time_s=e.sim.data.time,
                state=state,
                sha256=digest(state),
            ),
        )
        assert group == "B"
        reference = Path(j["paired_A"])
        # The 200-case archive has no switch.json. Verify archived physics now
        # and check the entire prefix and contact stream after atomic publication.
        assert n == j["confirm_frame"]
        with np.load(reference / "replay.npz") as z:
            for key in ["ctrl_full", "command", "qpos", "qvel", "warmstart", "qacc"]:
                np.testing.assert_array_equal(e.recording.rows[n][key], z[key][n])
        with np.load(reference / "replay.npz") as z:
            arms = z["command"][:, 28:34]
        fingers = e.sim.targets[34:56].copy()
        original = e.sim.set_target

        def applied(q, side):
            q = q.copy()
            ix = len(e.recording.rows)
            assert side == "right" and q.shape == (28,)
            if ix < len(arms):
                q[:6] = arms[ix]
            if group == "B":
                q[6:] = fingers
            return original(q, side=side)

        e.sim.set_target = applied


def worker(j):
    try:
        with tempfile.TemporaryDirectory(dir=D / "pending") as tmp:
            scene = base.scene_for(j["key"], j["mass_g"], Path(tmp))
            verify_scene(scene, j)
            np.testing.assert_array_equal(
                scene.sim.model.body("object").inertia,
                read((R / j["reset_path"]).parent / "metrics.json")["principal_inertia_kg_m2"],
            )
            trials.Capture = Record
            trials.run_case(scene, j, D)
    except Exception:
        return dict(id=j["id"], error=traceback.format_exc(), status="execution_error")


def frozen(name: str, data: object) -> None:
    file = D / name
    if file.exists():
        assert read(file) == data, name
    else:
        write(file, data)


def matrix() -> tuple:
    pinned = read(PRE / "source.json")
    for key, h in pinned.items():
        file = PRE / "source/run.py" if key == "script/palm187/ablation/run.py" else ROOT / key
        check(file if file.is_file() else OLD / key, h)
    src = dict(pinned, hold200=sha(Path(__file__)))
    with (ARCH / "analysis/raw_index.csv").open() as f:
        idx = {r["fingerprint"]: r for r in csv.DictReader(f) if r["group"] == "C"}
    old = {r["archived_id"]: r for r in read(PRE / "matrix.json") if r["group"] == "B" and r["mass_g"] != 200}
    manifest = []
    jobs = []
    for j in read(ARCH / "matrix.json"):
        if j["group"] != "C":
            continue
        p = case(ARCH, j)
        key = j["fingerprint"]
        r = idx[key]
        assert str(p) == r["path"] and key == signature(j)
        check(p / "done.json", r["done_sha256"])
        done = completed(ARCH, j)
        assert done and all(j[k] == r[k] for k in ["original", "plan", "pre", "reset", "initial_sha256", "candidate"])
        assert j["exp"] == dict(
            controller="load_adaptive",
            ratio=1.0,
            physical_mu=0.6,
            mpc_mu=0.6,
            torsion=0.02,
            unified_mu=True,
            overrides={"lift_posture_group": "E"},
        )
        assert j["closing"]["speed"] == 3 and not j["config"]["controller"]["hardware_enable"]
        assert not j.get("decay") and not j.get("excess_ratio")
        check(B / "models" / (j["key"] + ".mjb"), j["model"])
        check(Path(j["plan_path"]), j["plan"])
        check(R / j["reset_path"], j["reset"])
        plan = read(Path(j["plan_path"]))
        check(R / plan["reset_by_mass"][str(j["mass_g"])]["pregrasp"], j["pre"])
        assert [st["phase"] for st in plan["schedule"]["stages"]] == ["pregrasp", "grasp", "squeeze", "lift", "hold"]
        assert plan["reference_hz"] == 50 and plan["schedule"]["stages"][3]["segment_durations_s"] == [0.1] * 50
        assert plan["schedule"]["stages"][4]["duration_s"] == 2
        pair = f"{j['candidate']}_{j['mass_g']}"
        with np.load(p / "replay.npz") as z:
            phases = z["phase"]
            tt = z["table_contacts"]
            kk = np.flatnonzero(
                np.convolve((np.isin(phases, ["lift", "hold"]) & (tt == 0)).astype(int), np.ones(25), "valid") == 25
            )
            i = int(np.flatnonzero(phases == "lift")[0]) - 1
        n = int(kk[0] + 24) if len(kk) else None
        ent = dict(
            pair=pair,
            key=j["key"],
            candidate=j["candidate"],
            mass=j["mass_g"],
            A=str(p),
            A_id=key,
            initial=j["initial_sha256"],
            A_ok=int(done["clean"]),
            start=i,
            switch=n,
        )
        if n is None:
            assert not done["clean"]
            ent.update(B=str(p), B_id=None, mode="no_switch")
        elif key in old:
            v = old[key]
            bp = case(PRE, v)
            assert completed(PRE, v)
            assert all(
                j[t] == v[t]
                for t in [
                    "initial_sha256",
                    "exp",
                    "closing",
                    "model",
                    "config",
                    "pre",
                    "reset",
                    "plan",
                    "control",
                    "settings",
                ]
            )
            ent.update(B=str(bp), B_id=v["fingerprint"], mode="reuse")
        else:
            v = dict(
                j,
                id=pair + "_B",
                group="B",
                pair=pair,
                archived_id=key,
                paired_A=str(p),
                source=digest(src),
                confirm_frame=n,
            )
            v["fingerprint"] = signature(v)
            jobs.append(v)
            ent.update(B=str(case(D, v)), B_id=v["fingerprint"], mode="new")
        manifest.append(ent)
    assert len(manifest) == len(idx) == len(set(r["pair"] for r in manifest)) == 200
    assert sum(r["A_ok"] for r in manifest) == 167
    assert len(set(r["candidate"] for r in manifest)) == 50
    for key in set(r["key"] for r in manifest):
        for g in (100, 400, 600, 800):
            assert len({r["candidate"] for r in manifest if r["key"] == key and r["mass"] == g}) == 5
    frozen("source.json", src)
    frozen("matrix.json", manifest)
    frozen("jobs.json", jobs)
    frozen(
        "run_manifest.yaml",
        dict(
            base="7c90aba",
            source=digest(src),
            workers=8,
            seed=4,
            scope="simulation",
            conditions=200,
            confirm_frames=25,
            criteria="v5_clean",
            new=len(jobs),
            reuse=sum(r["mode"] == "reuse" for r in manifest),
            no_switch=sum(r["mode"] == "no_switch" for r in manifest),
        ),
    )
    print(read(D / "run_manifest.yaml"))
    return manifest, jobs


def validate(ent: dict) -> dict:
    a = Path(ent["A"])
    b = Path(ent["B"])
    tr = read(b / "trial.json")
    done = read(b / "done.json")
    assert ent["initial"] == tr["initial_sha256"] == read(a / "trial.json")["initial_sha256"]
    n = ent["switch"]
    info = dict(**ent, B_ok=int(tr["v5_clean"]), reason=tr["reason"], degraded=done["solver_degraded"])
    if n is None:
        return info
    sw = read(b / "switch.json")
    assert sw["index"] == n and sw["first"] == n - 24 and digest(sw["state"]) == sw["sha256"]
    assert done["fingerprint"] == ent["B_id"] and read(b / "case.json")["archived_id"] == ent["A_id"]
    with np.load(a / "replay.npz") as x, np.load(b / "replay.npz") as z:
        for k in x.files:
            np.testing.assert_array_equal(x[k][: n + 1], z[k][: n + 1], err_msg=k)
        m = min(len(x["phase"]), len(z["phase"]))
        for k in ["ctrl_full", "command", "nominal"]:
            np.testing.assert_array_equal(x[k][:m, :34], z[k][:m, :34], err_msg=k)
        for k in ["ctrl_full", "command"]:
            assert (z[k][n:, 34:] == x[k][n, 34:]).all()
        assert np.ptp(z["qpos"][n:, 34:56], axis=0).max() > 0
        assert not z["table_contacts"][n - 24 : n + 1].any()
        info.update(
            checked=n + 1,
            common_arm=m,
            S=sw["S"],
            first_s=(n - ent["start"] - 24) / 250,
            switch_s=(n - ent["start"]) / 250,
        )
    with np.load(a / "contacts.npz") as x, np.load(b / "contacts.npz") as z:
        for k in x.files:
            limit = n + 2 if k == "offsets" else x["offsets"][n + 1]
            np.testing.assert_array_equal(x[k][:limit], z[k][:limit])

    def decisions(root: Path) -> list:
        return [
            v["diagnostics"]
            for v in read(root / "mpc_episode.json")["steps"]
            if "load_ref" in v["diagnostics"] and v["diagnostics"]["time_s"] < sw["time_s"] - 1e-8
        ]

    u, v = decisions(a), decisions(b)
    assert len(u) == len(v) and u[-1]["slip_n"] == sw["S"]
    for da, db in zip(u, v):
        for k in [
            "slip_n",
            "memory",
            "hand_fz",
            "base",
            "fmin",
            "predicted",
            "valid_events",
            "previous_increment",
            "bounded_command",
        ]:
            assert da[k] == db[k], (ent["pair"], k)
    return info


def execute(jobs: list) -> None:
    todo = [v for v in jobs if not completed(D, v)]
    if not todo:
        return
    with get_context("fork").Pool(min(8, len(todo)), maxtasksperchild=1) as pool:
        errors = [v for v in pool.imap_unordered(worker, todo) if v]
    if errors:
        with (D / "failures.jsonl").open("a") as f:
            for err in errors:
                print(json.dumps(err), file=f)
        raise RuntimeError(errors[0])


def main() -> int:
    lock = (D / "batch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (D / "failures.jsonl").touch(exist_ok=True)
    manifest, jobs = matrix()
    pilot = [
        next(j for j in jobs if j["key"] == obj and j["mass_g"] == g)
        for obj, g in [("can", 100), ("box", 600), ("detergent", 400), ("mug", 800)]
    ]
    execute(pilot)
    picked = {j["pair"] for j in pilot}
    smoke = [validate(r) for r in manifest if r["pair"] in picked]
    assert len(smoke) == 4
    frozen("smoke.json", smoke)
    print("smoke passed", sorted(picked))
    execute(jobs)
    with get_context("fork").Pool(6) as pool:
        results = pool.map(validate, manifest)
    failures = [v for v in results if v["degraded"]]
    with (D / "failures.jsonl").open("a") as f:
        for v in failures:
            print(json.dumps(v), file=f)
    frozen("verified.json", results)
    report = dict(
        total=len(results),
        success_A=sum(r["A_ok"] for r in results),
        success_B=sum(r["B_ok"] for r in results),
        degraded=len(failures),
        source=read(D / "run_manifest.yaml"),
    )
    write(D / "run_report.json", report)
    print(report)
    return int(bool(failures))


if __name__ == "__main__":
    try:
        status = main()
    except Exception:
        traceback.print_exc()
        sys.exit(1 if (D / "matrix.json").exists() else 2)
    sys.exit(status)
