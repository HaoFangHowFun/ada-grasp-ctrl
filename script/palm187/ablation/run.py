"""Isolated, resumable Palm187 experiment. No changes to controller modules."""

import fcntl
import os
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
D = ROOT / "output/rotation_ablation_01"
# The exact input runner is frozen alongside the data for byte-identical resume.
if (D / "source/run.py").exists() and __name__ == "__main__":
    pinned = D / "source/run.py"
    check(pinned, "d23fd0a5d74e2833a008d5d9ce3a15050ccd40844b9761a18fb778170cd9aa25")
    os.execv(sys.executable, [sys.executable, "-u", str(pinned)])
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


def keep_s(mem):
    """Use native event consumption and memory updates, with S latched after confirmation."""
    orig = mem.decision
    value = mem.slip
    last = mem.last_raise

    def held(now, tracks, fz):
        before = len(mem.events)
        info = orig(now, tracks, fz)
        if len(mem.events) > before and info["raised"]:
            mem.events[-1].update(kind="frozen", slip=value)
        mem.slip = value
        mem.last_raise = last
        info.update(raised=False, slip_n=value, cap_hit=value == 20, last_raise=last)
        return info

    mem.decision = held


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
        if group == "A":
            return
        reference = Path(j["paired_A"])
        before = read(reference / "switch.json")
        assert before["index"] == n and before["sha256"] == digest(state), [
            k for k, v in state.items() if v != before["state"][k]
        ]
        if group == "C":
            keep_s(e.trial.memory)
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


def matrix():
    old = read(HIST / "source.json")
    src = {k: sha(ROOT / k if (ROOT / k).is_file() else OLD / k) for k in old}
    assert old == src
    src["script/palm187/ablation/run.py"] = sha(Path(__file__))
    records = []
    for r in read(HIST / "trials.json"):
        if r["strategy"] != "A":
            continue
        original = Path(r["path"])
        j = read(original / "case.json")
        j.pop("started")
        assert signature(j) == r["fingerprint"] == j["fingerprint"]
        check(B / "models" / (j["key"] + ".mjb"), j["model"])
        for key, h in read(original / "done.json")["sha256"].items():
            check(original / key, h)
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
        a = None
        for g in "ABC":
            v = dict(
                j,
                group=g,
                id=r["pair"] + "_" + g,
                pair=r["pair"],
                source=digest(src),
                archive=str(original),
                archived_id=r["fingerprint"],
                paired_A=str(case(D, a)) if g != "A" else None,
            )
            v["fingerprint"] = signature(v)
            if g == "A":
                a = v
            records.append(v)
    assert len(records) == 75
    return src, records


def verify(j):
    p = case(D, j)
    done = completed(D, j)
    assert done
    a = Path(j["paired_A"] or j["archive"])
    g = j["group"]
    sw = read(p / "switch.json") if (p / "switch.json").exists() else None
    with np.load(p / "replay.npz") as z, np.load(a / "replay.npz") as ref:
        ph = z["phase"]
        tab = z["table_contacts"]
        off = np.flatnonzero(
            np.convolve((np.isin(ph, ["lift", "hold"]) & (tab == 0)).astype(int), np.ones(25), "valid") == 25
        )
        assert bool(len(off)) == bool(sw)
        if sw:
            assert sw["index"] == off[0] + 24 and sw["first"] == off[0]
            start = np.flatnonzero(ph == "lift")[0] - 1
            sw = dict(
                index=int(sw["index"]),
                first=int(sw["first"]),
                S=sw["S"],
                M=sw["M"],
                off=(sw["first"] - int(start)) / 250,
                switch=(sw["index"] - int(start)) / 250,
                sha256=sw["sha256"],
            )
        if g == "A":
            assert len(ph) == len(ref["phase"])
            for k in ("status", "clean", "reason", "solver_degraded"):
                assert done[k] == read(a / "done.json")[k]
        else:
            assert sw and sw["sha256"] == read(a / "switch.json")["sha256"]
        n = len(ph) if g == "A" else sw["index"] + 1
        for k in z.files:
            np.testing.assert_array_equal(z[k][:n], ref[k][:n], err_msg=k)
        common = min(len(ph), len(ref["phase"]))
        np.testing.assert_array_equal(z["command"][:common, :34], ref["command"][:common, :34])
        np.testing.assert_array_equal(z["nominal"][:common, 28:34], ref["nominal"][:common, 28:34])
        if g == "B":
            assert (z["command"][n:, 34:] == ref["command"][n - 1, 34:]).all()
    with np.load(p / "contacts.npz") as z, np.load(a / "contacts.npz") as ref:
        for k in z.files:
            end = n + 1 if k == "offsets" else z["offsets"][n]
            np.testing.assert_array_equal(z[k][:end], ref[k][:end], err_msg=k)
    qs = [s["diagnostics"] for s in read(p / "mpc_episode.json")["steps"] if "load_ref" in s["diagnostics"]]
    for q in qs:
        assert abs(q["fmin"] - q["slip_n"] - q["base"]) < 1e-9 and q.get("excess_weight", 0) == 0
        if g == "C" and q["time_s"] >= read(p / "switch.json")["time_s"] - 1e-8:
            assert q["slip_n"] == sw["S"] and not q["raised"]
    return dict(
        id=j["id"],
        pair=j["pair"],
        group=g,
        checked=n,
        common=common,
        frames=done["frames"],
        reason=done["reason"],
        strict=done["clean"],
        degraded=done["solver_degraded"],
        transition=sw,
        path=str(p),
    )


def execute(jobs):
    todo = [j for j in jobs if not completed(D, j)]
    if todo:
        with get_context("fork").Pool(min(7, len(todo)), maxtasksperchild=1) as pool:
            errors = [v for v in pool.imap_unordered(worker, todo) if v]
        if errors:
            with (D / "failures.jsonl").open("a") as f:
                for ex in errors:
                    print(json.dumps(ex), file=f)
            raise RuntimeError(errors[0])
    return [verify(j) for j in jobs]


def main():
    lock = (D / "batch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    src, alljobs = matrix()
    for file, value in [
        ("source.json", src),
        ("matrix.json", alljobs),
        (
            "run_manifest.yaml",
            dict(
                source=digest(src),
                base="7c90aba",
                mode="simulation",
                groups=["A", "B", "C"],
                criteria="v5_clean",
                workers=7,
                seed=4,
                switch_frames=25,
            ),
        ),
    ]:
        if (D / file).exists():
            assert read(D / file) == value
        else:
            write(D / file, value)
    (D / "failures.jsonl").touch(exist_ok=True)
    aa = [j for j in alljobs if j["group"] == "A"]
    pilot = ["detergent_c0202_400", "mug_c0237_600", "can_c0251_600"]
    print("A verification")
    checkA = execute([j for j in aa if j["pair"] in pilot])
    checkA += execute([j for j in aa if j["pair"] not in pilot])
    write(D / "verified_A.json", checkA)
    eligible = {r["pair"] for r in checkA if r["transition"]}
    print("A verified", len(checkA), "confirmed", len(eligible))
    bc = [j for j in alljobs if j["group"] != "A" and j["pair"] in eligible]
    smoke = execute([j for j in bc if j["pair"] in pilot])
    write(D / "smoke.json", smoke)
    print("Smoke verified")
    results = checkA + smoke + execute([j for j in bc if j["pair"] not in pilot])
    failed = [r for r in results if r["degraded"]]
    with (D / "failures.jsonl").open("a") as f:
        for v in failed:
            print(json.dumps(v), file=f)
    write(
        D / "run_report.json",
        dict(results=results, trajectories=len(results), confirmed=len(eligible), solver_degraded=len(failed)),
    )
    print("Done", len(results), "degraded", len(failed))
    return int(bool(failed))


if __name__ == "__main__":
    try:
        status = main()
    except Exception:
        traceback.print_exc()
        sys.exit(1 if (D / "matrix.json").exists() else 2)
    sys.exit(status)
