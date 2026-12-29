"""Five-way force and objective audit using saved states, with no additional simulation."""

import gzip
import pickle
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import mujoco
from penalty_batch import B, D, WEIGHTS
from runner import case, completed, write
from provenance import read, check
from evaluation import terms, csvfile
import decay_metrics as dm

OUT = D / "analysis"
GROUPS = "ABCDE"
MASSES = [100, 400, 600, 800]
PHASES = ["lift", "hold"]
TERMS = "deficit excess posture wrench tangential increment smooth equal_joint hand arm".split()
WINDOW = "ideal load target predicted actual residual pred_target actual_pred AT AI S".split()
METRICS = (
    "inhand_mm inhand_deg final_mm final_deg peak_N penetration_mm episode_p95_N integrated_Ns "
    "contact_peak_N overshoot_deg rejected_all rejected_command slip_events decay_s carry_s S_end "
    "losses_after_open digit_losses_after_open"
).split()
PHASEMET = "observed_s full_mean_N full_Ns full_peak_N full_p95_N full_target full_predicted full_S".split()


def records() -> list:
    """Keep the original on-disk trial label separate from its comparison alias."""
    entries = [(r["alias"], Path(r["path"]), r) for r in read(D / "reuse.json")]
    entries.extend((j["group"], case(D, j), j) for j in read(D / "matrix.json"))
    return entries


def basepath(group: str, p: Path) -> Path:
    return OUT / "cache" / group / p.name


@lru_cache(None)
def geom_digits(key: str) -> np.ndarray:
    """Map whole-hand geometry to the five digits, ignoring palm in opposition checks."""
    model = mujoco.MjModel.from_binary_path(str(B / "models" / (key + ".mjb")))
    names = ["thumb", "index", "middle", "ring", "pinky"]
    return np.array(
        [
            next((i for i, f in enumerate(names) if model.body(b).name.startswith("right_" + f + "_")), -1)
            for b in model.geom_bodyid
        ]
    )


def contributions(s: dict, prob: dict, a: dict, ratio: float) -> dict:
    """Unpack force Hessian using the recorded Jacobian and world wrench."""
    x = s["result"]["x"]
    w, z = s["weights_and_inputs"], s["split"]
    assert w["wf"] == 1 and w.get("wplus", 0) == ratio and a.get("excess_weight", 0) == ratio
    u, h = x[:28], x[28:]
    assert z["floor"] == a["fmin"]
    y = terms(s)
    if y.get("nonfinite"):
        return dict(nonfinite=1)
    assert abs(y["reconstruction_error"]) < 1e-6 + 1e-9 * abs(s["result"]["fun"])
    jn = prob["contact_jacobian"][::3, 6:]
    eq = jn.T @ h[::3]
    joint = float(eq @ eq)
    wrench = y["force_combined"] - 0.01 * joint
    measured_wrench = a.get("predicted_wrench")
    if measured_wrench is not None:
        wr = np.array(measured_wrench)
        np.testing.assert_allclose(wrench, (wr * np.array(a["W"])) @ wr, atol=1e-7, rtol=1e-7)
        np.testing.assert_allclose(h, np.ravel(a["predicted"]), atol=1e-8)
    d = dict(
        deficit=y["grip"],
        excess=y["excess"],
        posture=y.get("posture_actual", 0.0),
        wrench=wrench,
        equal_joint=0.01 * joint,
        tangential=y["tangential"],
        increment=y["increment"],
        smooth=y["smooth"],
        hand=y.get("hand", 0.0),
        arm=y["arm"],
    )
    assert np.isclose(sum(d.values()), s["result"]["fun"], atol=1e-6, rtol=1e-9)
    d.update({k + "_raw": y[k + "_raw"] for k in ["deficit", "excess", "posture", "increment", "smooth", "tangential"]})
    d.update(
        equal_joint_raw=joint,
        wrench_raw=float(wr @ wr) if measured_wrench is not None else None,
        hand_raw=float(np.sum((w["e"][6:] + u[6:]) ** 2)) if not w["actual"] else 0.0,
        arm_joint_raw=float(np.sum((w["e"][:6] + u[:6]) ** 2)),
        total=s["result"]["fun"],
        reconstruction_error=y["reconstruction_error"],
        candidate_N=y["predicted_N"],
        w_minus=y["w_minus"],
        w_plus=ratio,
    )
    if w["actual"]:
        assert s["phase"] == "lift" and (w["weights"] == 100).all()
        # Infinitesimal minimum-norm finger motion removing 1 N from the linearized total.
        # Arms, tangential forces fixed. Normal equalities preserved. Other constraints may bind.
        jac = z["B"][::3, 6:]
        b = jac.sum(0)
        if b @ b > 0:
            du = -b / (b @ b)
            dh = jac @ du
            assert abs(dh.sum() + 1) < 1e-8
            err = np.array(__import__("json").loads(y["predicted_actual_rad"])) - w["measured_entry"]
            d["posture_slope"] = float(200 * err @ (du - s["predict"]["compliance"][:, ::3] @ dh))
            d["excess_slope"] = -2 * ratio * max(0, y["predicted_N"] - z["floor"])
    return d


def extract(item: tuple) -> str:
    """Reduce one complete episode including failed attempts and record missing windows explicitly."""
    g, p, j = item
    path = basepath(g, p)
    path.parent.mkdir(exist_ok=True, parents=True)
    if g in "AB":
        check(p / "done.json", j["done_sha256"])
    else:
        assert completed(D, j)
    dm.OUT = OUT / g
    (dm.OUT / "traces").mkdir(exist_ok=True, parents=True)
    r, tr, ticks = dm.extract(p, "A" if g == "A" else "B")
    trial = read(p / "trial.json")
    r.update(
        group=g,
        pair=r["candidate"] + "_" + str(r["mass_g"]),
        ratio=WEIGHTS.get(g, 0.0),
        grip_loss=trial["grip_loss"],
        rejected_all=trial["rejected_all"],
        rejected_command=trial["command_solves"] - trial["command_accepted"],
        severe_clean=r["deep"] * r["v5_clean"],
        sensitivity=int(not (r["candidate"] == "jar_c0212" and r["mass_g"] == 600)),
    )
    with np.load(p / "replay.npz") as z:
        times, ph, cmd, qpos, force = z["time_s"], z["phase"], z["command"], z["qpos"], z["grip"]
    start = np.flatnonzero(ph == "lift")[0]
    origin = times[start - 1]
    meta = read(p / "replay.json")
    lo, hi = np.array(meta["active_rad"][28:]).T
    q = qpos[:, 28:56]
    r.update(
        overshoot_deg=float(np.degrees(max(0, (q - hi).max(), (lo - q).max()))),
        episode_p95_N=float(np.percentile(force[1:], 95)),
        integrated_Ns=float(0.004 * force[1:].sum()),
    )
    with np.load(p / "contacts.npz") as z:
        geom = z["geom"]
        hand, obj = dm.masks(r["key"])
        keep = hand[geom].any(1) & obj[geom].any(1)
        ix = np.repeat(np.arange(len(ph)), np.diff(z["offsets"]))[keep]
        v = z["wrench"][keep, 0].clip(min=0)
        r["contact_peak_N"] = float(v.max(initial=0))
        digits = geom_digits(r["key"])[geom[keep]].max(1)
        loads = np.zeros((len(ph), 5))
        good = (digits >= 0) & (v > 1e-6)
        np.add.at(loads, (ix[good], digits[good]), v[good])
    opposed = (loads[:, 0] > 0) & ((loads > 0).sum(1) >= 3)
    events = tr["events"]
    cut = tr["reductions"]
    r["decayed"] = int(len(cut) > 0)
    if len(cut):
        r["renewed"] = int((events > cut[0] + 1e-9).any())
        r["post_events"] = int((events > cut[0] + 1e-9).sum())
        r["pre_events"] = r["slip_events"] - r["post_events"]
        follow = cut[cut + 0.5 <= r["carry_s"] + 1e-9]
        r["followed_steps"] = len(follow)
        r["renewed_steps"] = sum(int(((events > u + 1e-9) & (events <= u + 0.5 + 1e-9)).any()) for u in follow)
        if len(follow):
            r["first_half"] = int(((events > cut[0] + 1e-9) & (events <= cut[0] + 0.5 + 1e-9)).any())
            r["any_half"] = int(r["renewed_steps"] > 0)
        r["lost_after_decay"] = int((force[times > origin + cut[0] + 1e-9] <= 0).any())
        r["opposition_lost_after_decay"] = int((~opposed[times > origin + cut[0] + 1e-9]).any())
    with gzip.open(p / "control.pkl.gz", "rb") as f:
        raw = pickle.load(f)
    ep = read(p / "mpc_episode.json")
    pred = np.full(len(times), np.nan)
    unload = np.zeros(len(times), dtype=bool)
    open_loss = digit_loss = 0
    details = []
    for dec in raw["decisions"]:
        if dec["phase"] not in PHASES or dec["record_end"] <= dec["record_start"]:
            continue
        a = ep["steps"][dec["record_start"]]["diagnostics"]
        if "load_ref" not in a:
            continue
        tick = ticks[len(details)]
        assert abs(a["time_s"] - origin - tick["time_from_lift"]) < 1e-8
        tick.update(group=g, pair=r["pair"], accepted=int(a["solver"]["accepted"]))
        solves = raw["solves"][dec["solve_start"] : dec["solve_end"]]
        assert len(solves) == 1
        s = solves[0]
        tick.update(contributions(s, dec["problem"], a, r["ratio"]))
        k = int(round((a["time_s"] - times[0]) / 0.004))
        end = min(k + 25, len(times) - 1)
        if a["predicted"] is not None:
            pred[k + 1 : end + 1] = np.ravel(a["predicted"])[::3].sum()
            # An opening proxy requires both commanded and measured motion unloading the old contacts.
            J = s["split"]["B"][::3, 6:]
            dc = J @ (cmd[end, 34:56] - cmd[k, 34:56])
            dq = J @ (q[end, 6:] - q[k, 6:])
            tick.update(command_normal_delta=float(dc.sum()), motion_normal_delta=float(dq.sum()))
            opening = dc.sum() < 0 and dq.sum() < 0
            unload[k + 1 : end + 1] = opening
            loss = bool(force[k] > 0 and (force[k + 1 : end + 1] <= 0).any())
            open_loss += int(opening and loss)
            lost = []
            ids = [c["body1_name"].split("_")[1] for c in dec["problem"]["contacts"]]
            for digit, name in enumerate(["thumb", "index", "middle", "ring", "pinky"]):
                mask = np.array([a == name for a in ids])
                if (
                    mask.any()
                    and loads[k, digit] > 0
                    and not loads[end, digit]
                    and dc[mask].sum() < 0
                    and dq[mask].sum() < 0
                ):
                    lost.append(name)
            digit_loss += len(lost)
            tick.update(opening=int(opening), loss=int(loss), lost_digits=",".join(lost))
        details.append(tick)
    assert len(details) == len(ticks)
    r.update(
        losses_after_open=open_loss,
        digit_losses_after_open=digit_loss,
        opening_loss=int(open_loss > 0),
        digit_loss=int(digit_loss > 0),
        min_grip_N=float(force[start:].min()),
    )
    tr.update(predicted=pred[start:], opening=unload[start:], opposed=opposed[start:])
    assert tr["predicted"].size == tr["actual"].size
    for phase in PHASES:
        prefix = phase + "_"
        idx = np.flatnonzero(ph == phase)
        r[prefix + "observed_s"] = len(idx) * 0.004
        if not idx.size:
            continue
        y = force[idx]
        ii = idx - start
        r.update(
            {
                prefix + k: float(v)
                for k, v in dict(
                    full_mean_N=y.mean(),
                    full_Ns=y.sum() * 0.004,
                    full_peak_N=y.max(),
                    full_p95_N=np.percentile(y, 95),
                    full_target=tr["target"][ii].mean(),
                    full_S=tr["S"][ii].mean(),
                ).items()
            }
        )
        if np.isfinite(pred[idx]).all():
            r[prefix + "full_predicted"] = float(pred[idx].mean())
        if r[prefix + "actual"] is None:
            continue
        win = idx[-125:]
        act = r[prefix + "actual"]
        target = r[prefix + "target"]
        r[prefix + "AT"] = act / target
        r[prefix + "AI"] = act / r[prefix + "ideal"]
        if np.isfinite(pred[win]).all():
            mean = float(np.average(pred[win], weights=times[win] - times[win - 1]))
            r[prefix + "predicted"] = mean
            r[prefix + "pred_target"] = mean - target
            r[prefix + "actual_pred"] = act - mean
    for phase in PHASES:
        valid = [x for x in ticks if x["phase"] == phase and x["accepted"] and x["observed_s"] > 0]
        for term in TERMS + ["total"] + [t + "_raw" for t in TERMS if t != "arm"]:
            if valid:
                r[phase + "_obj_" + term] = float(np.mean([x[term] for x in valid]))
        over = [x for x in valid if x["candidate_N"] > x["target"] and "posture_slope" in x]
        r[phase + "_over"] = len(over)
        r[phase + "_oppose"] = sum(x["posture_slope"] > 0 for x in over)
    np.savez_compressed(path.with_suffix(".npz"), **tr)
    csvfile(path.with_suffix(".csv"), ticks)
    write(path.with_suffix(".json"), r)
    return p.name


def reduce_one(item: tuple) -> str:
    try:
        return extract(item)
    except Exception:
        print("REDUCTION FAILED", item[0], item[1], flush=True)
        raise


if __name__ == "__main__":
    entries = records()
    available = [x for x in entries if (x[1] / "done.json").exists()]
    if "--test" in sys.argv:
        available = [x for x in available if x[1].name.startswith(("jar_c0212_600", "can_c0251_800", "bowl_c0202_400"))]
    if "--resume" in sys.argv:
        available = [x for x in available if not basepath(x[0], x[1]).with_suffix(".json").exists()]
    print("reducing", len(available))
    with Pool(2) as pool:
        for i, result in enumerate(pool.imap_unordered(reduce_one, available), 1):
            if i % 25 == 0:
                print(i, result)
