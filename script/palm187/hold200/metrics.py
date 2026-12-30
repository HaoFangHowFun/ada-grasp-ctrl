"""All rates from counts, all trajectories equally weighted within each completed window."""

import csv
import json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import binomtest

out = Path(__file__).resolve().parents[3] / "output/palm187_hold200_01/analysis"


def read(k):
    return list(csv.DictReader(open(out / (k + ".csv"))))


def write(k, vs):
    with open(out / (k + ".csv"), "w") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in vs for k in r)))
        w.writeheader()
        w.writerows(vs)


def select(v, **kw):
    return [r for r in v if all(r[k] == str(val) for k, val in kw.items() if val != "all")]


def a(v, k):
    return np.array([float(r[k]) for r in v if r[k] != ""])


def avg(v, k):
    return round(a(v, k).mean(), 6) if len(a(v, k)) else None


def means(v, keys):
    return {k: avg(v, k) for k in keys.split()}


def counts(v, keys):
    return {k: int(a(v, k).sum()) for k in keys.split()}


def show(v, keys):
    print(" ".join(str(v[k]) if not isinstance(v[k], float) else f"{v[k]:.4g}" for k in keys.split()))


masses = ["all", 100, 400, 600, 800]
groups = "AB"
digits = ["thumb", "index", "middle", "ring", "pinky", "palm"]
outcomes, W = read("outcomes"), read("windows")


def scope(data, subset):
    return select(
        data,
        **{"paired": {"common": 1}, "fail": {"strict": 0}, "all": {}, "success": {"strict": 1}, "other": {"common": 0}}[
            subset
        ],
    )


if __name__ == "__main__":
    E, F, Q, L = map(read, ["events", "fingers", "decisions", "offline"])
    for r in outcomes:
        trial = json.load(open(Path(r["path"]) / "trial.json"))
        r.update(
            full_lift=int(trial["lift_frames"] == 1250),
            full_hold=int(trial["hold_frames"] == 500),
            any_over=int(float(r["overshoot_deg"]) > 1e-8),
        )
        assert r["post_slips"] == "" or int(r["post_slips"]) == sum(int(r[k + "_events"]) for k in digits)
    pairs = []
    for x, y in zip(outcomes[::2], outcomes[1::2]):
        assert x["pair"] == y["pair"] and x["group"] == "A" and y["group"] == "B"
        pairs.append(
            dict(
                pair=x["pair"],
                mode=x["mode"],
                switch=x["switch_s"],
                result=x["strict"] + y["strict"],
                A=x["reason"],
                B=y["reason"],
                end_A=x["end"],
                end_B=y["end"],
            )
        )
    print(Counter(r["result"] for r in pairs))
    for r in pairs:
        if r["result"] in ["10", "01"]:
            show(r, "pair result A B end_A end_B")
    counts2 = Counter(r["result"] for r in pairs)
    print("McNemar exact", binomtest(counts2["10"], counts2["10"] + counts2["01"]).pvalue)
    write("pairs", pairs)
    success = []
    for confirmed in ["all", 1]:
        for mass in masses:
            for g in groups:
                v = select(outcomes, group=g, mass=mass, confirmed=confirmed)
                r = dict(
                    confirmed=confirmed,
                    mass=mass,
                    group=g,
                    n=len(v),
                    **counts(v, "strict lift hold full_lift full_hold drop loss collision joint deep solver any_over"),
                    max_depth=max(a(v, "penetration_mm")),
                    max_joint=max(a(v, "overshoot_deg")),
                )
                success.append(r)
                show(
                    r,
                    "confirmed mass group n strict lift hold full_lift full_hold drop loss collision "
                    "joint deep solver any_over max_depth max_joint",
                )
    write("success_table", success)
    for r in outcomes:
        if r["deep"] == "1" or r["solver"] == "1" or r["no_prediction"]:
            show(r, "pair group reason deep solver no_prediction")
    grip = []
    slips = []
    finger = []
    for sub in ["paired", "all", "fail", "success", "other"]:
        for g in groups:
            wo = select(scope(W, sub), group=g)
            oo = select(scope(outcomes, sub), group=g, confirmed=1)
            fo = select(scope(F, sub), group=g)
            for m in masses:
                meta = dict(subset=sub, group=g, mass=m)
                for stage in [
                    "switch",
                    "post",
                    "lift",
                    "lift_end",
                    "hold",
                    "hold_end",
                    "carry",
                    "air_lift",
                    "first500",
                ]:
                    v = select(wo, stage=stage, mass=m)
                    if not v:
                        continue
                    r = dict(
                        **meta,
                        stage=stage,
                        n=len(v),
                        n_pred=len(a(v, "pred")),
                        **means(
                            v,
                            "seconds actual integral peak_force target pred base slip angle peak rotation_path "
                            "omega displacement down max_down command_path joint_path",
                        ),
                    )
                    grip.append(r)
                    if sub == "paired" and (m == "all" or stage == "hold_end"):
                        show(
                            r,
                            "group mass stage n actual integral peak_force target pred base slip angle peak "
                            "rotation_path omega displacement down max_down",
                        )
                    vf = select(fo, stage=stage, mass=m)
                    for d in digits[:5]:
                        vd = select(vf, digit=d)
                        finger.append(
                            dict(**meta, stage=stage, digit=d, n=len(vd), **means(vd, "normal tangent cmd joint"))
                        )
                v = select(oo, mass=m)
                if not v:
                    continue
                tot = sum(a(v, "post_duration"))
                r = dict(
                    **meta,
                    n=len(v),
                    seconds=tot,
                    events=int(sum(a(v, "post_slips"))),
                    with_slip=sum(a(v, "post_slips") > 0),
                    rate=sum(a(v, "post_slips")) / tot,
                    **means(
                        v,
                        "post_slips above_duration fast_duration post_raises delta_S final_S mpc_sum mpc_avg "
                        "command_after high_rms osc100",
                    ),
                )
                for d in digits:
                    r[d] = sum(a(v, d + "_events")) / tot
                    r[d + "_sec"] = avg(v, d + "_seconds")
                slips.append(r)
                if m == "all" and sub in ["paired", "all", "fail"]:
                    show(
                        r,
                        "subset group n events with_slip seconds rate post_slips above_duration post_raises "
                        "delta_S final_S mpc_sum mpc_avg command_after thumb index middle ring pinky palm",
                    )
    write("measures", grip)
    write("slip_table", slips)
    write("allocation", finger)
    for k in ["angle", "actual", "displacement", "down", "post_slips", "high_rms"]:
        data = outcomes if k in ("post_slips", "high_rms") else select(W, stage="hold_end")
        x, y = [a(select(data, common=1, group=g), k) for g in groups]
        print(
            k, len(x), np.mean(x), np.mean(y), sum(x > y), sum(x < y), np.median(x), np.median(y), 1 - sum(y) / sum(x)
        )
    source = []
    commands = []
    box = []
    for g in groups:
        for air in ["all", 1]:
            for common in ["all", 1]:
                v = select(E, common=common, group=g, full_air=air)
                u = select(v, unique=1)
                r = dict(
                    group=g,
                    common=common,
                    full_air=air,
                    n=len(v),
                    unique=len(u),
                    **{k + "_n": n for k, n in Counter(z["source"] for z in v).items()},
                    **means(u, "speed rotation translation finger normal"),
                )
                source.append(r)
                if common == 1:
                    print(r)
        for phase in ("lift", "hold"):
            for stable in ["all", 1, 0]:
                v = select(Q, common=1, group=g, stable=stable, phase=phase)
                r = dict(
                    group=g,
                    phase=phase,
                    stable=stable,
                    n=len(v),
                    cases=len(set(z["pair"] for z in v)),
                    **means(
                        v,
                        "proposed executed F T P S objective wrench equal grip posture hand arm tangential "
                        "increment smooth thumb index middle ring pinky",
                    ),
                    nonzero=sum(a(v, "proposed") > 1e-5),
                )
                commands.append(r)
                if stable != 0:
                    show(
                        r,
                        "group phase stable n cases proposed executed F T P S objective wrench equal grip "
                        "posture hand arm tangential increment smooth nonzero",
                    )
        for obj in sorted(set(z["obj"] for z in outcomes)):
            v = select(outcomes, group=g, common=1, obj=obj)
            w = select(W, group=g, common=1, obj=obj, stage="post")
            if not w:
                continue
            r = dict(
                group=g,
                obj=obj,
                n=len(v),
                **means(w, "omega rotation_path displacement"),
                **means(v, "osc100 high_fraction high_rms peak_angle post_slips"),
                medianHz=np.median(a(v, "peak_hz")),
            )
            box.append(r)
            if obj == "box":
                print(r)
    write("velocity", source)
    write("mpc", commands)
    write("objects", box)
    cost = []
    assert max(a(L, "replay_error")) == 0 and min(a(L, "valid")) == 1
    for phase in ["lift", "hold"]:
        for term in dict.fromkeys(x["removed"] for x in L):
            v = select(L, phase=phase, removed=term)
            if not v:
                continue
            for category in ["all", "below", "met"]:
                u = [r for r in v if category == "all" or (float(r["deficit"]) > 0) == (category == "below")]
                if not u:
                    continue
                r = dict(
                    phase=phase,
                    term=term,
                    category=category,
                    n=len(u),
                    **means(
                        u, "cost base_deg without_deg reduction_deg vector_change_deg target actual pred without_pred"
                    ),
                    lower=sum(a(u, "reduction_deg") > 1e-4),
                    median_change=np.median(a(u, "vector_change_deg")),
                )
                cost.append(r)
                if category == "all" or term == "grip":
                    show(
                        r,
                        "phase term category n cost base_deg without_deg reduction_deg vector_change_deg "
                        "lower median_change target actual pred without_pred",
                    )
    write("ablation", cost)
