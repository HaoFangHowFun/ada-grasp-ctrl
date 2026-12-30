from metrics import read, select, outcomes, W, write, means, out
import numpy as np

q = read("offline")
paired = select(W, stage="hold_end", common=1)
sens = []
for k, banned in [
    ("all", set()),
    ("depth", set(r["pair"] for r in outcomes if r["deep"] == "1")),
    ("force100", set(r["pair"] for r in paired if float(r["actual"]) >= 100)),
    ("no_event", set(r["pair"] for r in outcomes if r["post_slips"] not in ("0", ""))),
    ("no_S_change", set(r["pair"] for r in outcomes if r["delta_S"] not in ("0.0", "0", ""))),
]:
    for g in "AB":
        w = [r for r in paired if r["group"] == g and r["pair"] not in banned]
        sens.append(dict(subset=k, group=g, n=len(w), **means(w, "angle displacement down actual target slip")))
        print(k, g, len(w), means(w, "angle displacement actual"))
write("sensitivity", sens)
for r in paired:
    if (
        float(r["actual"]) > 100
        or float(r["angle"]) > 30
        or r["pair"] in ["box_c0237_600", "mug_c0249_600", "detergent_c0202_400", "detergent_c0275_600"]
    ):
        print(r["pair"], r["group"], *(round(float(r[s]), 3) for s in ["angle", "actual", "down", "slip"]))
for phase in ["lift", "hold"]:
    for term in ["none", "grip", "wrench", "tangential", "posture"]:
        w = select(q, pair="mug_c0249_600", phase=phase, removed=term)
        if w:
            print(phase, term, means(w, "time without_deg actual target"))
for r in read("slip_table"):
    if r["subset"] == "paired":
        print(r["group"], r["mass"], round(float(r["rate"]), 4), r["events"])
for r in read("pairs"):
    if r["result"] == "10":
        x, y = select(outcomes, pair=r["pair"])
        print(
            x["pair"],
            x["switch_s"],
            x["switch_S"],
            x["final_S"],
            y["final_S"],
            x["post_slips"],
            y["post_slips"],
            y["end_down"],
            y["penetration_mm"],
        )
print("exposure", sum(float(r["above_duration"]) for r in select(outcomes, group="B", common=1)))

pairs = read("pairs")


def outcome(r):
    return next(d["result"] for d in pairs if d["pair"] == r["pair"])


early = []
for r in outcomes:
    if r["confirmed"] != "1":
        continue
    z = dict(np.load(out / (r["pair"] + "_" + r["group"] + ".npz")))
    k = int(z["k"])
    d = z["down"][k + 1 : k + 251]
    if len(d) < 250:
        continue
    early.append(
        dict(
            pair=r["pair"],
            result=outcome(r),
            group=r["group"],
            down1=d[-1],
            maxdown1=d.max(),
            force1=z["actual"][k + 250],
            start=z["actual"][k],
            rotation1=z["angles"][k + 250],
            force10=np.percentile(z["actual"][k + 1 : k + 251], 10),
            slips1=sum((z["slips"] > k) & (z["slips"] <= k + 250)),
        )
    )
write("first_second", early)
for group in "AB":
    for result in ["10", "11", "01"]:
        v = select(early, group=group, result=result)
        print(group, result, len(v), means(v, "start force1 maxdown1 down1 rotation1 slips1"))
    v = select(outcomes, group=group, common=1, mass=800)
    print("high", group, [(r["pair"], r["post_slips"]) for r in sorted(v, key=lambda r: -int(r["post_slips"]))[:5]])
    print("joint", group, [r["pair"] for r in select(outcomes, group=group, joint=1)])
    print("reason", group, sum(r["reason"] == "drop" for r in outcomes if r["group"] == group))
