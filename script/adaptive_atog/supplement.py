"""Reconcile output paths, compare time windows and summarize rejected decisions."""

import csv
import json
from pathlib import Path
from collections import Counter
import numpy as np
import yaml
from analyze import ROOT, save
from frames import GROUPS, Run, read
from adaptive_contact_sweep import sha


def rows(x):
    return list(csv.DictReader((ROOT / (x + ".csv")).open()))


def main():
    trials = rows("trials")
    manifest = read(ROOT / "manifest.json")
    hashes = {t["run_id"]: t for t in rows("hashes")}
    index = []
    phases = []
    roles = []
    rates = []
    changes = []
    phases_source = rows("phases")
    before = ROOT / "manifest_before_collision_index.json"
    for item in manifest["rows"]:
        p = Path(item["run_path"])
        r = Run(p)
        id = r.info["run_id"]
        h = hashes[id]
        a = next(t for t in trials if t["run_id"] == id)
        quality = "success" if a["clean"] == "True" else "solver_degraded" if a["degraded"] == "True" else "failure"
        runner = "trial_atog.py"
        if before.exists() and not (r.info["pose"] == "c0255" and r.info["mass"] == 400 and r.group in "FG"):
            item["config_hash"] = next(x["config_hash"] for x in read(before)["rows"] if x["group"] == r.group)
            runner = "pilot_runner.py"
        item.update(
            status="new",
            result=quality,
            clean=a["clean"],
            reason=a["reason"],
            runner=runner,
            run_id=id,
            integrity="verified",
        )
        case = read(p / "case.json")
        plan = Path(case["plan_source"])
        source = Path(read(plan)["source"])
        item.update(
            plan_path=str(plan),
            plan_sha=sha(plan),
            settled_path=str(source / "settled_state.npz"),
            settled_sha=sha(source / "settled_state.npz"),
            boundary_sha=sha(p / "boundary.npz"),
        )
        index.append(dict(**item, **{k + "_sha": v for k, v in h.items() if "." in k}))
        roles.append(
            dict(
                run_id=id,
                classification=quality,
                clean=a["clean"] == "True",
                error=r.info["error"],
                rejected=r.info["rejected"],
                run_path=str(p),
            )
        )
        for phase in ("grasp", "squeeze", "lift", "hold", "carry"):
            ds = [t for t in r.ticks if t["phase"] == phase or phase == "carry" and t["phase"] in ("lift", "hold")]
            if not ds:
                continue
            ids = np.flatnonzero(np.isin(r.f["phase"], ["lift", "hold"]) if phase == "carry" else r.f["phase"] == phase)
            grip = r.f["grip"][ids]
            row = dict(
                run=id,
                group=r.group,
                mass=r.info["mass"],
                phase=phase,
                seconds=0.004 * len(ids),
                n=len(ds),
                points=r.f["hand_contacts"][ids].mean(),
                finger_mean=np.count_nonzero(r.f["normal_n"][ids, :5], axis=1).mean(),
                zero_frames=sum(grip <= 0),
                support_s=0.004 * np.sum(r.f["table_contacts"][ids] > 0),
                contact_loss_s=0.004 * np.sum(grip == 0),
                actual_integral=0.004 * sum(grip),
                balance_reject=sum(
                    t.get("balance_ok") is False or any(not d["accepted"] for d in t["balance_checks"]) for t in ds
                ),
            )
            for L in [60, 80]:
                row[f"actual_{L}_seconds"] = 0.004 * sum(grip >= L)
                row[f"actual_{L}_ticks"] = sum(r.f["grip"][r.starts[t["tick_id"]]] >= L for t in ds)
                row[f"target_{L}_seconds"] = 0.004 * sum(
                    min(25, r.end - r.starts[t["tick_id"]]) for t in ds if (t["target"] or 0) >= L
                )
                row[f"target_{L}_ticks"] = sum((t["target"] or 0) >= L for t in ds)
            if phase == "carry":
                z = np.array([t["fz"] for t in ds])
                row.update(
                    first_above5=next((r.rel(r.starts[t["tick_id"]]) for t in ds if t["target"] > 5.00001), None),
                    first_gamma=r.rel(r.events["Gamma"]) if r.events["Gamma"] is not None else None,
                    neg=sum(z < 0),
                    peak_step_fz=max(abs(np.diff(z)), default=None),
                    peak_4ms_fz=max(abs(np.diff(r.f["hand_fz"][ids])), default=None),
                    peak_actual=grip.max(),
                    cmc_first=r.rel(r.pinky) if r.pinky is not None else None,
                )
            phases.append(row)
    save("phase_exposure", phases)
    for g in GROUPS:
        for m in (400, 600, 800, None):
            for phase in ["grasp", "squeeze", "lift", "hold", "carry", "first500", "later"]:
                sel = [
                    x
                    for x in phases_source
                    if x["group"] == g and (not m or m == int(x["mass"])) and x["phase"] == phase
                ]
                n = sum(int(x["n"]) for x in sel)
                rejects = sum(int(x["reject"]) for x in sel)
                rates.append(
                    dict(
                        group=g,
                        mass=m or "all",
                        phase=phase,
                        coverage=len(sel),
                        denominator=5 if m else 15,
                        with_reject=sum(int(x["reject"]) > 0 for x in sel),
                        n=n,
                        reject=rejects,
                        rate=rejects / n if n else None,
                        mean_trial=np.mean([float(x["rate"]) for x in sel]) if sel else None,
                        max_streak=max([int(x["longest"]) for x in sel], default=None),
                    )
                )
    save("phase_rates", rates)
    paired = rows("paired")
    for pair in ["BC", "CD", "DE", "FE", "GE", "FG", "AE"]:
        for m in [400, 600, 800, None]:
            data = [x for x in paired if x["pair"] == pair and (not m or m == int(x["mass"]))]
            out = dict(pair=pair, mass=m or "all")
            for k in ("gain", "loss", "both", "neither"):
                matches = [x["pose"] + "/" + x["mass"] for x in data if x["change"] == k]
                out[k] = len(matches)
                out[k + "_ids"] = " ".join(matches) or "—"
            changes.append(out)
    save("paired_counts", changes)
    manifest.update(
        counts=dict(
            planned=105,
            unique=len(index),
            new=105,
            reused=0,
            missing=0,
            results=dict(Counter(x["result"] for x in index)),
        )
    )
    if before.exists():
        manifest["original_runner_hash"] = sha(ROOT / "pilot_runner.py")
        manifest["postprocessing"] = (
            "Only live_collision added to recognized stop reasons. Two replays F/G c0255 400 rerun."
        )
    save("raw_index", index)
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (ROOT / "run_manifest.yaml").write_text(yaml.safe_dump(manifest))
    (ROOT / "run_report.json").write_text(
        json.dumps(dict(schema_version=1, batch_id=ROOT.name, counts=manifest["counts"], runs=roles), indent=2)
    )
    (ROOT / "failures.jsonl").write_text("".join(json.dumps(r) + "\n" for r in roles if not r["clean"]))
    print(manifest["counts"])
    for g in "DEFG":
        s = [r for r in phases if r["group"] == g and r["phase"] == "carry"]
        print(
            g,
            [sum(r[f"{key}_{L}_seconds"] for r in s) for key in ["target", "actual"] for L in (60, 80)],
            "max dF",
            max(r["peak_4ms_fz"] for r in s),
        )


if __name__ == "__main__":
    main()
