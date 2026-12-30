"""Compare every trajectory, decision boundary, source checksum and HUD to the frozen records."""

import csv
import os
from pathlib import Path
from collections import Counter
import numpy as np
from frames import GROUPS, POSES, Run, read, folder, DIGITS
from batch import ABC
from adaptive_contact_sweep import sha
from hud import panel
from analyze import save

ROOT = Path(os.environ["ATOG_ROOT"])


def audit():
    rows = read(ROOT / "manifest.json")["rows"]
    assert len(rows) == len({(x["pose"], x["mass_g"], x["group"]) for x in rows}) == 105
    assert set(Counter(x["group"] for x in rows).values()) == {15}
    assert set(Counter(x["mass_g"] for x in rows).values()) == {35}
    assert set(Counter(x["pose"] for x in rows).values()) == {21}
    old = {(a["pose"], int(a["mass"]), a["group"]): a for a in csv.DictReader((ABC / "raw_index.csv").open())}
    old_result = {(a["pose"], int(a["mass"]), a["group"]): a for a in csv.DictReader((ABC / "trials.csv").open())}
    results = {(a["pose"], int(a["mass"]), a["group"]): a for a in csv.DictReader((ROOT / "trials.csv").open())}
    hud = []
    hashes = []
    checks = []
    pre = []
    for m in (600, 800, 400):
        for p in POSES:
            runs = {g: Run(folder(ROOT, p, m, g)) for g in GROUPS}
            for g, r in runs.items():
                assert r.info["group"] == g and r.info["mass"] == m and r.info["pose"] == p
                assert r.info["reset"] == runs["A"].info["reset"]
                f = r.f
                points = r.points
                np.testing.assert_allclose(
                    points[:, 9:12],
                    np.einsum("ni,nij->nj", points[:, 21:24], points[:, 27:].reshape(-1, 3, 3)) * points[:, 20:21],
                    atol=1e-10,
                )
                np.testing.assert_allclose(f["normal_n"].sum(1), f["grip"], atol=1e-10)
                np.testing.assert_allclose(f["vertical_n"].sum(1), f["hand_fz"], atol=1e-10)
                assert np.all(np.diff(r.starts) == 25)
                i = r.home
                t = r.tick(i)
                msg = panel(r, i, 0, False)
                assert r.info["run_id"] in msg and f"tick {r.ids[i]} /" in msg
                if t["mode"]:
                    assert {">=": "≥", "<=": "≤", "=": "="}[t["mode"]] + f" {t['target']:.2f} N" in msg
                for k, d in enumerate(DIGITS + ["Total"]):
                    row = msg.split(f"<td>{d}</td>")[1].split("</tr>")[0]
                    assert f"<td>{(f['normal_n'][i, k] if k < 6 else f['grip'][i]):.2f}</td>" in row
                hud.append(
                    dict(
                        run=r.info["run_id"],
                        i=i,
                        sim_s=r.ms[i] / 1000,
                        tick=r.ids[i],
                        mode=t["mode"],
                        target=t["target"],
                        actual=f["grip"][i],
                        digits=f["normal_n"][i],
                        fz=f["vertical_n"][i],
                        result="pass",
                    )
                )
                rec = results[p, m, g]
                raw = dict(
                    run_id=r.info["run_id"],
                    path=str(r.path.relative_to(ROOT)),
                    frames=len(r.ms),
                    ticks=len(r.ticks),
                    points=len(r.points),
                )
                for name in [
                    "replay.npz",
                    "model.json",
                    "case.json",
                    "scene.mjb",
                    "contacts.npz",
                    "events.json",
                    "ticks.jsonl",
                    "mpc_episode.json",
                    "execution_report.json",
                    "ready.json",
                    "measurements.jsonl",
                    "replay.json",
                ]:
                    raw[name] = sha(r.path / name)
                hashes.append(raw)
                if g in "AB":
                    src = old[p, m, {"A": "B", "B": "C"}[g]]
                    dest = ABC / src["raw"]
                    for k, v in src.items():
                        if k.endswith("_sha256"):
                            assert sha(dest / k[:-7]) == v
                    with np.load(dest / "replay.npz") as z:
                        for key in z.files:
                            np.testing.assert_array_equal(z[key], f[key], err_msg=f"{p} {m} {g} {key}")
                    assert read(dest / "events.json") == read(r.path / "events.json")
                    assert read(dest / "model.json") == r.md
                    assert old_result[p, m, src["group"]]["clean"] == rec["clean"]
                    x = read(dest / "mpc_episode.json")["solver_diagnostics"]
                    y = read(r.path / "mpc_episode.json")["solver_diagnostics"]
                    assert x == y
                    checks.append(
                        dict(
                            run=r.info["run_id"],
                            source=str(dest),
                            fields=len(f),
                            frames=len(r.ms),
                            solves=len(x),
                            qpos_err=0,
                            command_err=0,
                            force_err=0,
                            events_equal=True,
                            solver_equal=True,
                            score_equal=True,
                        )
                    )
                ref = runs["A" if g in "ABC" else "D"]
                stop = r.squeeze if g in "ABC" else r.lift
                assert stop == (ref.squeeze if g in "ABC" else ref.lift)
                for key in f:
                    np.testing.assert_array_equal(f[key][: stop + 1], ref.f[key][: stop + 1], err_msg=key)
                j = int(r.ids[stop])
                snapshots = {}
                for label, idx in [("last", j - 1), ("first", j)]:
                    with (
                        np.load(r.path / "matrices" / f"{idx:03}.npz") as u,
                        np.load(ref.path / "matrices" / f"{idx:03}.npz") as v,
                    ):
                        for key in "qd q f previous frame point track sim_s".split():
                            np.testing.assert_array_equal(u[key], v[key])
                            snapshots[label + "_" + key] = u[key]
                np.savez_compressed(
                    r.path / "boundary.npz",
                    **snapshots,
                    frames=[stop - 1, stop],
                    command=f["command"][stop - 1 : stop + 1],
                    qpos=f["qpos"][stop - 1 : stop + 1],
                )
                pre.append(
                    dict(
                        run=r.info["run_id"],
                        reference=ref.group,
                        until="Squeeze" if g in "ABC" else "Lift",
                        frame=stop,
                        observed=sum(t["measured"][::3]),
                        max_err=0,
                    )
                )
            print(m, p, "OK", flush=True)
    for name, items in [("hud_checks", hud), ("baseline_comparison", checks), ("prelift", pre), ("hashes", hashes)]:
        save(name, items)
    print(
        len(hud),
        len(checks),
        sum(r["frames"] for r in hashes),
        sum(r["points"] for r in hashes),
        sum(r["ticks"] for r in hashes),
    )


if __name__ == "__main__":
    audit()
