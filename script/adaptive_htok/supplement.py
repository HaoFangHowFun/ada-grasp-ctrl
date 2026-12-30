"""Record additional stage evidence, structured recontact timing and portability metadata."""

import csv
import os
from pathlib import Path
import numpy as np
from frames import Run, read
from analyze import save, tags

root = Path(os.environ["HTOK_ROOT"])


def main() -> None:
    masks = []
    episodes = []
    memory = []
    raw = []
    peaks = []
    for row in read(root / "manifest.json")["rows"]:
        r = Run(Path(row["run_path"]))
        for event in read(r.path / "memory.json"):
            memory.append(dict(**tags(r), **event))
        for j, t in enumerate(r.ticks):
            with np.load(r.path / "matrices" / f"{j:03}.npz") as z:
                contact = z["contact_jac"].any(axis=0)
                masks.append(
                    dict(
                        **tags(r),
                        tick=j,
                        stage=t["stage"],
                        jacobian_any=contact.astype(int),
                        disabled_tracking=z["position_mask"].astype(int) if "position_mask" in z else None,
                        measured=z["q"],
                        qd=z["qd"],
                        ref=z["ref"],
                        previous=z["previous"],
                        command_error=z["qd"] - z["ref"],
                        joint_min_rad=np.minimum(z["hi"] - z["applied"], z["applied"] - z["lo"]).min()
                        if "hi" in z
                        else None,
                        speed=r.f["qvel"][r.starts[j], r.md["qvel"][28:]],
                        solver=t["solver"]["message"],
                    )
                )
        for name, x in [
            ("normal", int(r.f["grip"].argmax())),
            ("decision", int(r.starts[np.argmax([sum(t["measured"][::3]) for t in r.ticks])])),
        ]:
            v = r.contacts(x)
            peaks.append(
                dict(
                    **tags(r),
                    signal=name,
                    frame=x,
                    lift_s=r.rel(x),
                    actual=r.f["grip"][x],
                    net=np.linalg.norm(v[:, 9:12].sum(axis=0)),
                    target=(r.tick(x) or {}).get("target"),
                )
            )
        if r.lift is None:
            continue
        for j, k in enumerate("thumb index middle ring pinky".split()):
            hit = r.f["normal_n"][:, j] > 0
            present = hit[r.lift :]
            for a, b in np.flatnonzero(np.diff(np.r_[0, ~present, 0])).reshape(-1, 2):
                start = int(a + r.lift)
                end = int(b + r.lift)
                reacq = end <= r.end
                length = 0
                if reacq:
                    off = np.flatnonzero(~hit[end:])
                    length = int(off[0]) if len(off) else len(hit) - end
                raw.append(
                    dict(
                        **tags(r),
                        digit=k,
                        start=start,
                        lift_s=r.rel(start),
                        previously_loaded=bool(np.any(hit[r.squeeze : start])),
                        reacquired=end if reacq else None,
                        latency_ms=4 * (end - start) if reacq else None,
                        loaded_ms=4 * length if reacq else None,
                        censored=not reacq or (length < 25 and end + length == len(hit)),
                        stable=length >= 25 if reacq and (length >= 25 or end + length < len(hit)) else None,
                    )
                )
        for e in [x for x in csv.DictReader((root / "recontact.csv").open()) if x["run_id"] == row["run_id"]]:
            if e["first_trigger"] == "NA":
                continue
            name = e["digit"]
            j = "thumb index middle ring pinky".split().index(name)
            seq = [(int(i), t["digits"][name]) for i, t in zip(r.starts, r.ticks) if i >= int(e["first_trigger"])]
            stop = next((i for i, t in seq if not t["lost"]), r.end + 1)
            moves = [
                i for i, t in seq if i < stop and t["triggered"] and t["accepted"] and t["closing_projection"] > 1e-12
            ]
            first = moves[0] if moves else None
            reentry = None
            sustained = None
            if moves:
                hits = np.flatnonzero(r.f["normal_n"][first + 1 :, j] > 0)
                if len(hits):
                    reentry = first + 1 + int(hits[0])
                    if reentry + 25 <= r.end + 1:
                        sustained = bool(np.all(r.f["normal_n"][reentry : reentry + 25, j] > 0))
            episodes.append(
                dict(**e, first_command_close=first, reentry_after_close=reentry, stable_after_close=sustained)
            )
    save("matrix_signals", masks)
    save("memory_events", memory)
    save("physics_losses", raw)
    save("command_recovery", episodes)
    save("peaks", peaks)
    print("peak masks memory raw", len(peaks), len(masks), len(memory), len(raw))
    print(
        "trigger moved returned stable",
        len(episodes),
        sum(e["first_command_close"] is not None for e in episodes),
        sum(e["reentry_after_close"] is not None for e in episodes),
        sum(e["stable_after_close"] is True for e in episodes),
    )


if __name__ == "__main__":
    main()
