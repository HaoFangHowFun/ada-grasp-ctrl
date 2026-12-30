"""Run only the 200 A1 + Fix Hold cases, counting the smoke case once."""

import os
from pathlib import Path
import numpy as np
from palm_approach import weld_full as batch
from palm_approach.frozen import read, save, checked
from palm_approach.weld_full_inputs import DEST
from palm_approach.batch import digest

BASE = Path(os.environ["WELD_BASE"])
original_manifest = batch.manifest
original_imports = batch.dynamic.imports
original_validate = batch.validate_first


def manifest() -> dict:
    meta = original_manifest()
    meta.update(policy="Fix Hold", confirm_frames=25, arm_reference=str(BASE), source=digest(Path(__file__)))
    meta["signature"] = batch.hashlib.sha256((meta["signature"] + meta["source"]).encode()).hexdigest()
    return meta


def imports(output: Path) -> tuple:
    observe, assess = original_imports(output)

    class FixHold(observe):
        consecutive = 0
        switched = False

        def frame(self, phase: str, nominal: np.ndarray) -> None:
            super().frame(phase, nominal)
            if phase not in ("lift", "hold") or self.switched:
                return
            e = self.e
            row = e.recording.rows[-1]
            self.consecutive = 0 if row["table_contacts"] else self.consecutive + 1
            if self.consecutive != 25:
                return
            self.switched = True
            n = len(e.recording.rows) - 1
            ref = BASE / "trials" / e.root.name
            done = read(ref / "done.json")
            with np.load(checked(ref / "replay.npz", done["sha256"]["replay.npz"])) as z:
                for k in ("command", "qpos", "qvel", "ctrl_full", "warmstart", "qacc"):
                    np.testing.assert_array_equal(row[k], z[k][n], err_msg=k)
                arms = z["command"][:, 28:34]
            fingers = e.sim.targets[34:56].copy()
            save(
                e.root / "switch.json",
                dict(index=n, first=n - 24, time_s=e.sim.data.time, fingers=fingers, arm_reference=str(ref)),
            )
            original = e.sim.set_target

            def applied(q: np.ndarray, side: str) -> None:
                q = q.copy()
                ix = len(e.recording.rows)
                assert side == "right" and q.shape == (28,)
                if ix < len(arms):
                    q[:6] = arms[ix]
                q[6:] = fingers
                return original(q, side=side)

            e.sim.set_target = applied

    return FixHold, assess


def validate_first(v: dict) -> None:
    import csv

    original_validate(v)
    name = batch.dynamic.name(v)
    p = DEST / "trials" / name
    sw = read(p / "switch.json")
    n = sw["index"]
    with np.load(p / "replay.npz") as z, np.load(BASE / "trials" / name / "replay.npz") as a:
        for k in ("time_s", "phase", "qpos", "qvel", "command", "ctrl_full", "warmstart", "qacc"):
            np.testing.assert_array_equal(z[k][: n + 1], a[k][: n + 1])
        assert not z["table_contacts"][n - 24 : n + 1].any()
        assert (z["command"][n:, 34:] == sw["fingers"]).all()
        assert np.ptp(z["qpos"][n:, 34:56], axis=0).max() > 0
        assert z["phase"][-1] == "hold" and sum(z["phase"] == "hold") == 500 and sum(z["phase"] == "lift") == 1250
        with (p / "decisions.csv").open() as f:
            after = [x for x in csv.DictReader(f) if float(x["time_s"]) >= sw["time_s"]]
        assert after and after[-1]["phase"] == "hold"
        save(
            DEST / "smoke.json",
            dict(case=name, passed=True, frames=len(z["phase"]), switch=n, post_decisions=len(after)),
        )
        print("Smoke passed", read(DEST / "smoke.json"), flush=True)


if __name__ == "__main__":
    old = read(BASE / "run_manifest.yaml")
    assert old["runtime"] == batch.dynamic.runtime_id()
    verified = checked(BASE / "verified.json", old["hashes"][str(BASE / "verified.json")])
    assert read(verified) == batch.population()
    save(DEST / "verified.json", read(verified))
    batch.dynamic.imports = imports
    batch.manifest = manifest
    batch.validate_first = validate_first
    batch.main()
