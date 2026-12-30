"""Preflight new equality models without stepping or replanning."""

from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from ada_grasp_ctrl.pipeline.simulation_executor import SimulationExecutor
from ada_grasp_ctrl.pipeline.simulation_weld import WristWeld
from .frozen import OUT, checked, save
from .ideal_inputs import inputs, probe
from .weld_scene import augmented, RUN


def build(r: dict, root: Path) -> SimulationExecutor:
    """Certify the archived trajectory against the new inactive-weld scene."""
    s = augmented(r)
    with np.load(checked(OUT / "plans" / r["candidate"] / r["file"], r["trajectory"])) as f:
        ref = dict(f)
    e = SimulationExecutor(s, s.plan, s.cfg, root, mpc_settings=s.job["settings"], approach=ref)
    assert e.trial.mass == 0.1 and e.trial.scene_mu == 0.6 and e.mpc_settings["physical_friction"] == 0.6
    assert not e.mpc_running and not e.sim.data.eq_active[0]
    return e


def validate(r: dict) -> dict:
    """Check old identity, 250 Hz arm and hand samples, FK and initial conditions."""
    row = probe(r)
    with TemporaryDirectory(dir=RUN) as tmp:
        e = build(r, Path(tmp))
        w = WristWeld(e.sim, e.approach)
        d = e.sim.data
        q, v, t = d.qpos.copy(), d.qvel.copy(), d.time
        with w.scoped():
            pos = []
            for i in range(w.end + 1):
                w.drive(i)
                pos.append(d.mocap_pos[0].copy())
            np.testing.assert_allclose(pos, e.approach["wrist"], atol=1e-13, rtol=0)
        np.testing.assert_array_equal(d.qpos, q)
        np.testing.assert_array_equal(d.qvel, v)
        assert d.time == t
    return row


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(validate, inputs()))
    save(RUN / "verified.json", rows)
    print("Verified", len(rows), "original references, settled states, FK and model checks without stepping.")
