"""Regression tests for the opt-in simulation benchmark, with no external dataset required."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch
import numpy as np
import yaml
from ada_grasp_ctrl.paths import project_root
from ada_grasp_ctrl.pipeline.load_feedback import Feedback

SCRIPTS = project_root() / "script/palm187"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    from runner import case, completed, signature, subset, validate, write
    from provenance import sha
    from report import contrasts


class Palm187(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = yaml.safe_load((project_root() / "config/benchmarks/friction.yaml").read_text())

    def test_matrix(self) -> None:
        validate(self.cfg)
        exps = self.cfg["experiments"]
        self.assertEqual(list(exps), "A B C D E F".split())
        self.assertEqual(exps["F"], dict(exps["E"], mpc_mu=0.6))
        self.assertEqual(exps["D"]["overrides"], {"target_normal_force": 15})
        self.assertEqual(subset(list(exps), ["F", "B"]), ["B", "F"])
        with self.assertRaises(ValueError):
            subset([100, 400], [200])
        for change in [dict(mpc_mu=0.3), dict(physical_mu=np.nan), dict(ratio=-1), dict(overrides={"lock_rp": True})]:
            bad = deepcopy(self.cfg)
            bad["experiments"]["A"].update(change)
            with self.assertRaises(ValueError):
                validate(bad)

    def test_unified_mu_and_legacy(self) -> None:
        from ada_grasp_ctrl.pipeline.native_adaptive import Memory, target

        cfg = yaml.safe_load((project_root() / "config/benchmarks/force_matched.yaml").read_text())
        validate(cfg)
        groups = cfg["experiments"]
        self.assertEqual(cfg["reuse"]["groups"], {"P100": "B", "P200": "C"})
        self.assertEqual(groups["CG19"]["overrides"]["target_normal_force"], 19)
        self.assertEqual(target(-8, 10, 2), 26)
        for name, mu in (("LA03", 0.3), ("LA06", 0.6)):
            self.assertTrue(groups[name]["unified_mu"])
            self.assertEqual(groups[name]["mpc_mu"], mu)
            memory = Memory(mu=mu)
            memory.snapshot = 10
            memory.slip = 2
            a = memory.decision(0, [], -8)
            self.assertAlmostEqual(a["base"] + a["slip_n"], 12 / mu + 2)
            self.assertEqual(target(0, None, 0, mu=mu), 5)
        for mu in (0, -1, np.nan):
            with self.assertRaises(ValueError):
                Memory(mu=mu)

    def test_scene_mu_checks_without_overwrite(self) -> None:
        contact = SimpleNamespace(friction=np.array([[0.5, 0.5, 0.02, 0.0001, 0.0001]]))
        sim = SimpleNamespace(model=None, data=SimpleNamespace(contact=contact))
        trial = SimpleNamespace(scene_mu=0.6, sim=sim)
        with self.assertRaises(ValueError):
            Feedback.contacts(trial)
        self.assertEqual(contact.friction[0, 0], 0.5)
        contact.friction[:, :2] = 0.6
        Feedback.contacts(trial)

    def test_fingerprints(self) -> None:
        j = dict(
            id="trial",
            plan="frozen",
            source="controller",
            pre="state",
            reset="reset",
            model="physics",
            protocol="eval",
            control={"mu": 0.3},
            exp=self.cfg["experiments"]["E"],
        )
        j["fingerprint"] = signature(j)
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            root = case(d, j)
            root.mkdir(parents=True)
            write(root / "case.json", dict(j, started=1))
            write(
                root / "done.json",
                dict(id="trial", fingerprint=j["fingerprint"], sha256={"case.json": sha(root / "case.json")}),
            )
            self.assertIsNotNone(completed(d, j))
            for key in ("source", "protocol", "model", "pre", "reset", "plan", "control", "exp"):
                other = dict(j, **{key: "changed"})
                other["fingerprint"] = signature(other)
                self.assertIsNone(completed(d, other))
            with (root / "case.json").open("a") as f:
                f.write(" ")
            with self.assertRaises(ValueError):
                completed(d, j)

    def test_contact_override_and_default(self) -> None:
        import ada_grasp_ctrl.pipeline.load_feedback as feedback

        for pair in ([0, 1], [1, 0]):
            c = SimpleNamespace(geom=pair, friction=np.array([0.8, 0.8, 0.02, 0.0001, 0.0001]))
            sim = SimpleNamespace(
                model=SimpleNamespace(geom_bodyid=np.array([4, 5])), data=SimpleNamespace(contact=[c])
            )
            trial = SimpleNamespace(sim=sim, obj=4, adapter=SimpleNamespace(hand_ids={5}))
            with patch.object(feedback, "mujoco"):
                Feedback.contacts(trial)
                np.testing.assert_array_equal(c.friction, [0.5, 0.5, 0.02, 0.0001, 0.0001])
                trial.hand_sliding_mu = 0.6
                Feedback.contacts(trial)
                np.testing.assert_array_equal(c.friction, [0.6, 0.6, 0.02, 0.0001, 0.0001])

    def test_pairing(self) -> None:
        rows = []
        for n, (a, b) in enumerate([(0, 1), (0, 0), (1, 0), (1, 1)]):
            for k, score in [("A", a), ("B", b)]:
                rows.append(
                    dict(
                        candidate=str(n),
                        mass_g=100,
                        key="jar",
                        group=k,
                        v5_clean=score,
                        stable_window=0,
                        pre=str(n),
                        reset="r",
                        original="o",
                        initial_sha256="i",
                        reason="test",
                        method="position",
                        ratio=1,
                        physical_mu=0.8 if k == "A" else 0.6,
                        hand_mu=0.8 if k == "A" else 0.6,
                        mpc_mu=None,
                        overrides={},
                    )
                )
        results, pairs = contrasts(rows, [("A", "B")])
        self.assertEqual(len(pairs), 4)
        for key in ("both", "won", "lost", "neither"):
            self.assertEqual(results[0][key], 1)
        rows[1]["initial_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            contrasts(rows, [("A", "B")])
