"""Focused controller regression tests using synthetic contact observations."""

import unittest
from types import SimpleNamespace
from decay import DecayMemory


class TestDecay(unittest.TestCase):
    def setUp(self) -> None:
        self.contacts = [dict(hand_side="right", body1_name=f"right_{d}_link") for d in ("thumb", "index", "middle")]
        self.fb = SimpleNamespace(last=self.contacts, grip=9.75)
        self.t = SimpleNamespace(fired=False, duration=0, pending=[], key=1)
        self.m = DecayMemory(self.fb, 5, 0.6)
        self.m.slip = 2.0

    def step(self, t: float) -> float:
        return self.m.decision(t, [self.t], 4.0)["slip_n"]

    def test_continuous(self) -> None:
        self.assertEqual([self.step(t) for t in [0, 0.4, 0.5, 0.5, 0.6, 0.7, 0.8, 0.9]], [2, 2, 1.5, 1.5, 1, 0.5, 0, 0])

    def test_brief_faults(self) -> None:
        for fault in ("signal", "force", "contact"):
            self.step(0)
            self.t.pending = [{}] if fault == "signal" else []
            self.fb.grip = 9.74999 if fault == "force" else 9.75
            self.fb.last = self.contacts[1:] if fault == "contact" else self.contacts
            self.m.sample(0.496, [self.t], 4)
            self.t.pending = []
            self.fb.grip = 9.75
            self.fb.last = self.contacts
            self.assertEqual(self.step(0.5), 2)
            self.assertEqual(self.step(1), 1.5)
            self.setUp()

    def test_priority_and_cap(self) -> None:
        self.fb.grip = 40
        self.step(0)
        self.t.pending = [{}]
        self.assertEqual(self.step(0.5), 4)
        self.t.fired = True
        self.assertEqual(self.step(0.6), 6)
        self.m.slip = 20
        self.assertEqual(self.step(1.2), 20)
        self.assertEqual(self.m.info["decay_mode"], "cap")

    def test_fractional_cap(self) -> None:
        for s in (18, 18.5, 19, 19.5, 20):
            self.setUp()
            self.m.slip = s
            self.t.pending = [{}]
            self.assertEqual(self.step(0), 20)
            self.assertEqual(self.m.events[-1]["slip"], 20)
            self.assertEqual(self.m.held, 28)
            self.assertTrue(self.m.info["cap_hit"])

    def test_load_snapshot(self) -> None:
        self.step(0)
        self.m.snapshot = 6
        self.assertEqual(self.step(0.5), 2)
        self.assertEqual(self.m.held, 14)
        self.assertFalse(self.m.info["grip_ok"])


if __name__ == "__main__":
    unittest.main()
