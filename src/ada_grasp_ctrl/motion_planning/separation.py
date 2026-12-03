"""Forward-only contact history for nominal simulation Retreat."""

from dataclasses import dataclass
import time
from typing import Callable

import numpy as np

from .placement_collision import NUMERICAL_EPS, Observation, contacts


@dataclass
class ContactHistory:
    """Retain the shallowest depth of each still-touching original pair."""

    hand: dict
    table: dict
    previous: Observation

    @classmethod
    def initial(cls, observation: Observation) -> "ContactHistory":
        return cls(contacts(observation.hand), observation.hand_table.copy(), observation)

    def advance(self, observation: Observation, tolerance: float = NUMERICAL_EPS) -> tuple:
        """Return a new history or exact violations, without mutating the old branch."""
        bad = []
        values = []
        for category, old, current in (
            ("hand_object", self.hand, contacts(observation.hand)),
            ("hand_table", self.table, observation.hand_table),
        ):
            for pair, distance in current.items():
                if pair not in old or distance < old[pair] - tolerance:
                    bad.append(
                        dict(
                            category=category,
                            pair=pair,
                            distance_m=distance,
                            prior_distance_m=old.get(pair),
                            tolerance_m=tolerance,
                            reason="new_contact_or_recontact" if pair not in old else "increasing_penetration",
                        )
                    )
            values.append({pair: max(distance, old.get(pair, distance)) for pair, distance in current.items()})
        return ContactHistory(*values, observation), bad

    @property
    def clear(self) -> bool:
        return not self.hand and not self.table


class ForwardSeparation:
    """Validate ordered samples; never use this history as a symmetric RRT edge."""

    def __init__(self, scene: object, resolution: float, deadline: float, canceled: Callable) -> None:
        self.scene, self.resolution, self.deadline, self.canceled = scene, resolution, deadline, canceled
        self.last_failure = None

    def guard(self) -> None:
        if self.canceled():
            raise InterruptedError("Retreat canceled")
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Retreat validation deadline")

    def sample(self, q: np.ndarray, history: ContactHistory | None) -> ContactHistory | None:
        self.guard()
        observation = self.scene.query(q)
        self.guard()
        forbidden = self.scene.edge_forbidden(observation, None if history is None else history.previous)
        if forbidden:
            self.last_failure = forbidden
            return None
        if history is None:
            return ContactHistory.initial(observation)
        updated, bad = history.advance(observation)
        if bad:
            if hasattr(self.scene, "model"):
                for row in bad:
                    row["bodies"] = [
                        self.scene.model.body(int(self.scene.model.geom_bodyid[g])).name for g in row["pair"]
                    ]
            self.last_failure = bad
            return None
        return updated

    def edge(self, a: np.ndarray, b: np.ndarray, history: ContactHistory) -> ContactHistory | None:
        count = max(1, int(np.ceil(np.max(np.abs(b - a)) / self.resolution)))
        for index in range(1, count + 1):
            history = self.sample(b if index == count else a + (b - a) * (index / count), history)
            if history is None:
                return None
        return history

    def path(self, points: list[np.ndarray], *, require_clear: bool = True) -> bool:
        history = self.sample(points[0], None)
        for a, b in zip(points, points[1:]):
            if history is None:
                return False
            history = self.edge(a, b, history)
        if history is None:
            return False
        if require_clear and not history.clear:
            self.last_failure = "separation_incomplete"
            return False
        return True
