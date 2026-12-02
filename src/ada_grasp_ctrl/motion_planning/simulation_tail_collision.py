"""Strict active-hand/table planning for the active-arm simulation release tail."""

from .failure import CandidatePlanningFailure
from .placement_collision import NUMERICAL_EPS, ROBOT_TOLERANCE, Observation, PlanningScene


POLICY = "simulation_tail_hand_table"


class SimulationTailScene(PlanningScene):
    """Tighten active-hand/table contact to 10 micrometers; retain every other gate.

    Only the live boundary's existing geom pairs may temporarily exceed that
    tolerance along an edge, with nonincreasing penetration. Point/goal queries
    remain strict. This class is instantiated only by active-arm simulation tail
    planning; neither controller contacts nor hardware collision policies change.
    """

    def __init__(self, sim: object, side: str | list[str]) -> None:
        super().__init__(sim, side, simulation_planning=True)
        self.initial_hand_table = self.observe(sim.data).hand_table.copy()

    def observe(self, data: object) -> Observation:
        """Classify actual active-hand/table geom pairs, preserving all other violations."""
        result = super().observe(data)
        # Replace this one legacy 10 mm gate. Existing boundary contacts are
        # handled by the directed rule even when initially deeper than 10 mm.
        result.forbidden = [
            row
            for row in result.forbidden
            if not (
                row.get("category") == "robot_table"
                and len(row.get("sides", [])) == 1
                and row["sides"][0] in self.sides
                and row.get("hand_bodies")
            )
        ]
        for contact in data.contact:
            geoms = tuple(sorted(int(g) for g in contact.geom))
            bodies = [int(self.model.geom_bodyid[g]) for g in geoms]
            labels = [self.sim.body_labels[b] for b in bodies]
            active = set(labels) & set(self.sides)
            if "table" not in labels or not active:
                continue
            hand = bodies[labels.index(next(iter(active)))]
            if hand not in self.sim.hand_body_ids:
                continue
            distance = float(contact.dist)
            if distance >= -ROBOT_TOLERANCE:
                continue
            result.hand_table[geoms] = min(result.hand_table.get(geoms, float("inf")), distance)
        for pair, distance in result.hand_table.items():
            result.forbidden.append(
                dict(
                    category="robot_table",
                    policy=POLICY,
                    pair=pair,
                    distance_m=distance,
                    penetration_m=-distance,
                    tolerance_m=ROBOT_TOLERANCE,
                    bodies=[self.model.body(int(self.model.geom_bodyid[g])).name for g in pair],
                )
            )
        return result

    def edge_forbidden(self, current: Observation, previous: Observation | None) -> list[dict]:
        """Permit only original contacts that get no deeper; never permit recontact."""
        prior = self.initial_hand_table if previous is None else previous.hand_table
        allowed = {
            pair
            for pair, distance in current.hand_table.items()
            if pair in self.initial_hand_table
            and pair in prior
            and distance >= prior[pair] - NUMERICAL_EPS
            and distance >= self.initial_hand_table[pair] - NUMERICAL_EPS
        }
        return [row for row in current.forbidden if row.get("policy") != POLICY or tuple(row["pair"]) not in allowed]

    def require_clear_goal(self, q: object) -> None:
        """Reject a final pose that still relies on the initial-contact exception."""
        rows = [row for row in self.query(q).forbidden if row.get("policy") == POLICY]
        if rows:
            raise CandidatePlanningFailure(self.mode, dict(reason="hand_table_goal_not_separated", contacts=rows))

    def policy_report(self) -> dict:
        """Expose the numerical gate and immutable measured boundary for replay audits."""
        return dict(
            name=POLICY,
            penetration_tolerance_m=ROBOT_TOLERANCE,
            initial_contacts=[
                dict(pair=pair, distance_m=distance) for pair, distance in self.initial_hand_table.items()
            ],
            initial_contact_rule="nonincreasing_penetration_until_separated_no_recontact",
            goal_rule="no_hand_table_penetration_above_tolerance",
        )
