"""Explicit candidate-local planning failures; input and programming errors propagate."""


class CandidatePlanningFailure(ValueError):
    """A checked motion or IK search failed for one endpoint-feasible branch."""

    def __init__(self, stage: str, reason: object) -> None:
        self.stage = stage
        self.reason = reason
        super().__init__(f"{stage}: {reason}")
