"""Integer local search with explicit non-monotone and no-success branches."""


def next_points(grid: list, observed: dict) -> list:
    """Return untested integers required by the current results."""
    assert set(grid) <= set(observed)
    hits = sorted(t for t, v in observed.items() if v)
    if not hits:
        gap = set(range(grid[0], grid[-1] + 1)) - observed.keys()
        if gap:
            return sorted(gap)
        return sorted(set(range(grid[-1] + 1, grid[-1] + 1 + grid[-1] - grid[-2])) - observed.keys())
    if any(not v and t > hits[0] for t, v in observed.items()):
        return sorted(set(range(1, max(observed) + 1)) - observed.keys())
    coarse = sorted(t for t in grid if observed[t])
    if not coarse:
        return []
    upper = coarse[0]
    lower = max([t for t in grid if t < upper], default=0)
    return sorted(set(range(lower + 1, upper)) - observed.keys())
