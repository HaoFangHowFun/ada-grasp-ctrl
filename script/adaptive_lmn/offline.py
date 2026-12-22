"""Verify the extracted handoff and the pairing using only the standard library."""

import csv
import hashlib
import itertools
from pathlib import Path

root = Path(__file__).resolve().parent.parent


def table(name: str) -> list:
    with (root / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        h = hashlib.sha256()
        with (root / name).open("rb") as f:
            for block in iter(lambda: f.read(1048576), b""):
                h.update(block)
        assert h.hexdigest() == digest, name
    trials = table("trials")
    raw = table("raw_index")
    target = set(itertools.product("ILMN", "c0263 c0245 c0233 c0249 c0255".split(), ("400", "600", "800")))
    assert {(a["group"], a["pose"], a["mass"]) for a in trials} == target
    ids = {r["run_id"] for r in trials}
    assert len(ids) == len(raw) == len(trials) == 60
    assert len({r["run_path"] for r in raw}) == 60
    for name in ["raw_index", "initial", "events", "audit", "fk"]:
        data = table(name)
        assert len(data) == 60 and {r["run_id"] for r in data} == ids
    for r in raw:
        assert r["status"] == ("historical" if r["group"] == "I" else "new")
        assert r["source_batch"] == r["run_id"].split("/")[0]
        assert int(r["exit_code"]) == int(int(r["rejected"]) > 0)
    for g, expected in zip("ILMN", [(3, 4, 2), (3, 4, 2), (3, 2, 2), (3, 2, 2)]):
        counts = tuple(
            sum(a["clean"] == "True" for a in trials if a["group"] == g and a["mass"] == m)
            for m in ("400", "600", "800")
        )
        assert counts == expected
    assert len(table("paired")) == len(table("paired_events")) == 90
    assert len(table("aligned")) == 660
    assert len(table("prelift")) == 45
    print("PASS SHA256, 15 historical + 45 new, clean counts, event and paired coverage")


if __name__ == "__main__":
    main()
