"""Validate trial provenance against both B generations and derive explanatory subsets."""

from stats import labels, records, keys, get, common, shallow, groups, mean, values, mass, sub
from pathlib import Path
import json
from collections import Counter
from runner import digest

root = Path(__file__).resolve().parents[3]
archive = root.parent / "palm187_fb63f81/output"
hold = root.parent / "palm187_rotation_ablation/output"


def read(p):
    return json.loads(p.read_text())


sources = {
    x: read(folder / "source.json")
    for x, folder in [
        ("P", archive / "palm187_position_speed"),
        ("A", archive / "palm187_closing_speed"),
        ("C1", archive / "palm187_matched"),
        ("C", root / "output/five_benchmark_01"),
        ("new", hold / "palm187_hold200_01"),
        ("reuse", hold / "rotation_ablation_01"),
    ]
}
byid = {r["pair"]: r for r in read(hold / "palm187_hold200_01/verified.json")}
for g in labels:
    print(g, Counter(records[k][g]["info"]["source"][:9] for k in keys))
for k, s in sources.items():
    print(k, digest(s)[:9])
for k in keys:
    assert (
        records[k]["C1"]["info"]["fp"]
        == read(Path(records[k]["C"]["info"]["path"]) / "case.json")["parent_fingerprint"]
    )
    for g in labels:
        info = records[k][g]["info"]
        s = {"P2": "P", "F": {"no_switch": "A"}.get(byid[k]["mode"], byid[k]["mode"])}.get(g, g)
        assert info["source"] == digest(sources[s]), (g, s)
    assert get(k, "F", "strict") == byid[k]["B_ok"]
    if byid[k]["mode"] != "no_switch":
        assert abs(get(k, "F", "confirm_s") - byid[k]["switch_s"]) < 1e-10
        assert get(k, "A", "confirm_s") == get(k, "F", "confirm_s")
    for j in "grasp_mm grasp_deg squeeze_mm squeeze_deg pre_mm pre_deg".split():
        assert get(k, "A", j) == get(k, "F", j)
for scope in [common, shallow]:
    for g in groups:
        print(
            g,
            len(scope),
            " ".join(
                f"{mean(scope, g, v):.3f}"
                for v in (
                    "carry_N hold_end_N lift_H_mm lift_H_deg air_H_mm air_H_deg "
                    "air_H_down air_path_deg air_rate pre_mm pre_deg confirm_s"
                ).split()
            ),
        )
for g in groups:
    print(
        "valid",
        g,
        [
            (len(values(keys, g, s)), round(mean(keys, g, s), 2))
            for s in ["carry_N", "total_N", "pre_mm", "air_H_mm", "air_H_deg", "wait_s", "duration"]
        ],
    )
    print("mass", g, [round(mean(sub(common, x), g, "carry_N"), 3) for x in mass])
    print("short", [(k, get(k, g, "hold_end_s")) for k in keys if (get(k, g, "hold_end_s") or 0.5) < 0.5])
print("excluded", set(common) - set(shallow))
print("CG only1", [k for k in keys if get(k, "C1", "strict") > get(k, "C", "strict")])
print("CG only3", [k for k in keys if get(k, "C1", "strict") < get(k, "C", "strict")])
