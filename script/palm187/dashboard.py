"""Self-contained, network-free charts for local review and Notion embedding."""

import json
from pathlib import Path

from provenance import read


def render(folder: Path) -> None:
    """Build an interactive view from this invocation's summary tables."""
    data = {}
    for name in ("overall", "by_mass", "by_object", "by_object_mass"):
        data[name] = [
            [
                r["group"],
                r.get("mass_g"),
                r.get("key"),
                r["v5_clean"],
                r["n"],
                r["episode_peak_N_median"],
                r["hold_mean_N_mean"],
                r["stable_window"],
                r["rot_max_deg_mean"],
                r["trans_max_mm_mean"],
            ]
            for r in read(folder / (name + ".json"))
        ]
    data["pairs"] = [
        [i["first"], i["second"], i["won"], i["lost"], i["n"]]
        for i in read(folder / "contrasts.json")
        if i["split"] == "all"
    ]
    page = Path(__file__).with_name("dashboard.html").read_text()
    (folder / "dashboard.html").write_text(
        page.replace("__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    )
