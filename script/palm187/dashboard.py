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
    if {r[0] for r in data["overall"]} == {"A", "B", "C"} and (folder.parents[1] / "run_manifest.yaml").exists():
        import yaml

        manifest = yaml.safe_load((folder.parents[1] / "run_manifest.yaml").read_text())
        if "closing_v1" in manifest["config"].get("reuse", {}):
            page = page.replace(
                "灰色為舊基線，手物摩擦 0.5，其他接觸 0.8。綠色為新實驗。",
                "LA06 · A 1×、B 2×、C 3×（最短執行 2.75×）。",
            )
            page = page.replace(
                "A 與舊 Position 同時改變手物摩擦與擠壓，舊 Position 與 C 的手物及其他接觸摩擦變動方向相反。",
                "僅改變 Grasp 與 Squeeze 的參考及握力斜坡，速度上限不變。",
            )
    if {r[0] for r in data["overall"]} == {f"{c}x{s}" for c in ("P100", "P200", "LA06") for s in (1, 2, 3)}:
        page = page.replace(
            "灰色為舊基線，手物摩擦 0.5，其他接觸 0.8。綠色為新實驗。",
            "P100、P200 為位置控制，LA06 為負載自適應。x 後為閉合倍率。",
        )
        page = page.replace(
            "A 與舊 Position 同時改變手物摩擦與擠壓，舊 Position 與 C 的手物及其他接觸摩擦變動方向相反。",
            "九組均使用相同物理摩擦。",
        )
    (folder / "dashboard.html").write_text(
        page.replace("__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    )
