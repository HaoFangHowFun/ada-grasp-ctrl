"""Build the interactive local report from reduced tables and standalone SVG charts."""

from pathlib import Path
import json
from position_charts import CAPTIONS
from position_records import OUT
from provenance import read


def select(records: list, fields: str) -> list:
    """Keep the portable report small. Full precision remains in the companion tables."""
    return [{key: row.get(key) for key in fields.split()} for row in records]


def render() -> None:
    """Generate the HTML report without external scripts, fonts, or network access."""
    summary = read(OUT / "summary.json")
    pairs = read(OUT / "paired_overall.json")
    trials = read(OUT / "trials.json")
    data = dict(
        captions=CAPTIONS,
        summary=select(
            summary,
            "analysis cohort split value group n success success_pct "
            "grasp_seconds_mean squeeze_seconds_mean closing_s_mean "
            "episode_seconds_mean pre_mm_n pre_mm_mean pre_mm_median pre_mm_p95 "
            "pre_deg_mean pre_deg_median pre_deg_p95 "
            "final_mm_n final_mm_mean final_deg_mean inhand_mm_mean inhand_deg_mean "
            "grasp_N_mean squeeze_N_mean end_N_mean lift_N_mean hold_N_mean episode_N_mean pooled_N carry_N_mean "
            "p95_N_mean integral_Ns_mean peak_N_mean peak_N_max penetration_mm_max severe severe_clean new_severe "
            "peak_contact_N_max high_peak high_contact collision joint_failure "
            "solver_degraded limit_max_deg_max failures",
        ),
        pairs=select(
            pairs,
            "analysis first second cohort n gained lost both neither delta_pp closing_s_delta pre_mm_n "
            "pre_mm_delta pre_deg_delta final_mm_delta final_deg_delta "
            "inhand_mm_delta inhand_deg_delta episode_N_delta "
            "integral_Ns_delta peak_N_delta pre_mm_median_delta pre_deg_median_delta",
        ),
        effects=read(OUT / "speed_effect_overall.json"),
        flags=select(
            [r for r in trials if r["severe"] or r["high_peak"] or r["high_contact"]],
            "candidate mass_g group severe new_severe v5_clean reason depth_phase penetration_mm peak_N peak_contact_N "
            "high_peak high_contact sensitivity common9 common3",
        ),
    )
    html = Path(__file__).with_name("position_report.html").read_text()
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    (OUT / "index.html").write_text(html.replace("__DATA__", payload))


if __name__ == "__main__":
    render()
