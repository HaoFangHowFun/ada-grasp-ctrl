"""Control values at decisions and native measurements at the current frame."""

from html import escape
import numpy as np
from frames import DIGITS, GROUPS, OLDGROUPS, predicted
from metrics import losses
from signals import sample, events


def fmt(x: float | None) -> str:
    return "NA" if x is None else f"{x:.2f}"


def prepare(r: object) -> None:
    r.geometry = None
    if (r.path / "geometry_stats.npz").exists():
        with np.load(r.path / "geometry_stats.npz") as z:
            r.geometry = dict(z)
    r.track_error = np.abs(r.angles - r.f["command"][:, 34:])

    def find(key):
        return next(
            (int(i) for i, t in zip(r.starts, r.ticks) if any(v[key] for v in t.get("digits", {}).values())), None
        )

    rec, _ = losses(r)
    ev = events(r)
    r.events.update({"Clear event": r.clear})
    r.events.update(Slip=ev["onset"], Confirmed=ev["confirm"])
    r.events.update(
        {
            "Lost digit": find("lost"),
            "Re-contact": find("triggered"),
            "Sustained": min((int(e["reacquired"]) + 24 for e in rec if e["sustained"]), default=None),
            "Max penetration": int(r.geometry["hand"].argmax()) if r.geometry else None,
            "Max force": int(r.f["grip"].argmax()),
            "Protection": r.end if r.info["error"] else None,
            "Add force": next(
                (int(i) for i, t in zip(r.starts, r.ticks) if t.get("raised") or t.get("raised_gamma")), None
            ),
        }
    )


def panel(r: object, i: int, side: int, playing: bool, detail: bool = False) -> str:
    color = ["#54dfcb", "#ffbe72"][side]
    f = r.f
    stop = i > r.end
    i = max(0, min(i, r.end))
    t = r.tick(i) or {}
    mode = {">=": "≥", "<=": "≤", "=": "=", "Soft": f"Soft ×{t.get('wf')}", None: "NA"}[t.get("mode")]
    a = t.get("target")
    b = t.get("predicted_n")
    deficit = max(0, a - b) if a is not None and b is not None and t.get("mode") in ["Soft", ">="] else None
    p = r.contacts(i)
    err = r.track_error[i]
    j = int(err.argmax())
    k = r.ids[i]
    status = "NA" if not t else "Accepted" if t["solver"]["accepted"] else "Rejected · hold_current"
    geo = "NA"
    if r.geometry:
        pair = r.geometry["pair"][i]
        geo = f"{r.geometry['hand'][i]:.3f} mm · {pair[0]}/{pair[1]}" if pair[0] >= 0 else "0.000 mm · no pair"
    digits = t.get("digits", {})
    rows = extra = ""
    for idx, (name, pred) in enumerate(zip(DIGITS, predicted(t or None))):
        pts = p[p[:, 1] == idx]
        net = np.linalg.norm(pts[:, 9:12].sum(axis=0))
        v = digits.get(name.lower())
        mark = "*" if name.lower() in t.get("required", []) else ""
        col = "#f2ab7e" if v and v["lost"] else "#f6fcff" if len(pts) else "#8fa7bf"
        rows += f"""<tr style="color:{col}"><td>{name}{mark}</td><td>{fmt(pred)}</td>
        <td>{f["normal_n"][i, idx]:.2f}</td><td>{f["vertical_n"][i, idx]:+.2f}</td>
        <td>{net:.2f}</td><td>{len(pts)}</td></tr>"""
        if v and (detail or v["lost"] or v["reacquired"]):
            why = v["blocked_reason"] or (
                "K+" if v["triggered"] else "would" if v["would_trigger"] else "back" if v["reacquired"] else "—"
            )
            extra += f"""<div>{name[:2]} {"✓" if v["observed_loaded"] else "·"} {v["lost_s"]:.1f}s {why}
            ρ{fmt(v["ratio_cmd"])} +{fmt(v["remaining"])} ↺{fmt(v["recovery_time"])}</div>"""
    state = escape(str(r.info["error"] or r.info["status"])) if stop or i == r.end else "▶" if playing else "Ⅱ"
    last = t.get("last_raise")
    if stop or i == r.end:
        state = "STOP · " + state
    a1 = sample(r, i)
    ts = r.rel(i)
    stamp = f"{ts:+.3f}" if ts is not None else "NA"
    rate = a1.get("speed_mm_s", "NA")
    inc = a1.get("added_n", "NA")
    step = a1.get("step_n", "NA")
    return f"""<section data-run="{r.info["run_id"]}" data-frame="{i}" style="border-top:3px solid {color}">
    <b style="color:{color}">{"LR"[side]} · {r.group} {(OLDGROUPS | GROUPS)[r.group]} ·
    {r.info["pose"]} / {r.info["mass"]} g</b>
    <div class="target" style="color:{color}">Target Squeeze Force {mode} {fmt(a)} N</div>
    <b>Actual {f["grip"][i]:.2f} N · Predicted {fmt(b)} N</b>
    <div>Base {fmt(t.get("base"))} · Slip +{fmt(t.get("slip_n"))} · Deficit {fmt(deficit)} N</div>
    <div>Fz {fmt(f["hand_fz"][i])} · solve {fmt(t.get("fz"))} · ref {fmt(t.get("load_ref"))} N</div>
    <div style="color:{color}">Lift {stamp} s · {rate} mm/s · {fmt(a1.get("nominal_mm"))} mm</div>
    <div>Step +{inc} / {step} N · Wrist − COM {fmt(a1.get("gap_mm"))} mm</div>
    <div>Memory {fmt(t.get("memory"))} {t.get("memory_active", "NA")} ·
    Slide {t.get("sliding", "NA")} · ↑{fmt(last) + "s" if last is not None else "NA"}</div>
    <div>Table {f["table_fz"][i]:.2f} N · Δh {r.height[i]:+.2f} mm · {r.ms[i] / 1000:.3f}s</div>
    <div>{r.phase(i)} · tick {k if k >= 0 else "NA"} / step {i} · {state}</div>
    <div>{status} · rejects {r.rejections[k] if k >= 0 else 0} · SAT {f["saturated"][i].sum()}</div>
    <div>Err {np.degrees(err[j]):.2f}° {r.md["names"][34 + j][6:]} · min {np.degrees(-r.excess[i].max()):.2f}°</div>
    <div>Depth {geo} · CMC {f["torque"][i, 51]:+.2f} Nm</div>
    <table><tr><th>* req.</th><th>Pred</th><th>Fn</th><th>Fz</th><th>|F|</th><th>pts</th></tr>{rows}</table>
    <div style="color:{color}">{extra}</div></section>"""


def charts(runs: list, anchors: list, lo: int, hi: int, axis) -> str:
    parts = ['<svg viewBox="0 0 850 212" width="100%">']
    for j, label in enumerate(["Fn / demand", "Base / slip", "Prediction", "Lost / K+", "Depth mm", "Error °"]):
        y = 3 + 35 * j
        data = []
        for k, r in enumerate(runs):
            if j in [0, 4, 5]:
                a = [r.f["grip"], r.geometry["hand"] if r.geometry else None, np.degrees(r.track_error.max(axis=1))][
                    [0, 4, 5].index(j)
                ]
                if a is not None:
                    data.append((k, False, np.arange(len(a)), a))
            for key, dash in [
                [("target", True)],
                [("base", False), ("slip_n", True)],
                [("predicted_n", False)],
                [("lost", False), ("triggered", True)],
                [],
                [],
            ][j]:
                ix = np.repeat(np.r_[r.starts, r.end], 2)[1:-1]
                a = [
                    sum(v[key] for v in t["digits"].values())
                    if key in ["lost", "triggered"] and "digits" in t
                    else t.get(key)
                    for t in r.ticks
                ]
                if any(v is not None for v in a):
                    data.append((k, dash, ix, np.repeat(np.array(a, float), 2)))
        high = max([1.0] + [np.nanmax(a) for _, _, _, a in data])
        parts.append(
            f'<text x="4" y="{y + 12}" fill="white">{label}</text>'
            f'<text x="4" y="{y + 26}" fill="#abc">0–{high:.2f}</text>'
            f'<path d="M96 {y + 31}h740" stroke="#476180"/>'
        )
        for k, dash, ix, a in data:
            coords = []
            pen = "M"
            for i, v in zip(ix, a):
                if np.isnan(v):
                    pen = "M"
                    continue
                coords.append(
                    f"{pen}{96 + 740 * (axis(k, int(i - anchors[k])) - lo) / (hi - lo):.1f},"
                    f"{y + 30 - 28 * v / high:.1f}"
                )
                pen = "L"
            col = ["#54dfcb", "#ffbe72"][k]
            parts.append(
                f'<path d="{"".join(coords)}" stroke="{col}" stroke-width="1.4" fill="none" '
                f'stroke-dasharray="{"4 3" if dash else "none"}"/>'
            )
    return "".join(parts)
