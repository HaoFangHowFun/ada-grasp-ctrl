"""Recorded values only. Simulation observations and frame-end forces have distinct timestamps."""

from html import escape
import numpy as np
from frames import DIGITS, GROUPS, minimum, predicted


def fmt(n):
    return "—" if n is None else f"{n:.2f}"


def panel(r, i, side, playing):
    color = ["#54dfcb", "#ffbe72"][side]
    name = f"{'RL'[1 - side]} · {r.group} {GROUPS[r.group]} · {r.info['pose']} / {r.info['mass']} g"
    head = (
        f'<section data-run="{r.info["run_id"]}" data-frame="{i}" style="border-top:3px solid {color}">'
        f'<b style="color:{color}">{name}</b>'
    )
    if i < 0 or i > r.end:
        return (
            head
            + ("<p>尚未開始</p>" if i < 0 else "<p>已結束 · " + escape(r.info["error"] or r.info["status"]) + "</p>")
            + "</section>"
        )
    t = r.tick(i)
    f = r.f
    target, per, extra, pred = minimum(t)
    mode = {">=": "≥", "<=": "≤", "=": "=", None: ""}[t["mode"] if t else None]
    pn = predicted(t)
    j = r.ids[i]
    obs = t["fz"] if t else None
    label = "control" if t and r.group == "E" and t["stage"] == 3 else "diagnostic only"
    slip = r.last_slip[i]
    last = ""
    if slip >= 0:
        digits = {DIGITS[int(p[1])] for p in r.contacts(slip) if int(p[0]) in r.slip_tracks[slip]}
        last = f" · {r.ms[slip] / 1000:.3f}s {','.join(sorted(digits))}"
    gamma = "off"
    if t and t["stage"] == 3:
        if r.group == "E":
            gamma = fmt(t["hand_gamma"])
        elif r.group in "ABCD":
            gamma = f"{min(t['gamma']):.1f}–{max(t['gamma']):.1f}"
    total, rows = f["grip"][i], ""
    for k, d in enumerate(DIGITS + ["Total"]):
        a, b, c, w = (
            (sum(t["minimum_n"]) if extra is not None else None, pred, total, sum(f["vertical_n"][i]))
            if k == 6
            else (per[k], pn[k], f["normal_n"][i, k], f["vertical_n"][i, k])
        )
        rows += (
            f"<tr><td>{d}</td><td>{fmt(a)}</td><td>{fmt(b) if b is not None else 'NA'}</td>"
            f"<td>{c:.2f}</td><td>{w:+.2f}</td></tr>"
        )
    torque = f["torque"][i, 51]
    rejected = bool(t and not t["solver"]["accepted"])
    status = "Rejected · Hold current" if rejected else "Accepted" if t else "—"
    state = "Playing" if playing else "Paused"
    clock = f"Lift {r.rel(i):+.3f}" if r.lift is not None else f"Sq {(i - r.squeeze) * 0.004:+.3f}"
    phase = r.phase(i)
    warning = []
    if f["saturated"][i].any():
        warning.append("SAT " + ",".join(r.md["names"][34 + k][6:] for k in np.flatnonzero(f["saturated"][i])))
    if max(r.excess[i]) > 0:
        warning.append("angle limit")
    if i == r.end or r.lift is None:
        warning.append(r.info["error"] or r.info["status"])
    if np.any(r.excess[i] > np.deg2rad(5)):
        warning.append("protection")
    diagnostic = "—" if obs is None else f"{obs:+.2f} / {abs(obs):.2f} N · {abs(obs) * 100:.2f} g"
    count = sum(e["time_s"] <= r.ms[i] / 1000 + 1e-6 for e in r.slips)
    fingers = np.count_nonzero(f["normal_n"][i, :5])
    step = r.ids[i - 1] if i else -1
    rejects = r.rejections[j] if t else 0
    tone = "#ff8484" if rejected else "#dae4f3"
    stop = r.meta.get("first_violation") or {}
    if stop and stop["time_s"] <= r.ms[i] / 1000 + 1e-6:
        warning.append(f"first {stop['joint']} {stop['time_s']:.3f}")
    return (
        head
        + f"""<div>{phase} · S{t["stage"] if t else "–"} · {r.ms[i] / 1000:.3f} s · {clock} s · {state}</div>
    <div class="target" style="color:{color}">Target Squeeze Force {mode} {fmt(target)} N</div>
    <div>Predicted Force <b>{fmt(pred) if pred is not None else "NA"} N</b> · Actual Force <b>{total:.2f} N</b></div>
    <div>External Load Fz / |Fz| · {label}</div><div>{diagnostic} equiv.</div>
    <div>Slip {count} · γ {gamma} · +{r.raises[j] if t else 0}{last}</div>
    <div>Δh {r.height[i]:+.2f} mm · Table {f["table_fz"][i]:.2f} N · {fingers} fingers</div>
    <div style="color:{tone}">{status} · rejects {rejects} · tick {j} / step {step}</div>
    <div>Pinky CMC {torque:+.2f} / ±{r.cap:.4f} N·m · {abs(torque / r.cap) * 100:.2f}%</div>
    <div>Angle {np.degrees(r.angles[i, 17]):.2f}° · margin {-np.degrees(r.excess[i, 17]):.2f}°</div>
    <table><tr><th>Finger</th><th>Min N</th><th>Pred N</th><th>Act N</th><th>Fz N</th></tr>{rows}</table>
    <div>Unallocated min {fmt(extra)} N · frame {i}</div>
    <div style="color:#ff9890">{escape(" · ".join(warning))}</div></section>"""
    )


def charts(runs, anchors, lo, hi):
    parts = ['<svg viewBox="0 0 850 153" width="100%">']

    def x(i, k):
        return 96 + 740 * (i - anchors[k] - lo) / (hi - lo)

    for j, title in enumerate(["Grip N", "|Fz| N", "Δh mm"]):
        y = 6 + 50 * j
        data = []
        for k, r in enumerate(runs):
            a = [r.f["grip"], abs(r.f["vertical_n"].sum(axis=1)), r.height][j]
            data.append((k, False, np.arange(len(a)), a))
            if j == 0:
                ix = np.repeat(np.r_[r.starts, r.end], 2)[1:-1]
                data.append(
                    (k, True, ix, np.repeat([t["target"] if t["target"] is not None else np.nan for t in r.ticks], 2))
                )
        low = min(0, *[np.nanmin(a) for _, _, _, a in data])
        high = max(1, *[np.nanmax(a) for _, _, _, a in data])
        parts.append(
            f'<text x="5" y="{y + 14}" fill="#c9d5e2">{title}</text>'
            f'<text x="5" y="{y + 31}" fill="#abbdd0">{low:.0f}…{high:.1f}</text>'
            f'<path d="M96 {y + 40}h740" stroke="#567085"/>'
        )
        for k, dash, ix, a in data:
            pen = "M"
            paths = []
            for i, v in zip(ix, a):
                if np.isnan(v):
                    pen = "M"
                    continue
                paths.append(f"{pen}{x(i, k):.1f},{y + 39 - 37 * (v - low) / (high - low):.1f}")
                pen = "L"
            clr = ["#54dfcb", "#ffbe72"][k]
            parts.append(
                f'<path d="{"".join(paths)}" stroke="{clr}" stroke-width="1.4" fill="none" '
                f'stroke-dasharray="{"5 3" if dash else "none"}"/>'
            )
    for k, r in enumerate(runs):
        before = None
        for i, t in zip(r.starts, r.ticks):
            if t["mode"] != before and t["mode"] is not None:
                op = {"<=": "≤", ">=": "≥", "=": "="}[t["mode"]]
                parts.append(f'<text x="{x(i, k)}" y="{12 + 16 * k}" fill="white">{op}</text>')
            before = t["mode"]
    for k, r in enumerate(runs):
        for key, clr in [("Slip", "#ffac52"), ("Rejection", "#fb6779"), ("Lift", "#c1c2ff")]:
            i = r.events[key]
            if i is not None:
                parts.append(f'<path d="M{x(i, k)} 4v145" stroke="{clr}" opacity=".55"/>')
    return "".join(parts)
