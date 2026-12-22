"""Project measured world vectors through each Viser client's current camera."""

import numpy as np
from scipy.spatial.transform import Rotation
from frames import DIGITS


def graphic(view: object, cam: object) -> str:
    r = view.r
    if r is None:
        return ""
    i = view.index
    pts = r.contacts(i)
    if not len(pts):
        return ""
    w, h = cam.image_width, cam.image_height
    R = Rotation.from_quat(np.roll(cam.wxyz, -1)).as_matrix()
    f = h / (2 * np.tan(cam.fov / 2))
    start = pts[:, 2:5] + view.shift
    end = start + pts[:, 5:8] * np.minimum(pts[:, 8:9] * view.scale.value / 1000, 0.115)
    v = (np.stack([start, end], axis=1) - cam.position) @ R
    pixels = v[:, :, :2] * f / np.maximum(v[:, :, 2:3], 1.0e-6) + [w / 2, h / 2]
    sat = {r.md["names"][34 + k].split("_")[1] for k in np.flatnonzero(r.f["saturated"][i])}
    content = [
        f'<svg data-step="{i}" viewBox="0 0 {w} {h}" style="pointer-events:none;'
        'position:fixed;inset:0;width:100vw;height:100vh;z-index:2">'
    ]
    mid = float(np.median(pixels[:, 0, 0]))
    slots = {-1: [], 1: []}
    for p, ((x, y), (a, b)), z in zip(pts, pixels, v[:, :, 2]):
        if min(z) < cam.near:
            continue
        digit = DIGITS[int(p[1])]
        color = "#ff4655" if digit.lower() in sat else "#ff9b0d" if p[15] else "#05e4bd"
        if view.arrows.value:
            theta = np.degrees(np.arctan2(b - y, a - x))
            length = np.hypot(b - y, a - x)
            size = min(9, length * 0.55)
            content.append(
                f'<g transform="translate({x:.2f} {y:.2f}) rotate({theta:.2f})">'
                f'<path d="M0 0H{length:.2f}" stroke="#0d253c" stroke-width="5"/>'
                f'<path d="M0 0H{length:.2f}" stroke="{color}" stroke-width="3"/>'
                f'<path d="M{length:.2f} 0l-{size:.2f} -{size * 0.55:.2f}v{size * 1.1:.2f}Z" '
                f'fill="{color}" stroke="#0d253c" stroke-width="1"/>'
                f'<circle r="3.6" '
                f'fill="{color}" stroke="#0d253c"/></g>'
            )
        flag = (
            (" SAT" if digit.lower() in sat else "")
            + (" SLIP" if p[15] else "")
            + (" CUT" if p[8] * view.scale.value > 115 else "")
        )
        if view.numbers.value:
            slots[
                (-1 if view.prefix == "/left" else 1) if len(view.parent.runs) == 2 else (-1 if x < mid else 1)
            ].append((y, x, f"{digit[:2]}{int(p[0])}  {p[8]:.2f} N{flag}", color))
    for side, items in slots.items():
        if not items:
            continue
        items.sort()
        cx = side * max(side * x for _, x, _, _ in items) + side * 98
        cx = np.clip(cx, 80, max(80, w - 392))
        base = np.mean([y for y, *_ in items]) - 12 * (len(items) - 1)
        for j, (y, x, label, color) in enumerate(items):
            cy = base + 24 * j
            content.append(
                f'<path d="M{x:.1f} {y:.1f}L{cx - side * 53:.1f} {cy:.1f}" stroke="#18374f" '
                f'stroke-width="1.3" opacity=".8"/>'
                f'<rect x="{cx - 76:.1f}" y="{cy - 10:.1f}" width="152" '
                f'height="20" rx="5" fill="#10263b" opacity=".93"/>'
                f'<text text-anchor="middle" x="{cx:.1f}" y="{cy + 4:.1f}" '
                f'font-size="12" fill="{color}" font-family="monospace">{label}</text>'
            )
    return "".join(content) + "</svg>"
