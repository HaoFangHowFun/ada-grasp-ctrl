"""Render synchronized measured poses with an orthogonal view of the mug roll."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLORS = ("#ffba79", "#5ef3cc", "#afbcff")
LABELS = ("N10   /   No grip cost", "H10   /   Hold initial grip", "L   /   Wrist locked")
WHITE = "#f5f8ff"
GRAY = "#aec3d6"
GOLD = "#ffe279"


@lru_cache
def font(size: int, bold: bool) -> ImageFont.FreeTypeFont:
    """Load the installed Latin UI font."""
    return ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)


def main(root: Path) -> None:
    """Use only recorded poses at common offsets from confirmed table support."""
    runs = []
    for row in ("N10", "H10", "L"):
        folder = root / row
        meta = json.loads((folder / "replay.json").read_text())
        e = meta["experiment"]
        with np.load(folder / "replay.npz") as f:
            v = {k: f[k] for k in ("time_s", "qpos", "grip", "tilt_deg", "grip_target", "phase")}
        v["zero"] = int(np.argmin(abs(v["time_s"] - e["support_s"])))
        v["open"] = np.flatnonzero(v["phase"] == "release_1")[-1] - v["zero"] if "release_2" in v["phase"] else None
        v["ramp"] = round(e["first_ramp_elapsed_s"] / 0.004)
        v["warning"] = ""
        if meta["outcome"] != "completed":
            steps = json.loads((folder / "mpc_episode.json").read_text())["steps"]
            rejected = [x["diagnostics"] for x in steps if not x["diagnostics"].get("solver", {}).get("accepted", True)]
            v["warning"] = (
                f"Degraded run   /   Solver fallback at {rejected[0]['time_s'] - e['support_s']:+.3f} s"
                if rejected
                else meta["outcome"]
            )
        runs.append(v)
    plan = json.loads((root / "H10/simulation_plan.json").read_text())
    normal = np.array(plan["target"]["table_plane_world"][:3])
    m = mj.MjModel.from_binary_path(str(root / "H10/scene.mjb"))
    d = mj.MjData(m)
    opt = mj.MjvOption()
    opt.geomgroup[:] = [0, 1, 1, 0, 0, 0]
    cam = mj.MjvCamera()
    cam.lookat[:] = [0.47, -0.523, -0.033]
    cam.elevation = -3
    cam.azimuth = 0
    cam.distance = 0.335
    m.vis.quality.offsamples = 2
    m.geom_rgba[145] = [0.055, 0.61, 0.53, 1]
    m.geom_rgba[144] = [0.33, 0.43, 0.56, 1]
    m.vis.headlight.ambient[:] = 0.58
    m.vis.headlight.diffuse[:] = 0.47
    m.vis.rgba.fog[:] = [0.048, 0.085, 0.129, 1]
    m.vis.global_.ipd = 0
    for k in range(m.ngeom):
        if m.body(m.geom_bodyid[k]).name.startswith("left_"):
            m.geom_group[k] = 4
    last = min(1150, min(len(v["time_s"]) - 1 - v["zero"] for v in runs))
    ramp = runs[0]["ramp"]
    assert all(v["ramp"] == ramp for v in runs)
    notes = {
        249: "Before scheduled unloading",
        ramp - 1: "Final sample before ramp command",
        ramp: "First unloading command",
    }

    def frame(tick: int) -> Image.Image:
        pic = Image.new("RGB", (1920, 850), "#0d1929")
        draw = ImageDraw.Draw(pic)

        def text(
            x: float, y: float, label: str, size: int = 20, color: str = WHITE, bold: bool = False, anchor: str = "lm"
        ) -> None:
            draw.text((x, y), label, font=font(size, bold), fill=color, anchor=anchor)

        text(26, 32, "ME231A   /   400 g mug    +10° descent", 24, WHITE, True)
        text(960, 32, notes.get(tick, "Alignment before unloading"), 24, GOLD if tick in notes else WHITE, True, "mm")
        text(
            1890,
            32,
            f"Support  {tick * 0.004:+.3f} s     |     " + ("PAUSED" if tick in notes else "0.25×"),
            23,
            GRAY,
            False,
            "rm",
        )
        for k, v in enumerate(runs):
            x = k * 640
            i = v["zero"] + tick
            assert 0 <= i < len(v["qpos"]) and abs(v["time_s"][i] - v["time_s"][v["zero"]] - tick * 0.004) < 1e-7
            d.qpos[:] = v["qpos"][i]
            mj.mj_forward(m, d)
            renderer.update_scene(d, camera=cam, scene_option=opt)
            pic.paste(Image.fromarray(renderer.render()), (x, 64))
            view = renderer.scene.camera[0]

            def project(point: np.ndarray, view: object = view, x: int = x) -> tuple:
                delta = point - view.pos
                scale = 480 * view.frustum_near / ((view.frustum_top - view.frustum_bottom) * (delta @ view.forward))
                return (x + 320 + scale * (delta @ np.cross(view.forward, view.up)), 304 - scale * (delta @ view.up))

            mug = d.body("object")
            axis = mug.xmat.reshape(3, 3)[:, 1]
            start = mug.xpos - 0.05 * axis
            for h in range(0, 115, 8):
                draw.line(
                    [project(start + normal * h / 1000), project(start + normal * (h + 4) / 1000)], fill=WHITE, width=2
                )
            line = [project(start), project(start + 0.107 * axis)]
            draw.line(line, fill="#142636", width=7)
            draw.line(line, fill=GOLD, width=3)
            color = COLORS[k]
            stage = (
                "Descent"
                if tick < 0
                else "Opening"
                if v["open"] is not None and tick > v["open"]
                else "Align"
                if tick < ramp
                else "Unload"
                if tick < 500
                else "Settle"
            )
            if v["phase"][i] == "post_release_observation":
                stage = "Observe"
            draw.rectangle((x + 12, 75, x + 626, 124), fill="#112236")
            text(x + 26, 100, LABELS[k], 22, color, True)
            text(x + 610, 100, stage, 20, WHITE, True, "rm")
            if v["warning"]:
                draw.rectangle((x + 12, 124, x + 626, 159), fill="#562839")
                text(x + 26, 141, v["warning"], 17)
            g = v["grip_target"][i]
            goal = f"{g:.1f} N" if np.isfinite(g) else "off"
            text(x + 24, 582, f"{v['tilt_deg'][i]:.2f}°", 34, color, True)
            text(x + 610, 582, f"Grip  {v['grip'][i]:.2f} N     Target  {goal}", 22, WHITE, False, "rm")
        text(25, 655, "Base tilt", 24, WHITE, True)
        text(25, 702, "Gold    Mug axis", 19, GOLD)
        text(25, 735, "Dash   Table normal", 19, GRAY)
        text(25, 771, "Dot      Opening onset", 19, GRAY)

        def graph(n: int) -> float:
            return 342 + 1530 * (n + 100) / (last + 100)

        for g in (0, 3, 6, 9, 12):
            y = 790 - g * 12
            draw.line((342, y, 1872, y), fill="#34485f")
            text(325, y, f"{g}°", 17, GRAY, False, "rm")
        for n in range(0, last + 1, 125):
            x = graph(n)
            draw.line((x, 646, x, 790), fill="#34485f")
            text(x, 816, f"{n * 0.004:g} s", 17, GRAY, False, "mm")
        draw.line((graph(ramp), 645, graph(ramp), 790), fill=GOLD, width=2)
        text(graph(ramp), 629, "Unload", 16, GOLD, True, "mm")
        for v, col in zip(runs, COLORS):
            path = [(graph(n), 790 - 12 * v["tilt_deg"][v["zero"] + n]) for n in range(-100, tick + 1)]
            if len(path) > 1:
                draw.line(path, fill=col, width=3)
            if v["open"] is not None and tick >= v["open"]:
                x, y = path[v["open"] + 100]
                draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=col, outline=WHITE)
        return pic

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x850",
        "-r",
        "25",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "17",
        "-preset",
        "fast",
        "-threads",
        "3",
        "-movflags",
        "+faststart",
        str(root / "comparison.mp4"),
    ]
    ticks = sorted(set([round(k * 2.5) - 100 for k in range(int((last + 100) / 2.5) + 1)] + list(notes)))
    with mj.Renderer(m, 480, 640) as renderer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for tick in ticks:
            pic = frame(tick)
            if tick in notes:
                pic.save(root / f"frame_{tick}.png")
            proc.stdin.write(pic.tobytes() * (25 if tick in notes else 1))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoder failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
