"""Render recorded qpos only. Set MUJOCO_GL=egl for headless offscreen export."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

METHODS = ("position", "coorgrasp", "load_adaptive")
TITLES = ("Position", "CoorGrasp baseline", "Adaptive MPC")
ACCENTS = ("#ffbf7f", "#9cbcff", "#63e6ca")
BG = "#101c2c"
WHITE = "#f2f7fc"
GRAY = "#b9cee0"
FPS = 25
N = 250


@lru_cache(None)
def font(size, bold):
    suffix = "-Bold" if bold else ""
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans" + suffix + ".ttf", size)


class Camera:
    def __init__(self, folder, width=640, height=640):
        self.model = m = mj.MjModel.from_binary_path(str(folder / "scene.mjb"))
        self.data = mj.MjData(m)
        m.vis.global_.offwidth = width
        m.vis.global_.offheight = height
        m.vis.quality.offsamples = 2
        m.geom("object_visual").rgba[:] = [0.04, 0.60, 0.52, 1]
        m.geom("simulation_table_surface").rgba[:] = [0.30, 0.39, 0.51, 1]
        m.vis.headlight.ambient[:] = 0.56
        m.vis.headlight.diffuse[:] = 0.48
        m.vis.rgba.fog[:] = [0.06, 0.11, 0.17, 1]
        m.vis.global_.ipd = 0
        for i in range(m.ngeom):
            if m.body(m.geom_bodyid[i]).name.startswith("left_"):
                m.geom_group[i] = 4
        self.opt = mj.MjvOption()
        self.opt.geomgroup[:] = [0, 1, 1, 0, 0, 0]
        self.camera = mj.MjvCamera()
        self.cam = self.camera
        self.cam.elevation = -9
        self.cam.azimuth = 0
        self.cam.distance = 0.45
        self.renderer = mj.Renderer(m, height=height, width=width)

    def center(self, q):
        self.data.qpos[:] = q
        mj.mj_kinematics(self.model, self.data)
        self.cam.lookat[:] = self.data.body("object").xpos + [0, 0, 0.059]

    def render(self, q):
        self.data.qpos[:] = q
        mj.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.cam, scene_option=self.opt)
        return Image.fromarray(self.renderer.render())


def gallery(root):
    names = ["bowl_c0234", "mug_c0245"]
    grid = Image.new("RGB", (6 * 260, 4 * 260), BG)
    for row, name in enumerate(names):
        dest = root / "primary" / name / "position_200"
        f = np.load(dest / "replay.npz")
        cam = Camera(dest, 260, 260)
        cam.center(f["qpos"][0])
        for j, az in enumerate((0, 60, 120, 180, 240, 300)):
            cam.cam.azimuth = az
            for k, i in enumerate((1200, -1)):
                grid.paste(cam.render(f["qpos"][i]), (260 * j, 260 * (2 * row + k)))
        cam.renderer.close()
    grid.save(root / "angles.jpg", quality=92)


def encoder(path, w, h):
    return subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )


def movie(root, name, mass, preview=False):
    group = "extra" if mass in (300, 500) else "primary"
    records = json.loads((root / f"{group}_audit.json").read_text())
    rows = [
        next(r for r in records if r["fixture"] == name and r["mass_g"] == mass and r["method"] == method)
        for method in METHODS
    ]
    assert len({x["plan"] for x in rows}) == 1
    tracks = []
    for row in rows:
        with np.load(Path(row["raw"]) / "replay.npz") as f:
            tracks.append({k: f[k] for k in ("qpos", "time_s", "grip", "phase", "height_m")})
    out = root / "video" / f"{name}_{mass}g"
    out.mkdir(parents=True, exist_ok=True)
    cam = Camera(Path(rows[0]["raw"]))
    cam.center(tracks[0]["qpos"][0])
    bowl = name.startswith("bowl")
    cam.cam.distance = 0.405 if bowl else 0.445
    cam.cam.elevation = -5
    cam.cam.azimuth = 273 if bowl else 168
    top = "Light load    /    Bowl" if bowl else "Heavy load    /    Mug"
    caption = (
        "Adaptive uses 53% less mean hold force than Position. Peak drift rises from 1.70 to 1.83 mm."
        if bowl
        else "Adaptive retains the mug. Position does too, with less force and less drift."
    )
    if mass in (300, 500):
        top = "Bowl    /    Same grasp"
        caption = (
            "Adaptive uses 42% less grip than Position. Peak drift falls from 2.11 to 1.95 mm."
            if mass == 300
            else "CoorGrasp loses contact. Adaptive and Position hold, with lower force for Position."
        )
    if not preview:
        combined = encoder(out / "comparison.mp4", 1920, 1080)
        singles = [encoder(out / (method + ".mp4"), 640, 640) for method in METHODS]
    for frame in [90, 232] if preview else range(N):
        t = 1.5 * frame / FPS
        terminal = t >= max(x["elapsed_s"] for x in rows)
        image = Image.new("RGB", (1920, 1080), BG)
        draw = ImageDraw.Draw(image)

        def text(x, y, s, size=26, color=WHITE, bold=False, anchor="lm"):
            draw.text((x, y), s, font=font(size, bold), fill=color, anchor=anchor)

        text(30, 48, top + f"    /    {mass} g", 39, WHITE, True)
        text(
            1886,
            47,
            f"{name.split('_')[1]}     •     MuJoCo     /     "
            + ("Final frames" if terminal else f"{t:05.2f} s     •     1.5×"),
            27,
            GRAY,
            False,
            "rm",
        )
        for j, (row, f) in enumerate(zip(rows, tracks)):
            x = 640 * j
            color = ACCENTS[j]
            elapsed = f["time_s"] - row["start_s"]
            i = max(0, np.searchsorted(elapsed, t + 1e-9, side="right") - 1)
            last = i == len(elapsed) - 1
            raw = cam.render(f["qpos"][i])
            if not preview:
                singles[j].stdin.write(raw.tobytes())
            image.paste(raw, (x, 160))
            draw.rectangle((x + 3, 94, x + 637, 99), fill=color)
            text(x + 26, 130, TITLES[j], 29, color, True)
            phase = f["phase"][i].title()
            text(x + 614, 130, f"End {elapsed[i]:.2f} s" if last else phase, 23, GRAY, False, "rm")
            text(x + 25, 839, f"{f['grip'][i]:.1f} N", 38, WHITE, True)
            text(x + 612, 837, "Total normal force", 23, GRAY, False, "rm")
            if last:
                label = f"Held    /    mean {row['grip_n']:.1f} N" if row["clean"] else "Failed    /    grasp lost"
                text(x + 26, 903, label, 28, color if row["clean"] else "#ff9e97", True)
                if row["clean"]:
                    text(
                        x + 26, 947, f"Peak drift   {row['drift_mm']:.2f} mm    •    {row['drift_deg']:.2f}°", 24, GRAY
                    )
                else:
                    text(x + 26, 947, "No retained hold", 24, GRAY)
            else:
                text(
                    x + 26,
                    904,
                    ("Nominal finger commands", "15 N target, then fixed fingers", "5 N floor + local shear bounds")[j],
                    26,
                    color,
                    True,
                )
                text(
                    x + 26,
                    949,
                    f"Object height change   {(f['height_m'][i] - f['height_m'][0]) * 1000:+.0f} mm",
                    23,
                    GRAY,
                )
            if j:
                draw.line((x, 100, x, 978), fill=BG, width=5)
        draw.rectangle((0, 990, 1920, 1080), fill="#1a3148")
        text(960, 1033, caption, 30, WHITE, True, "mm")
        if preview:
            image.resize((1152, 648)).save(out / f"still_{frame}.jpg", quality=93)
        else:
            combined.stdin.write(image.tobytes())
    cam.renderer.close()
    if not preview:
        for proc in [combined, *singles]:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Video encoder failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--extra", action="store_true", help="Render the 300 and 500 g bowl comparison")
    args = parser.parse_args()
    dest = args.root / "video"
    groups = [("bowl_c0234", 200), ("mug_c0245", 600)]
    if args.extra:
        groups = [("bowl_c0234", 300), ("bowl_c0234", 500)]
    playlist = dest / ("extra_segments.txt" if args.extra else "segments.txt")
    export = dest / ("ME231A_A_300_500g_20s.mp4" if args.extra else "ME231A_A_20s.mp4")
    for name, mass in groups:
        movie(args.root, name, mass, args.preview)
    if not args.preview:
        playlist.write_text("".join(f"file '{n}_{m}g/comparison.mp4'\n" for n, m in groups))
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-i",
                str(playlist),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(export),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
