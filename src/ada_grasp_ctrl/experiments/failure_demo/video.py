"""Encode timestamp-selected measured states through the offscreen MuJoCo renderer."""

import json
from pathlib import Path
import subprocess
from uuid import uuid4

import mujoco
import numpy as np

from ada_grasp_ctrl.placement.session import write_json
from .display import CAMERA, display_model


def export(directory: Path, speed: float = 1, width: int = 1920, height: int = 1080, fps: int = 30) -> Path:
    model = display_model(directory)
    data = mujoco.MjData(model)
    options = mujoco.MjvOption()
    options.geomgroup[:] = [0, 1, 1, 0, 0, 0]
    camera = mujoco.MjvCamera()
    for key, value in CAMERA.items():
        setattr(camera, key, value)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    with np.load(directory / "trajectory.npz") as trajectory:
        timestamps, positions = trajectory["time"], trajectory["qpos"]
    duration = timestamps[-1] - timestamps[0]
    frames = int(np.ceil(duration * fps / speed)) + 1
    output = directory / ("recording.mp4" if speed == 1 else f"recording_{speed:g}x.mp4")
    temp = directory / f".{uuid4().hex}.mp4"
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-metadata",
        f"comment=MuJoCo recorded states; playback {speed:g}x",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    try:
        with (
            mujoco.Renderer(model, height=height, width=width) as renderer,
            subprocess.Popen(command, stdin=subprocess.PIPE) as encoder,
        ):
            try:
                for i in range(frames):
                    index = max(0, timestamps.searchsorted(timestamps[0] + i * speed / fps, side="right") - 1)
                    data.qpos[:] = positions[index]
                    mujoco.mj_kinematics(model, data)
                    mujoco.mj_camlight(model, data)
                    renderer.update_scene(data, camera=camera, scene_option=options)
                    encoder.stdin.write(renderer.render().tobytes())
            finally:
                encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("ffmpeg encoding failed")
        info = json.loads(
            subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(temp)])
        )["streams"][0]
        if int(info["nb_frames"]) != frames or info["codec_name"] != "h264":
            raise RuntimeError("Encoded stream failed verification")
        temp.replace(output)
        write_json(directory / "camera.json", CAMERA)
        write_json(
            output.with_suffix(".json"),
            dict(
                camera=CAMERA,
                physical_duration_s=duration,
                playback_speed=speed,
                fps=fps,
                width=width,
                height=height,
                frames=frames,
                codec=info["codec_name"],
            ),
        )
    finally:
        temp.unlink(missing_ok=True)
    return output
