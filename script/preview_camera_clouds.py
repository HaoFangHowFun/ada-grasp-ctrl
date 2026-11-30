"""Preview one saved three-camera capture with independent source and fusion toggles.

Run with the repository on PYTHONPATH under the existing Viser Python environment.
This viewer reads saved arrays only; it does not initialize ROS or plan motion.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import viser

from ada_grasp_ctrl.experiments.multi_camera import load_config
from ada_grasp_ctrl.experiments.multi_camera_calibration import load_cameras
from ada_grasp_ctrl.experiments.multi_camera_geometry import ROLES
from ada_grasp_ctrl.experiments.fixed_camera import load_plane, load_config as load_fixed_config
from ada_grasp_ctrl.experiments.fixed_camera_geometry import file_hash, signed_height, transform
from ada_grasp_ctrl.paths import resolve_from_root


def main() -> None:
    """Display calibrated source clouds and their 3 mm voxel union on one page."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8089)
    parser.add_argument("--plane", type=Path, help="Optional measured table for a reversible foreground display filter")
    args = parser.parse_args()
    config = load_config(resolve_from_root("src/ada_grasp_ctrl/config/experiments/multi_camera.yaml"))
    cameras = load_cameras(args.calibration, config)
    plane = load_plane(args.plane) if args.plane else None
    if plane and plane["extrinsics"]["sha256"] != file_hash(args.calibration):
        raise ValueError("Table and camera calibration differ")
    fixed_config = load_fixed_config(resolve_from_root("src/ada_grasp_ctrl/config/experiments/fixed_camera.yaml"))
    metadata = json.loads((args.capture / "capture/cameras.json").read_text())
    clouds, colors = [], []
    palette = [(65, 155, 255), (255, 155, 50), (190, 90, 240)]
    for role, color in zip(ROLES, palette):
        with np.load(args.capture / f"capture/{role}.npz", allow_pickle=False) as raw:
            matrix = cameras[role]["matrix"]
            if cameras[role]["calibrated_optical_frame"] == metadata[role]["color_frame"]:
                matrix = matrix @ raw["T_color_source"]
            elif cameras[role]["calibrated_optical_frame"] != metadata[role]["source_frame"]:
                raise ValueError(f"{role}: calibration/capture frame mismatch")
            points = transform(raw["points_source_m"], matrix).astype(np.float32)
        clouds.append(points)
        colors.append(np.tile(np.asarray(color, dtype=np.uint8), (len(points), 1)))
    combined, combined_colors = np.concatenate(clouds), np.concatenate(colors)
    _, indices = np.unique(np.floor(combined / config["voxel_m"]).astype(np.int64), axis=0, return_index=True)
    server = viser.ViserServer(host="127.0.0.1", port=args.port, label="相機點雲預覽")
    if server.get_port() != args.port:
        server.stop()
        raise RuntimeError(f"Port {args.port} is occupied")
    server.initial_camera.position = (1.15, -1.1, 0.65)
    server.initial_camera.look_at = (0.45, -0.45, -0.08)
    server.initial_camera.up = (0, 0, 1)
    description = "藍：D415 · 橘：左 D405 · 紫：右 D405\n\n"
    description += "融合為新校正後的合併／3 mm 降採樣，不做物件分割。"
    if plane:
        description += "\n\n移除桌面：只顯示平面上方 1.5–50 cm，可取消勾選看原始點雲。"
    server.gui.add_markdown(description)
    table_filter = server.gui.add_checkbox("移除桌面", initial_value=plane is not None, disabled=plane is None)
    handles = []
    layers = list(zip(("D415", "左 D405", "右 D405"), clouds, colors))
    layers.append(("融合結果", combined[indices], combined_colors[indices]))
    for index, (label, points, color) in enumerate(layers):
        visible = index == 3
        handle = server.scene.add_point_cloud(
            f"/cloud/{index}", points=points, colors=color, point_size=0.002, visible=visible
        )
        checkbox = server.gui.add_checkbox(f"{label} · {len(points):,} 點", initial_value=visible)
        checkbox.on_update(lambda event, handle=handle, checkbox=checkbox: setattr(handle, "visible", checkbox.value))
        handles.append((label, handle, checkbox, points, color))

    def refresh_foreground(_: object = None) -> None:
        for label, handle, checkbox, points, color in handles:
            if table_filter.value and plane:
                height = signed_height(points, plane)
                mask = (height > fixed_config["object_min_height_m"]) & (height < fixed_config["object_max_height_m"])
            else:
                mask = np.ones(len(points), dtype=bool)
            handle.points, handle.colors = points[mask], color[mask]
            checkbox.label = f"{label} · {int(mask.sum()):,} 點"

    table_filter.on_update(refresh_foreground)
    refresh_foreground()
    print(f"PREVIEW_URL=http://localhost:{args.port}", flush=True)
    print(json.dumps({label: len(points) for label, points, _ in layers}, ensure_ascii=False), flush=True)
    try:
        while True:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
