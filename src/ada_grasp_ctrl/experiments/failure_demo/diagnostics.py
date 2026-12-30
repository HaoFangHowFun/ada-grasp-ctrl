"""Measured palm-relative motion, compared with the reviewed rigid-carry reference."""

from pathlib import Path
import mujoco
import numpy as np

from ada_grasp_ctrl.placement.session import write_json
from .episode import SIDES, angle, read


def analyze(directory: Path) -> dict:
    """Derive time-aligned diagnostics on a kinematics-only copy of the recorded scene."""
    case, plan = (read(directory / name) for name in ("case.json", "simulation_plan.json"))
    result = read(directory / "diagnostics.json")
    model = mujoco.MjModel.from_binary_path(str(Path(case["source"]) / "scene.mjb"))
    data = mujoco.MjData(model)
    with np.load(directory / "trajectory.npz") as archive:
        a = {
            k: archive[k]
            for k in (
                "time",
                "phase",
                "object",
                "qpos",
                "q56",
                "target_q56",
                "forces_n",
                "table_support_n",
                "left_hand_flange",
                "right_hand_flange",
            )
        }
    t, phases = a["time"], a["phase"]
    obj = a["object"]
    target = np.array(case["target_pose"])
    qadr = [model.joint(n).qposadr[0] for n in plan["full_joint_names"]]
    side = plan["active_arms"][0]
    held = plan["T_world_hand_source_held"]
    attachment = np.linalg.solve(np.asarray(held[side] if isinstance(held, dict) else held), obj[0])
    arrays = dict(time=t)
    nominal = np.empty_like(obj)

    def pose(name: str) -> np.ndarray:
        body = data.body(name)
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = body.xmat.reshape(3, 3), body.xpos
        return matrix

    data.qpos[:] = a["qpos"][0]
    mujoco.mj_kinematics(model, data)
    for hand in SIDES:
        # The Sharpa C_MC palm body is rigidly fixed to its hand flange.
        offset = np.linalg.solve(pose(hand + "_hand_flange"), pose(hand + "_hand_C_MC"))
        arrays[hand + "_palm"] = a[hand + "_hand_flange"] @ offset
    for i, phase in enumerate(phases):
        if phase in ("lift", "reorient", "transport", "place"):
            data.qpos[qadr] = a["target_q56"][i]
            mujoco.mj_kinematics(model, data)
            nominal[i] = pose(side + "_hand_flange") @ attachment
        else:
            nominal[i] = obj[0] if phase in ("pregrasp", "grasp", "squeeze") else target
    arrays["nominal_object_pose"] = nominal
    arrays["joint_error_rad"] = a["q56"] - a["target_q56"]
    arrays["target_position_error_mm"] = np.linalg.norm(obj[:, :3, 3] - target[:3, 3], axis=1) * 1000
    arrays["target_orientation_error_deg"] = angle(np.linalg.inv(target) @ obj)
    sq = np.flatnonzero(phases == "squeeze")
    if len(sq):
        ref = sq[-1]
        relations = {hand: np.linalg.inv(arrays[hand + "_palm"]) @ obj for hand in SIDES}
        relations["palm_to_palm"] = np.linalg.inv(arrays["left_palm"]) @ arrays["right_palm"]
        for name, rel in relations.items():
            delta = np.linalg.inv(rel[ref]) @ rel
            arrays[name + "_translation_mm"] = np.linalg.norm(delta[:, :3, 3], axis=1) * 1000
            arrays[name + "_rotation_deg"] = angle(delta)
    result["phase_measurements"] = {}
    for phase in dict.fromkeys(phases):
        ix = np.flatnonzero(phases == phase)
        end, begin = ix[-1], ix[0]
        row = dict(
            start_s=t[begin],
            end_s=t[end],
            end_target_position_error_mm=arrays["target_position_error_mm"][end],
            end_target_orientation_error_deg=arrays["target_orientation_error_deg"][end],
            object_travel_endpoint_mm=np.linalg.norm(obj[end, :3, 3] - obj[begin, :3, 3]) * 1000,
            object_rotation_endpoint_deg=float(angle(np.linalg.solve(obj[begin], obj[end]))),
            end_table_support_n=float(a["table_support_n"][end]) if np.isfinite(a["table_support_n"][end]) else None,
        )
        for j, hand in enumerate(SIDES):
            err = arrays["joint_error_rad"][ix, 28 * j : 28 * j + 6]
            loads = a["forces_n"][ix, j]
            row[hand] = dict(
                max_arm_tracking_error_rad=float(abs(err).max()),
                mean_contact_n=float(loads.mean()) if np.isfinite(loads).all() else None,
            )
            if len(sq):
                row[hand].update(
                    end_relative_translation_mm=arrays[hand + "_translation_mm"][end],
                    end_relative_rotation_deg=arrays[hand + "_rotation_deg"][end],
                )
        result["phase_measurements"][phase] = row
    if "reorient" in phases and len(sq):
        result["reorient_drift_markers"] = {}
        for mm in (5, 10, 20):
            ix = np.flatnonzero((phases == "reorient") & (arrays[side + "_translation_mm"] >= mm))
            result["reorient_drift_markers"][f"first_{mm}mm_since_squeeze_s"] = float(t[ix[0]]) if len(ix) else None
    np.savez_compressed(directory / "pose_diagnostics.npz", **arrays)
    write_json(directory / "diagnostics.json", result)
    return result
