"""Locate pre-via object contacts in recorded A1 data without stepping a scene."""

import numpy as np
from .batch import table
from .a1_analysis import records
from .slow import BASE, OUT
from ada_grasp_ctrl.motion_planning.palm_approach import DT, EPS, CHANNELS


def measure(r):
    case = r["candidate"] + "_" + r["mass_g"]
    folder = OUT / f"p{int(r['percent']):02d}" if "percent" in r else BASE
    ref = folder / "refs" / (case + ".npz") if "percent" in r else BASE / "plans" / r["candidate"] / "ref.npz"
    with np.load(ref) as a, np.load(folder / "trials" / case / "replay.npz") as f:
        b = int(a["bound"])
        depth = f["depth"][: b + 1, :10]
        violation = np.flatnonzero(depth.max(1) > EPS)
        line = dict(
            candidate=r["candidate"],
            mass_g=r["mass_g"],
            percent=int(r.get("percent", 100)),
            task=int(r["task"]),
            reason=r["reason"],
            via_command_s=b * DT,
            reached_via=len(depth) > b,
            pre_via_violation=int(len(violation) > 0),
            max_penetration_mm=depth.max() * 1000,
            peak_shift_mm=r["peak_mm"],
            peak_angle_deg=r["peak_deg"],
        )
        if len(violation):
            i = int(violation[0])
            k = int(depth[i].argmax())
            q = f["qpos"]
            cmd = a["q"]
            line.update(
                first_contact_s=i * DT,
                lead_to_via_ms=(b - i) * DT * 1000,
                channel=CHANNELS[k],
                depth_mm=depth[i, k] * 1000,
                reference_mm=a["depth"][i, k] * 1000,
                shift_at_first_mm=np.linalg.norm(q[i, 56:59] - q[0, 56:59]) * 1000,
                wrist_error_mm=np.linalg.norm(f["wrist"][i] - a["wrist"][i]) * 1000,
                max_arm_error_deg=np.degrees(abs(q[i, 28:34] - cmd[i, 28:34]).max()),
                max_hand_error_deg=np.degrees(abs(q[i, 34:56] - cmd[i, 34:56]).max()),
            )
            assert line["reference_mm"] <= EPS * 1000
        return line


if __name__ == "__main__":
    cases = records(OUT / "subset_32.csv") + records(OUT / "combined.csv")
    data = [measure(r) for r in cases]
    table("contact_onset.csv", data)
