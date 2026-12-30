"""Audit v5 clean outcomes and extract physics-clock grip and joint data."""

from pathlib import Path

import numpy as np

if __package__:
    from .plot_me231a import read, summarize
    from .report_me231a_v5 import airborne
else:
    from plot_me231a import read, summarize
    from report_me231a_v5 import airborne


def outcome(dest: Path) -> dict:
    """Apply v5 clean gates, keeping failed episodes and never imputing missing data."""
    row, samples, _, case = summarize(dest)
    np.testing.assert_allclose(np.diff([x["time_s"] for x in samples]), 0.02)
    result = read(dest / "execution_report.json")
    mpc = result["mpc"]
    ep = read(dest / "mpc_episode.json")
    rejected = sum(not d["accepted"] for d in ep["solver_diagnostics"])
    degraded = bool(mpc.get("solver_degraded") or rejected or row["rejected_adaptive"])
    gate = mpc.get("native_termination", "not_reached")
    pre = result["pre_lift_pose"]
    base = pre[2][3] if pre else None
    with np.load(dest / "replay.npz") as f:
        free = airborne(f, base)
        phase = f["phase"]
        h = phase == "hold"
        lift = phase == "lift"
        loss = bool(np.any(f["grip"][h | lift] <= 0))
        height = 1000 * (f["height_m"] - base) if base is not None else None
        end = height[lift][-1] if lift.any() else None
        table = int(np.count_nonzero(f["table_contacts"][h]))
        lift_ok = bool(row["lift_ok"] and end >= 30 and f["grip"][lift][-1] > 0 and not f["support"][lift][-1])
        holds = int(h.sum())
        low = height[h].min() if holds else None
    reason = (result.get("error") or "").split(":")[0]
    if degraded:
        reason = "solver_degraded"
    elif not reason:
        if result["status"] != "completed":
            reason = result["status"]
        elif gate != "native_complete":
            reason = "native_incomplete"
        elif loss:
            reason = "grasp_lost"
        elif not lift_ok:
            reason = "lift_failed"
        elif not row["hold_ok"] or not free:
            reason = "hold_failed"
    native = mpc.get("native_completion", {})
    return dict(
        policy_n=native.get("final_sum_force"),
        native_grip_n=native.get("current_sum_force"),
        missing_fingers="|".join(native.get("missing_fingers", [])),
        mass_g=row["mass_g"],
        target_n=case["settings"]["target_normal_force"],
        pose=case["candidate_id"].split(":")[-1],
        clean=not reason,
        outcome=reason or "clean",
        status=result["status"],
        gate=gate,
        lift_ok=lift_ok,
        lift_end_mm=end,
        hold_ok=row["hold_ok"],
        airborne_500=free,
        hold_steps=holds,
        hold_min_mm=low,
        hold_table_frames=table,
        grasp_loss=loss,
        solver_degraded=degraded,
        rejected=rejected,
        joint_abort=reason == "live_joint_limit_overshoot",
        first_joint=row["first_joint"],
        error=row["error"],
        slips=row["slip_events"],
        drift_mm=row["drift_mm"],
        drift_deg=row["drift_deg"],
        **{p + "_s": row[p + "_s"] for p in ("pregrasp", "grasp", "squeeze", "lift", "hold")},
        raw=str(dest.resolve()),
    )


def lift_time(frames: dict) -> tuple[np.ndarray, np.ndarray]:
    """Use the phase boundary immediately before the first integrated Lift sample."""
    ids = np.flatnonzero(frames["phase"] == "lift")
    return ids, frames["time_s"][ids] - frames["time_s"][ids[0] - 1] if ids.size else np.array([])


def nearest(times: np.ndarray, goal: float) -> int | None:
    """Do not substitute the last observed sample after a truncated Lift."""
    if not times.size or goal > times[-1] + 1e-9:
        return None
    k = int(np.argmin(abs(times - goal)))
    return k if abs(times[k] - goal) <= 0.002000001 else None


def force_metrics(dest: Path) -> dict:
    """Read 250 Hz contact, support and pinky measurements for v4 or v5."""
    rep = read(dest / "replay.json")
    meta = rep["experiment"]
    result = read(dest / "execution_report.json")
    with np.load(dest / "replay.npz") as archive:
        f = {
            k: archive[k]
            for k in (
                "phase",
                "time_s",
                "grip",
                "support",
                "table_fz",
                "hand_fz",
                "normal_n",
                "vertical_n",
                "height_m",
                "torque",
                "qpos",
                "command",
                "slips",
                "table_contacts",
            )
            if k in archive
        }
    j = rep["joint_names"].index("right_pinky_CMC")
    gain = next(x for x in meta["gains"] if x["joint"] == "right_pinky_CMC")
    assert gain["force_nm"] == gain["joint_force_nm"] == [-0.5285, 0.5285]
    assert rep["original_rad"] == rep["active_rad"] and rep["extension_deg"] == 0
    assert rep["original_rad"][j] == [0, 0.2618]
    assert meta["v4"] == "A0" and all(g["factor"] == 1 for g in meta["gains"])
    assert len(meta["gains"]) == 22 and set(meta["sliding_friction"]) == {0.5}
    np.testing.assert_allclose(f["normal_n"].sum(axis=1), f["grip"], atol=1e-10)
    np.testing.assert_allclose(f["vertical_n"].sum(axis=1), f["hand_fz"], atol=1e-10)
    np.testing.assert_allclose(np.diff(f["time_s"]), 0.004)
    lift, t = lift_time(f)
    h = np.flatnonzero(f["phase"] == "hold")
    s = np.flatnonzero(f["phase"] == "squeeze")
    carry = np.r_[lift, h]
    if rep["method"] == "coorgrasp" and len(carry):
        assert np.max(np.ptp(f["command"][carry, 34:], axis=0)) < 1e-10
        np.testing.assert_allclose(f["command"][lift[0], 34:], f["command"][lift[0] - 1, 34:], atol=1e-10)
    q = np.rad2deg(f["qpos"][:, rep["qpos_indices"][j]])
    cmd = np.rad2deg(f["command"][:, j])
    sat = abs(f["torque"][:, j]) >= 0.5285 - 1e-9
    grip = f["grip"]
    goal = {600: 0.620, 800: 0.548}.get(rep["mass_g"])
    index = nearest(t, goal) if goal is not None else None
    a = lift[index] if index is not None else None
    start = f["time_s"][lift[0] - 1] if len(lift) else None
    base = f["height_m"][lift[0] - 1] if len(lift) else None
    if start is not None:
        np.testing.assert_allclose(base, result["pre_lift_pose"][2][3])
    violation = rep["first_violation"] or {}
    stopped = (result.get("error") or "").startswith("live_joint_limit_overshoot")

    def first(mask: np.ndarray, indices: np.ndarray) -> float | None:
        matches = indices[mask[indices]]
        return f["time_s"][matches[0]] - start if len(matches) else None

    # The same integration-force signal is present in both v4 and v5 recordings.
    unloaded = np.flatnonzero(f["table_fz"][lift] <= 0)
    clear = lift[unloaded[0]] if unloaded.size else None
    sustained = None
    if len(lift):
        loaded = np.flatnonzero(f["table_fz"][lift] > 0)
        k = loaded[-1] + 1 if loaded.size else 0
        if len(lift) - k >= 25:
            sustained = lift[k]

    def initial_time(mask: np.ndarray) -> float | None:
        hits = np.flatnonzero(mask)
        return f["time_s"][hits[0]] if hits.size else None

    data = dict(
        cmc_first_sat_sim_s=initial_time(sat),
        cmc_first_negative_sim_s=initial_time(q < 0),
        cmc_first_outside_sim_s=initial_time((q < 0) | (q > np.rad2deg(0.2618))),
        cmc_last_cmd_deg=cmd[-1],
        squeeze_end_n=grip[s[-1]] if s.size else None,
        lift_peak_n=grip[lift].max() if lift.size else None,
        lift_p95_n=np.percentile(grip[lift], 95) if lift.size else None,
        hold_mean_n=grip[h].mean() if h.size else None,
        lift_start_s=start,
        lift_steps=len(lift),
        lift_slips=int(f["slips"][lift[-1]] - f["slips"][lift[0] - 1]) if len(lift) else None,
        palm_peak_n=f["normal_n"][:, meta["digits"].index("palm")].max(),
        cmc_cap_nm=0.5285,
        cmc_cmd_deg=cmd[lift[0]] if len(lift) else None,
        cmc_min_deg=q[carry].min() if len(carry) else None,
        cmc_lift_min_deg=q[lift].min() if len(lift) else None,
        cmc_sat_s=first(sat, carry),
        cmc_sat_total_s=0.004 * sat[carry].sum() if len(carry) else None,
        cmc_lift_sat_total_s=0.004 * sat[lift].sum() if len(lift) else None,
        cmc_negative_s=first(q < 0, carry),
        cmc_outside_s=first((q < 0) | (q > np.rad2deg(0.2618)), carry),
        cmc_over_5deg_s=first((q < -5) | (q > np.rad2deg(0.2618) + 5), carry),
        protection_s=violation["time_s"] - start if violation and start is not None else None,
        stop_s=rep["end_s"] - start if stopped and start is not None else None,
        last_phase=f["phase"][-1],
        end_sim_s=rep["end_s"],
        first_violation_sim_s=violation.get("time_s"),
        cmc_full_min_deg=q.min(),
        cmc_full_sat_duration_s=sat[1:].sum() * 0.004,
        align_goal_s=goal,
        align_s=t[index] if a is not None else None,
        align_grip_n=grip[a] if a is not None else None,
        align_support=bool(f["support"][a]) if a is not None else None,
        align_table_n=f["table_fz"][a] if a is not None else None,
        align_contacts=int(f["table_contacts"][a]) if a is not None and "table_contacts" in f else None,
        align_height_mm=1000 * (f["height_m"][a] - base) if a is not None else None,
        align_cmc_deg=q[a] if a is not None else None,
        align_cmc_cmd_deg=cmd[a] if a is not None else None,
    )
    for event, i in (("first_clear", clear), ("sustained_clear", sustained)):
        data[event + "_s"] = f["time_s"][i] - start if i is not None else None
        data[event + "_n"] = grip[i] if i is not None else None
    for i, digit in enumerate(meta["digits"]):
        for key, unit in (("normal_n", "normal_n"), ("vertical_n", "fz_n")):
            v = f[key][:, i]
            data[digit + "_align_" + unit] = v[a] if a is not None else None
            data[digit + "_lift_mean_" + unit] = v[lift].mean() if lift.size else None
            data[digit + "_hold_mean_" + unit] = v[h].mean() if h.size else None
    return data
