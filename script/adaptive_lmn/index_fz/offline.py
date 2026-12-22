"""Rebuild key figures of merit from the portable numerical extracts, using NumPy only."""

import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
POSES = ("c0263", "c0245")


def read(name: str, p: str) -> np.ndarray:
    a = np.genfromtxt(
        HERE / (name + ".csv"), names=True, dtype=None, delimiter=",", encoding="utf8", missing_values="NA"
    )
    return a[(a["pose"] == p) & (a["lift_s"] >= 1) & (a["lift_s"] < 3)]


def save(name: str, rows: list) -> None:
    with (HERE / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def verify(p: str, a: np.ndarray, b: np.ndarray) -> None:
    """Use geom body IDs and contact frame rows directly, independent of track IDs."""
    with np.load(HERE / "inputs" / f"{p}_raw.npz") as z:
        a1, a2 = z["body"].T
        left = a1 == z["object_body"]
        name = z["body_names"][np.where(left, a2, a1)]
        f = z["local_wrench"][:, :3]
        sig = np.where(left, -1.0, 1.0)
        basis = z["bases"].reshape(-1, 3, 3)
        world = (f[:, None, :] @ basis)[:, 0] * sig[:, None]
        times = z["frame"] - a["frame"][0]
        forces = np.zeros((500, 3))
        np.add.at(forces, times, world)
        np.testing.assert_allclose(forces, z["qfrc_world"], atol=1e-10, rtol=0)
        index = np.char.startswith(name, "right_index_") & (f[:, 0] > 1e-6)
        fn = f[:, 0]
        nz = sig * basis[:, 0, 2]
        for k, x in [("fn", fn), ("normal_z_N", fn * nz), ("tangent_z_N", world[:, 2] - fn * nz), ("fz", world[:, 2])]:
            np.testing.assert_allclose(
                np.bincount(times[index], weights=x[index], minlength=500), a[k], atol=1e-10, rtol=0
            )
    for t in b:
        with np.load(HERE / "inputs" / f"{p}_{t['tick']:03}.npz") as z:
            idx = z["finger"] == 1
            measured = (z["frame"][idx, 2, :] * z["f"].reshape(-1, 3)[idx]).sum()
            pred = z["G"][2, idx.repeat(3)] @ z["prediction"][idx.repeat(3)]
            h = z["prediction"]
            v = z["candidate"][:28]
            hh = h.reshape(-1, 3)
            e = z["error"] + v
            res = (h - z["f"] - z["B"] @ (v - z["b"])).reshape(-1, 3)
            assert max(abs(res[:, 0])) < 1e-5
            cost = (
                e @ z["Q"] @ e
                + v @ z["R"] @ v
                + 10 * np.sum((v - z["previous"]) ** 2)
                + 0.01 * np.sum((z["jn"].T @ hh[:, 0]) ** 2)
                + max(0, z["floor"] - hh[:, 0].sum()) ** 2
            )

            def total(x: np.ndarray) -> float:
                err = (x - h).reshape(-1, 3)[:, 1:] + res[:, 1:]
                return cost + 0.1 * np.sum(err**2) + np.sum(z["W"] * (z["G"] @ x) ** 2)

            row = read("cost_slice", p)
            row = row[row["tick"] == t["tick"]][0]
            np.testing.assert_allclose(
                total(h), sum(row[k] for k in "arm hand velocity smooth joint wrench grip tangent".split()), atol=1e-8
            )
            if pred < 0:
                alt = hh.copy()
                tz = z["G"][2].reshape(-1, 3)[idx, 1:]
                alt[idx, 1:] = 0.5 * hh[idx, :1] * tz / np.linalg.norm(tz, axis=1, keepdims=True)
                new = h + float(row["zero_alpha"]) * (alt.flatten() - h)
                assert abs(z["G"][2, idx.repeat(3)] @ new[idx.repeat(3)]) < 1e-8
                np.testing.assert_allclose(total(new) - total(h), float(row["zero_delta_cost"]), atol=1e-8)
            np.testing.assert_allclose([measured, pred], [t["measured_fz"], t["predicted_fz"]], atol=1e-10, rtol=0)
    np.testing.assert_allclose(a["fz"][25::25], b["actual_100ms_fz"][:-1], atol=1e-10)
    assert len(a) == 500 and len(b) == 20


def main() -> None:
    summary, bycontact, periods, paired = [], [], [], []
    for p in POSES:
        a, b, c, pts = [read(n, p) for n in ("physics", "decisions", "cost_slice", "points")]
        verify(p, a, b)
        assert np.all((a["fz"] < 0) == (p == "c0263"))
        assert np.all((b["predicted_fz"] < 0) == (p == "c0263"))
        for start, h in [(1.0, 3.0), (1.0, 2.316), (2.316, 3.0)]:
            q = a[(a["lift_s"] >= start) & (a["lift_s"] < h)]
            periods.append(
                dict(
                    pose=p,
                    start_s=start,
                    end_exclusive_s=h,
                    frames=len(q),
                    **{
                        k: q[k].mean()
                        for k in "fn normal_z_N tangent_z_N fz hand_fz other_fz table_fz cone_max_fz".split()
                    },
                    nz_load_weighted=q["normal_z_N"].sum() / q["fn"].sum(),
                    negative_frames=int((q["fz"] < 0).sum()),
                    speed_mm_s=q["speed_mm_s"].mean(),
                    above5_frames=int(q["any_above5"].sum()),
                )
            )
        for x, y in sorted(set(zip(pts["hand_geom"], pts["cup_geom"]))):
            u = pts[(pts["hand_geom"] == x) & (pts["cup_geom"] == y)]
            bycontact.append(
                dict(
                    pose=p,
                    hand=x,
                    cup=y,
                    link=u["link"][0],
                    count=len(u),
                    frames=len(np.unique(u["frame"])),
                    **{
                        k + "_mean": u[k].mean()
                        for k in (
                            "cup_mm_x cup_mm_y cup_mm_z normal_x normal_y normal_z cup_normal_y "
                            "speed_mm_s vt_mm_s_z utilization up_fraction"
                        ).split()
                    },
                    **{k + "_per_frame": u[k].sum() / 500 for k in ("fn normal_z_N tangent_z_N fz").split()},
                )
            )
        e = b["error_fz"]
        summary.append(
            dict(
                pose=p,
                decisions=len(b),
                **{
                    k: b[k].mean()
                    for k in (
                        "measured_fz predicted_fz actual_4ms_fz actual_100ms_fz "
                        "next_measured_fz error_fz error_normal error_tangent model_fz"
                    ).split()
                },
                mae=np.abs(e).mean(),
                rmse=np.sqrt((e**2).mean()),
                mae_normal=np.abs(b["error_normal"]).mean(),
                mae_tangent=np.abs(b["error_tangent"]).mean(),
                next_measured_mae=np.abs(b["predicted_fz"] - b["next_measured_fz"]).mean(),
                max_model_fz=b["model_fz"].max(),
                cones_active=c["active_points"].sum(),
                n_points=len(read("decision_points", p)),
                **{
                    k: c[k].mean()
                    for k in ["model_tz", "wrench_term_z", "cone_term_z", "residual_z", "predicted_tz", "cone_max_fz"]
                },
            )
        )
        for t in b:
            paired.append(
                {
                    k: t[k]
                    for k in (
                        "pose tick lift_s measured_fz predicted_fz actual_4ms_fz "
                        "actual_100ms_fz next_measured_fz error_fz"
                    ).split()
                }
            )
    for n, rows in [
        ("prediction_summary", summary),
        ("by_contact", bycontact),
        ("periods", periods),
        ("comparison", paired),
    ]:
        save(n, rows)
    print("PASS 1000 physics samples, 40 decisions, both signs and cup force closure.")


if __name__ == "__main__":
    main()
