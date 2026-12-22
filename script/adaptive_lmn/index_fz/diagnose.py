"""Offline audit of finger forces in recorded LMN trials. No dynamics or optimizer calls."""

from pathlib import Path
import argparse
import csv
import json
import hashlib
import sys
import numpy as np
import mujoco as mj

POSES = ("c0263", "c0245")
SOURCE = Path("/home/hao-fang/hugs-workspace/ada-grasp-ctrl/output/adaptive_mpc_lmn/20261221_172943")
HERE = Path(__file__).resolve().parent


def digest(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def write(out: Path, name: str, rows: list) -> None:
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for row in rows for k in row)), restval="NA")
        w.writeheader()
        for row in rows:
            w.writerow({k: "NA" if v is None else v for k, v in row.items()})


def vector(label: str, v: np.ndarray) -> dict:
    return dict(zip([label + "_" + k for k in "xyz"], v))


def physical(pose: str, r: object, ref: dict, data: dict, log: dict) -> None:
    """Project raw geom-ordered wrenches onto world axes and verify their sign."""
    m = mj.MjModel.from_binary_path(str(r.path / "scene.mjb"))
    obj = m.body("object").id
    dof = m.jnt_dofadr[m.body_jntadr[obj]]
    with np.load(r.path / "native.npz") as z:
        offsets = z["offsets"]
        t0, t1 = r.home + 250, r.home + 750
        frames = np.repeat(np.arange(r.end + 1), np.diff(offsets))
        geom = z["geom"]
        body = m.geom_bodyid[geom]
        side = (body[:, 1] == obj).astype(float) - (body[:, 0] == obj)
        basis = z["frame"].reshape(-1, 3, 3) * side[:, None, None]
        local = z["wrench"][:, :3]
        world = np.einsum("ni,nij->nj", local, basis)
        total = np.zeros((r.end + 1, 3))
        np.add.at(total, frames, world)
        linear = z["qfrc_constraint"][:, dof : dof + 3]
        win = slice(t0, t1)
        check = np.max(abs(total[win] - linear[win]))
        assert check < 1e-8, check
        log["max_cup_force_closure_N"] = float(check)
        others = np.where(side > 0, body[:, 0], body[:, 1])
        is_index = np.array([m.body(i).name.startswith("right_index_") for i in range(m.nbody)])
        include = (side != 0) & is_index[others] & (local[:, 0] > 1e-6)
        sel = np.flatnonzero(include & (frames >= t0) & (frames < t1))
        assert np.allclose(z["friction"][sel, :2], 0.5) and np.all(z["dim"][sel] == 4)
        log["cup_second_points"] = int((side[sel] == 1).sum())
        log["contact_count"] = len(sel)
        log["cone_type"] = str(mj.mjtCone(m.opt.cone))
        pos = z["pos"]
        rot = z["xmat"][:, obj].reshape(-1, 3, 3)
        origin = z["xpos"][:, obj]
        track = z["track"]
        cid = z["cid"]
        depth = z["dist"]
        # Native point velocities use the same body material point on each side.
        v = (z["v1"] - z["v2"]) * side[:, None] * 1000
        n = basis[:, 0, :]
        vt = v - (v * n).sum(axis=1)[:, None] * n
        speed = np.linalg.norm(vt, axis=1)
        normal = n * local[:, 0, None]
        tangent = world - normal
        mu = z["friction"][:, 0]
        cap = local[:, 0] * (n[:, 2] + mu * np.sqrt(np.maximum(0, 1 - n[:, 2] ** 2)))
        log["max_trace_error_N"] = 0.0
        log["max_speed_error_mm_s"] = 0.0
        # Archive just the input rows used for the independent world force reconstruction.
        used = (frames >= t0) & (frames < t1) & (side != 0)
        np.savez_compressed(
            Path(log["snapshot"]) / f"{pose}_raw.npz",
            frame=frames[used],
            geom=geom[used],
            body=body[used],
            object_body=obj,
            body_names=np.array([m.body(i).name for i in range(m.nbody)]),
            bases=z["frame"][used],
            local_wrench=z["wrench"][used],
            position=pos[used],
            v1=z["v1"][used],
            v2=z["v2"][used],
            track=track[used],
            friction=z["friction"][used],
            object_rotation=rot[win],
            object_origin=origin[win],
            qfrc_world=linear[win],
        )
        del log["snapshot"]
        for i in range(t0, t1):
            ix = sel[frames[sel] == i]
            pts = r.contacts(i)
            pts = pts[pts[:, 1] == 1]
            np.testing.assert_array_equal(pts[:, 17], cid[ix])
            np.testing.assert_allclose(pts[:, 9:12], world[ix], rtol=0, atol=1e-10)
            log["max_speed_error_mm_s"] = max(
                log["max_speed_error_mm_s"], float(np.max(abs(pts[:, 16] * 1000 - speed[ix])))
            )
            key = dict(pose=pose, frame=i, lift_s=round(r.rel(i), 3))
            for j in ix:
                q = (pos[j] - origin[i]) @ rot[i] * 1000
                h, c = geom[j] if side[j] == 1 else geom[j, ::-1]
                ft = np.linalg.norm(tangent[j])
                data["points"].append(
                    dict(
                        **key,
                        point=cid[j],
                        track=track[j],
                        hand_geom=h,
                        cup_geom=c,
                        link=m.body(others[j]).name,
                        **vector("world_mm", pos[j] * 1000),
                        **vector("cup_mm", q),
                        **vector("normal", n[j]),
                        **vector("cup_normal", n[j] @ rot[i]),
                        **vector("vt_mm_s", vt[j]),
                        **vector("ft_N", tangent[j]),
                        speed_mm_s=speed[j],
                        above5=speed[j] > 5,
                        dist_mm=depth[j] * 1000,
                        fn=local[j, 0],
                        normal_z_N=normal[j, 2],
                        tangent_z_N=tangent[j, 2],
                        fz=world[j, 2],
                        ft_N=ft,
                        utilization=ft / (mu[j] * local[j, 0]),
                        up_fraction=tangent[j, 2] / (ft * np.sqrt(1 - n[j, 2] ** 2)) if ft > 1e-12 else None,
                        cone_max_fz=cap[j],
                    )
                )
            fn = local[ix, 0].sum()
            row = dict(
                **key,
                fn=fn,
                normal_z_N=normal[ix, 2].sum(),
                tangent_z_N=tangent[ix, 2].sum(),
                fz=world[ix, 2].sum(),
                cone_max_fz=cap[ix].sum(),
                weighted_nz=normal[ix, 2].sum() / fn,
                speed_mm_s=np.average(speed[ix], weights=local[ix, 0]),
                vt_z_mm_s=np.average(vt[ix, 2], weights=local[ix, 0]),
                any_above5=bool((speed[ix] > 5).any()),
                hand_fz=r.f["hand_fz"][i],
                table_fz=r.f["table_fz"][i],
                other_fz=r.f["hand_fz"][i] - world[ix, 2].sum(),
                points=len(ix),
            )
            for k in ("index_n", "index_fz", "hand_fz", "table_n"):
                expected = float(ref[(pose, i)][k])
                actual = row[dict(index_n="fn", index_fz="fz", hand_fz="hand_fz", table_n="table_fz")[k]]
                log["max_trace_error_N"] = max(log["max_trace_error_N"], float(abs(expected - actual)))
            data["physics"].append(row)
        assert log["max_trace_error_N"] < 1e-7 and log["max_speed_error_mm_s"] < 1e-7


def decomp(f: np.ndarray, axes: np.ndarray, idx: np.ndarray) -> np.ndarray:
    h = f.reshape(-1, 3)[idx]
    a = axes[idx] * h
    return np.array([h[:, 0].sum(), a[:, 0].sum(), a[:, 1:].sum(), a.sum()])


def components(label: str, v: np.ndarray) -> dict:
    return dict(zip([label + "_" + k for k in ("fn", "normal_z", "tangent_z", "fz")], v))


def tick_data(pose: str, r: object, data: dict, log: dict, parts: object) -> None:
    """Evaluate an existing candidate and one cost slice at unchanged controls and normals."""
    maxcost = 0.0
    for i, t in zip(r.starts, r.ticks):
        if t["phase"] not in ("lift", "hold"):
            continue
        ts = round(r.rel(i), 3)
        key = dict(pose=pose, tick=t["tick_id"], frame=i, phase=t["phase"], lift_s=ts, in_window=1 <= ts < 3)
        with np.load(r.path / "matrices" / f"{t['tick_id']:03}.npz") as mat:
            z = {k: mat[k] for k in mat.files}
        assert t["solver"]["accepted"] and not t["clipped"]
        np.testing.assert_array_equal(z["W"], [1, 1, 0, 1, 1, 1])
        np.testing.assert_allclose(z["applied"], z["delta"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(z["candidate"][28:], z["prediction"], rtol=0, atol=1e-10)
        assert not z["minimum"].any() and z["wf"] == 1 and z["mu"] == 0.5
        mask = z["finger"] == 1
        a = z["frame"][:, 2, :]
        a1 = z["G"][2].reshape(-1, 3)
        np.testing.assert_allclose(a1, (z["rot"] @ z["frame"])[:, 2, :], atol=1e-10)
        f = z["f"]
        h = z["prediction"]
        model = f + z["B"] @ (z["applied"] - z["b"])
        np.testing.assert_allclose(h[::3], model[::3], atol=1e-5, rtol=0)
        measured = decomp(f, a, mask)
        pred = decomp(h, a1, mask)
        frozen = decomp(h, a, mask)
        vals = dict(
            **key,
            **components("measured", measured),
            **components("predicted", pred),
            predicted_fixed_frame_fz=frozen[-1],
            model_fz=decomp(model, a1, mask)[-1],
            measured_hand_fz=t["fz"],
            predicted_hand_fz=z["G"][2] @ h,
            target_n=t["target"],
            predicted_grip_n=h[::3].sum(),
            actual_t_fz=r.f["vertical_n"][i, 1],
        )
        for step in [1, 25]:
            if i + step <= r.end:
                j = i + step
                pts = r.contacts(j)
                pts = pts[pts[:, 1] == 1]
                actual = np.array(
                    [pts[:, 8].sum(), pts[:, 7] @ pts[:, 8], pts[:, 11].sum() - pts[:, 7] @ pts[:, 8], pts[:, 11].sum()]
                )
                vals.update(components("actual_" + str(step * 4) + "ms", actual))
                if step == 25:
                    vals.update(
                        error_fz=pred[-1] - actual[-1],
                        error_normal=pred[1] - actual[1],
                        error_tangent=pred[2] - actual[2],
                        next_hand_fz=r.f["hand_fz"][j],
                        next_table_fz=r.f["table_fz"][j],
                    )
                    u = r.tick(j)
                    if u and u["tick_id"] == t["tick_id"] + 1:
                        with np.load(r.path / "matrices" / f"{u['tick_id']:03}.npz") as nxt:
                            vals["next_measured_fz"] = decomp(nxt["f"], nxt["frame"][:, 2, :], nxt["finger"] == 1)[-1]
        data["decisions"].append(vals)
        if not key["in_window"]:
            continue
        x = z["candidate"].copy()
        costs = parts(z, x)
        maxcost = max(maxcost, abs(sum(costs.values()) - t["solver"]["fun"]))
        hh = h.reshape(-1, 3)
        d = np.zeros_like(hh)
        idx = np.flatnonzero(mask)
        nz = a1[idx, 0]
        tz = a1[idx, 1:]
        vertical = tz / np.linalg.norm(tz, axis=1)[:, None]
        # Convex interpolation within each existing cone. Do not change optimization settings.
        d[idx, 1:] = vertical * (0.5 * hh[idx, 0, None]) - hh[idx, 1:]
        cap = pred[-1] + np.sum(d * a1)
        eta = np.linalg.norm(hh[idx, 1:], axis=1) / (0.5 * hh[idx, 0])
        # On the recorded solution, tangential stationarity is a disk projection.
        # Only the wrench and tangential residual have tangential derivatives.
        weighted = z["W"] * (z["G"] @ h)
        gt = z["G"].T @ weighted
        raw_t = model.reshape(-1, 3)[idx, 1:]
        vec = raw_t - gt.reshape(-1, 3)[idx, 1:] / 0.1
        radius = 0.5 * hh[idx, 0]
        projected = vec / np.maximum(1.0, np.linalg.norm(vec, axis=1) / radius)[:, None]
        residual = hh[idx, 1:] - projected
        tang_grad = 2 * gt + 0.2 * (h - model)
        np.testing.assert_allclose(
            tang_grad.reshape(-1, 3)[:, 1:], z["candidate_gradient"][28:].reshape(-1, 3)[:, 1:], rtol=0, atol=1e-9
        )
        for k, j in enumerate(idx):
            data["decision_points"].append(
                dict(
                    **key,
                    track=z["track"][j],
                    link=z["link"][j],
                    nz=nz[k],
                    fn=hh[j, 0],
                    normal_z_N=nz[k] * hh[j, 0],
                    tangent_z_N=tz[k] @ hh[j, 1:],
                    utilization=eta[k],
                    cone_margin_N=0.5 * hh[j, 0] - np.linalg.norm(hh[j, 1:]),
                    cone_max_fz=hh[j, 0] * (nz[k] + 0.5 * np.linalg.norm(tz[k])),
                    model_tangent_z=tz[k] @ model.reshape(-1, 3)[j, 1:],
                )
            )
        row = dict(
            **key,
            **costs,
            pred_fz=pred[-1],
            model_tz=np.sum(tz * raw_t),
            wrench_term_z=np.sum(tz * (vec - raw_t)),
            cone_term_z=np.sum(tz * (projected - vec)),
            residual_z=np.sum(tz * residual),
            predicted_tz=pred[2],
            stationarity_residual_norm=np.linalg.norm(residual),
            active_points=int((radius - np.linalg.norm(hh[idx, 1:], axis=1) <= 1e-5).sum()),
            cone_max_fz=cap,
            max_utilization=max(eta),
            min_utilization=min(eta),
            normal_model_max_residual=np.max(abs(h[::3] - model[::3])),
            grip_shortfall=max(0, z["floor"] - sum(h[::3])),
        )
        for label, alpha in [("max", 1.0), ("zero", -pred[-1] / (cap - pred[-1]) if pred[-1] < 0 <= cap else None)]:
            if alpha is None:
                continue
            xx = x.copy()
            xx[28:] += alpha * d.ravel()
            assert np.all(np.linalg.norm(xx[28:].reshape(-1, 3)[:, 1:], axis=1) <= 0.5 * hh[:, 0] + 1e-5)
            alt = parts(z, xx)
            for k in costs:
                if k not in ["wrench", "tangent"]:
                    assert abs(costs[k] - alt[k]) < 1e-10
            change = (z["G"] @ xx[28:]) ** 2 - (z["G"] @ h) ** 2
            row.update(
                {
                    label + "_alpha": alpha,
                    label + "_delta_xy": change[:2].sum(),
                    label + "_delta_moment": change[3:].sum(),
                    label + "_delta_wrench": alt["wrench"] - costs["wrench"],
                    label + "_delta_tangent": alt["tangent"] - costs["tangent"],
                    label + "_delta_cost": sum(alt.values()) - sum(costs.values()),
                }
            )
        data["cost_slice"].append(row)
    log["max_cost_error"] = float(maxcost)
    assert maxcost < 1e-7


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=SOURCE)
    ap.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()
    root = args.source.resolve()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    repo = root.parents[2]
    sys.path[:0] = [str(root / "tools"), str(repo / "src"), str(repo / "script")]
    from frames import Run
    from control import parts

    data = {k: [] for k in ("physics", "points", "decisions", "decision_points", "cost_slice")}
    with (root / "force_trace.csv").open() as f:
        ref = {
            (a["pose"], int(a["frame"])): a
            for a in csv.DictReader(f)
            if a["group"] == "L" and a["mass"] == "800" and a["pose"] in POSES
        }
    with (root / "raw_index.csv").open() as f:
        source = [a for a in csv.DictReader(f) if a["group"] == "L" and a["mass_g"] == "800" and a["pose"] in POSES]
    assert len(source) == 2
    write(out, "source", source)
    checks = {}
    for row in source:
        pose = row["pose"]
        path = root / "runs/L/P" / pose / "800/A"
        r = Run(path)
        log = checks[pose] = dict(lift_frame=r.lift, clear_frame=r.clear)
        assert r.info["run_id"] == row["run_id"]
        for key, fn in [
            ("replay", "replay.npz"),
            ("scene", "scene.mjb"),
            ("native", "native.npz"),
            ("contacts", "contacts.npz"),
            ("ticks", "ticks.jsonl"),
            ("model", "model.json"),
        ]:
            assert digest(path / fn) == row[key + "_sha"]
        archive = out / "inputs"
        archive.mkdir(exist_ok=True)
        log["snapshot"] = str(archive)
        import shutil

        for tick in r.ticks:
            k = tick["tick_id"]
            if 250 <= r.starts[k] - r.home < 750:
                shutil.copyfile(path / "matrices" / f"{k:03}.npz", archive / f"{pose}_{k:03}.npz")
        physical(pose, r, ref, data, log)
        tick_data(pose, r, data, log, parts)
        print(pose, log, flush=True)
    for key, rows in data.items():
        write(out, key, rows)
    (out / "checks.json").write_text(
        json.dumps(
            dict(source=str(root), python=sys.version, mujoco=mj.__version__, numpy=np.__version__, checks=checks),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
