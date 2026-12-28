"""Manifest-driven Palm187 simulation runner. Use script/palm187.sh."""

import argparse
import fcntl
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys
import traceback
from collections import Counter, defaultdict
from importlib.metadata import version
import yaml
from ada_grasp_ctrl.paths import project_root, resolve_external_root
from provenance import audit, read, sha, check, inputs, verify_files

ROOT = project_root()
HERE = Path(__file__).resolve().parent
METHODS = {"position", "coorgrasp", "load_adaptive"}


def write(path: Path, data: object) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=1))
    tmp.replace(path)


def digest(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate(cfg: dict) -> None:
    if cfg["schema_version"] != 1 or not cfg["experiments"]:
        raise ValueError("Expected schema_version 1 and experiments")
    if set(cfg) - set(
        "schema_version baseline preflight sources output workers masses experiments "
        "comparisons objects grasps controllers reuse".split()
    ):
        raise ValueError("Unknown manifest field")
    for label, e in cfg["experiments"].items():
        m = e["controller"]
        if not re.fullmatch("[A-Za-z][A-Za-z0-9_-]*", label) or label.startswith("old_") or m not in METHODS:
            raise ValueError(label)
        if set(e) - {"controller", "ratio", "physical_mu", "mpc_mu", "overrides", "unified_mu", "torsion"}:
            raise ValueError(e)
        if m == "position" and ("mpc_mu" in e or e.get("overrides")):
            raise ValueError("Position cannot request MPC")
        if "unified_mu" in e and (m != "load_adaptive" or type(e["unified_mu"]) is not bool):
            raise ValueError(e)
        if "torsion" in e and (m == "position" or not math.isfinite(e["torsion"]) or e["torsion"] <= 0):
            raise ValueError(e)
        allowed = {"target_normal_force", "lock_rp"}
        if m == "load_adaptive":
            allowed.add("lift_posture_group")
        if set(e.get("overrides", {})) - allowed:
            raise ValueError(e)
        for field in ["ratio", "physical_mu"] + ([] if m == "position" else ["mpc_mu"]):
            x = e[field]
            if type(x) not in (int, float) or not math.isfinite(x) or x <= 0:
                raise ValueError((label, field))
            e[field] = float(x)
    for pair in cfg.get("comparisons", []):
        if len(pair) != 2 or set(pair) - set(cfg["experiments"]) - {"old_" + m for m in METHODS}:
            raise ValueError(pair)


def signature(j: dict) -> str:
    """Exclude run location and submission parameters from trial identity."""
    return digest({k: v for k, v in j.items() if k not in ("plan_path", "fingerprint")})


def case(d: Path, j: dict) -> Path:
    return d / "cases" / j["fingerprint"] / j["id"]


def completed(d: Path, j: dict) -> dict | None:
    p = case(d, j)
    if not p.exists():
        return None
    done = read(p / "done.json")
    meta = read(p / "case.json")
    meta.pop("started")
    if signature(j) != j["fingerprint"] or meta["fingerprint"] != j["fingerprint"]:
        raise ValueError(f"Corrupt fingerprint: {p}")
    if done["id"] != j["id"] or done["fingerprint"] != j["fingerprint"] or signature(meta) != signature(j):
        raise ValueError(f"Trial identity mismatch: {p}")
    verify_files(p, done)
    return done


def subset(values: list, requested: list | None) -> list:
    if requested is None:
        return values
    if not requested or set(requested) - set(values):
        raise ValueError((requested, values))
    return [v for v in values if v in requested]


def build(cfg: dict, a: argparse.Namespace, b: Path, d: Path, workers: int) -> list:
    env = inputs(b)
    r = b / "review"
    w = resolve_external_root("data", cfg["preflight"])
    check(w / "unified/settings.json", env["physics"])
    check(ROOT.parent / "Generalization_Benchmark_Preflight_635096c.zip", env["preflight"])
    for f in ("runtime.json", "manifest.json", "SHA256SUMS"):
        check(w / "unified/review" / f, sha(r / f))
    for line in (r / "SHA256SUMS").read_text().splitlines():
        h, f = line.split("  ", 1)
        check(w / "unified/review" / f, h)
    os.environ.update(B=str(b), W=str(w), RUN="unified", O=str(resolve_external_root("data", cfg["sources"])))
    sys.path.extend([str(b / "tools"), str(w / "tools")])
    from physics import prepare_object, resolve
    from trials import group  # noqa: F401

    manifest = read(r / "manifest.json")
    runtime = read(r / "runtime.json")
    for name, expected in manifest["packages"].items():
        actual = version(name) if name != "pin" else __import__("pinocchio").__version__
        if actual != expected:
            raise ValueError((name, actual, expected))
    objects = {o["key"]: o for o in manifest["objects"]}
    keys = subset(list(objects), a.objects or cfg.get("objects"))
    grasps = subset([c["fixture"] for k in keys for c in objects[k]["candidates"]], a.grasps or cfg.get("grasps"))
    masses = subset(manifest["masses_g"], a.masses or cfg.get("masses"))
    methods = subset(sorted(METHODS), a.controllers or cfg.get("controllers"))
    exps = cfg["experiments"]
    labels = [k for k in subset(list(exps), a.groups) if exps[k]["controller"] in methods]
    if not labels:
        raise ValueError("Empty selection")
    resolved = {(k, g): resolve(runtime, exps[k], g) for k in labels for g in masses}
    code = [
        *sorted((ROOT / "src").rglob("*.py")),
        *sorted((ROOT / "src").rglob("*.yaml")),
        ROOT / "script/run_me231a_v5.py",
        *(HERE / f for f in ["physics.py", "trials.py", "evaluation.py", "provenance.py", "runner.py"]),
        ROOT / "script/palm187.sh",
    ]
    if "reuse" in cfg:
        code.append(HERE / "matched.py")
    source = {str(f.relative_to(ROOT)): sha(f) for f in code}
    common = dict(
        source=digest(source),
        baseline=env["contract"],
        protocol=sha(HERE / "evaluation.py"),
        versions=manifest["packages"],
        python=sys.version,
        seed=4,
    )
    write(d / "source.json", source)
    ratios = sorted({exps[k]["ratio"] for k in labels})
    mus = sorted({exps[k]["physical_mu"] for k in labels})
    prep = d / "preflight" / digest([common, ratios, mus, masses, keys])
    prep.mkdir(exist_ok=True, parents=True)
    todo = []
    for k in keys:
        o = objects[k]
        for c in o["candidates"]:
            for f, h in read(r / c["plan"])["references"].items():
                check(Path(f), h)
        todo.append((o, ratios, mus, masses, prep))
    with mp.get_context("fork").Pool(workers) as pool:
        checks = sum(pool.map(prepare_object, todo), [])
    write(prep / "checks.json", checks)
    if any(not i.get("supported", True) for i in checks):
        raise ValueError(f"Table instability: {prep}/checks.json")
    initial = {i["id"]: i["initial_sha256"] for i in read(b / "baselines/position.json")["entries"]}
    jobs = []
    for k in keys:
        o = objects[k]
        for g in masses:
            state = o["states"][str(g)]
            for c in o["candidates"]:
                name = c["fixture"]
                if name not in grasps:
                    continue
                for label in labels:
                    exp = exps[label]
                    m = exp["controller"]
                    config, settings, control = resolved[label, g]
                    ratio = exp["ratio"]
                    path = r / c["plan"] if ratio == 2 else prep / f"{name}_{ratio}.json"
                    p = read(path)
                    j = dict(
                        id=f"{name}_{g}_{label}",
                        key=k,
                        candidate=name,
                        group=label,
                        exp=exp,
                        method=m,
                        mass_g=g,
                        plan_path=str(path),
                        plan=sha(path),
                        original=c["sha256"],
                        asset_file=o["asset_file"],
                        asset=sha(r / o["asset_file"]),
                        model=env["models"][k],
                        table=sha(Path(config["table_plane"])),
                        reset_path=state["path"],
                        reset=state["sha256"],
                        pre=p["reset_by_mass"][str(g)]["sha256"],
                        initial_sha256=initial[f"{name}_{g}_position"],
                        config=config,
                        settings=settings,
                        control=control,
                        gains=runtime[m]["gains"],
                        kp=runtime[m].get("kp"),
                        **common,
                    )
                    j["fingerprint"] = signature(j)
                    jobs.append(j)
    assert len(jobs) == len({j["id"] for j in jobs}) == len(masses) * len(grasps) * len(labels)
    write(
        d / "run_manifest.yaml",
        dict(
            config=cfg,
            workers=workers,
            checks=str(prep / "checks.json"),
            trials=len(jobs),
            resolved={k: resolved[k, masses[0]] for k in labels},
            **common,
        ),
    )
    write(d / "matrix.json", jobs)
    print("matrix", len(jobs), common["source"], "workers", workers, flush=True)
    return jobs


def execute(d: Path, jobs: list, workers: int) -> list:
    from trials import group

    todo = defaultdict(list)
    for j in jobs:
        if not completed(d, j):
            todo[j["key"], j["mass_g"]].append(j)
    print("remaining", sum(map(len, todo.values())), "of", len(jobs), flush=True)
    errors = []
    if todo:
        with mp.get_context("fork").Pool(min(workers, len(todo)), maxtasksperchild=1) as pool:
            for batch in pool.imap_unordered(group, [(v, d) for v in todo.values()]):
                errors.extend(batch)
                if batch:
                    with (d / "failures.jsonl").open("a") as f:
                        for err in batch:
                            print(json.dumps(err), file=f)
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=["audit", "preflight", "smoke", "run", "resume", "status", "report", "replay"]
    )
    parser.add_argument("--manifest", default="config/benchmarks/friction.yaml")
    for field in ("groups", "objects", "grasps", "controllers", "masses"):
        parser.add_argument("--" + field, nargs="+", type=int if field == "masses" else str)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--port", type=int, default=8089)
    a = parser.parse_args()
    cfg = yaml.safe_load((ROOT / a.manifest).read_text())
    validate(cfg)
    b = resolve_external_root("data", cfg["baseline"])
    d = resolve_external_root("output", cfg["output"])
    if "reuse" in cfg:
        archive = resolve_external_root("data", cfg["reuse"]["root"])
        if d == archive or archive in d.parents or d in archive.parents:
            raise ValueError("Output overlaps archived trials")
    if d == b or b in d.parents or d in b.parents:
        raise ValueError("Output overlaps baseline")
    for folder in ("cases", "pending", "logs"):
        (d / folder).mkdir(exist_ok=True, parents=True)
    if a.action == "status" and not (d / "matrix.json").exists():
        print("No published matrix yet. See", d / "logs")
        return 0
    if a.action == "status":
        jobs = read(d / "matrix.json")
        done = [read(case(d, j) / "done.json") for j in jobs if (case(d, j) / "done.json").exists()]
        print(
            len(done), "/", len(jobs), Counter(x["id"].split("_")[-1] for x in done), Counter(i["reason"] for i in done)
        )
        return 0
    if a.action == "replay":
        from viewer import serve

        serve(cfg, b, d, a.port)
        return 0
    lock = (d / "batch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    workers = min(a.workers or cfg["workers"], max(1, len(os.sched_getaffinity(0)) - 2))
    if (d / "PAUSE").exists():
        raise ValueError("PAUSE present")
    print("checking archive", b, flush=True)
    if "closing_v1" in cfg.get("reuse", {}):
        from closing import benchmark

        return benchmark(cfg, a, b, d, workers)
    write(d / "audit.json", audit(b))
    if a.action == "audit":
        return 0
    if "reuse" in cfg:
        from matched import benchmark

        return benchmark(cfg, a, b, d, workers)
    jobs = build(cfg, a, b, d, workers)
    if a.action == "preflight":
        return 0
    errors = []
    if a.action != "report":
        smoke = []
        for i, k in enumerate(dict.fromkeys(j["group"] for j in jobs)):
            possible = [j for j in jobs if j["group"] == k]
            smoke.append(possible[(i * 37) % len(possible)])
        errors = execute(d, smoke, workers)
        if errors:
            raise RuntimeError(errors)
        for j in smoke:
            x = completed(d, j)
            assert x and x["runtime_mu"] == j["exp"].get("mpc_mu")
            assert signature(dict(j, plan="changed")) != j["fingerprint"]
        assert not execute(d, smoke, workers)
        print("smoke and reuse verified", len(smoke), flush=True)
        if a.action == "smoke":
            return 0
        errors = execute(d, jobs, workers)
    from report import report

    return report(cfg, b, d, jobs, errors)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(2)
