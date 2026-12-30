"""Package explicit outputs and check archived bytes, links and window alignment."""

import hashlib
import json
import csv
import io
import inspect
from pathlib import Path
import os
import re
import zipfile
import numpy as np
from PIL import Image
from analyze import evaluate_run, summarize, airborne

root = Path(os.environ["HTOK_ROOT"])


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    path = root / f"Adaptive_MPC_HtoK_Handoff_{root.name}.zip"
    (root / "criteria.py.txt").write_text(
        "\n\n".join(inspect.getsource(fn) for fn in [evaluate_run, summarize, airborne])
    )
    manifest = json.loads((root / "manifest.json").read_text())
    for file, expected in manifest["settings"]["code"].items():
        assert digest(root / "tools" / file) == expected, file
    manifest["tool_sha256"] = {p.name: digest(p) for p in (root / "tools").glob("*") if p.is_file()}
    manifest["baseline"] = "output/adaptive_mpc_atog/20261221_125057"
    manifest["tracked_diff_sha256"] = (root / "diff.sha256").read_text().split()[0]
    manifest["checks"] = dict(
        formal=60,
        frames=162710,
        ticks=6266,
        paired_boundaries=45,
        rejected=80,
        retries=0,
        unittest="1052 OK, 90 skipped, outer session 143",
        gate="Shadow mismatch in three samples",
        browser="Chrome 8089 passed",
    )
    raw = list(csv.DictReader((root / "raw_index.csv").open()))
    assert len(raw) == len(set(x["run_id"] for x in raw)) == 60
    for r in manifest["rows"]:
        idx = next(x for x in raw if x["run_id"] == r["run_id"])
        r["exit_code"] = int(idx["exit_code"])
        assert r["status"] == "new" and (Path(r["run_path"]) / "ready.json").is_file()
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    names = """README.md report.md validation.md reproduce.sh manifest.json run_manifest.yaml run_report.json
    failures.jsonl
    before.txt diff.sha256 baseline_verify.log old_service.txt criteria.py.txt audit.log check.log smoke.log
    tests.log pilot.log second.log hij.log resume.log browser_verified.log browser_evidence.json wall.log
    supplement.log resume_check.log static.log regression.txt""".split()
    files = [root / f for f in names] + sorted(root.glob("*.csv"))
    for sub in ["tools", "examples", "screens", "figures"]:
        files.extend(sorted(p for p in (root / sub).rglob("*") if p.is_file() and "__pycache__" not in p.parts))
    hashes = {p.relative_to(root).as_posix(): digest(p) for p in files}
    (root / "SHA256SUMS").write_text("".join(f"{s}  {p}\n" for p, s in hashes.items()))
    with zipfile.ZipFile(path.with_suffix(".partial"), "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for f in files + [root / "SHA256SUMS"]:
            z.write(f, f.relative_to(root).as_posix())
    with zipfile.ZipFile(path.with_suffix(".partial")) as z:
        assert z.testzip() is None
        for name, signature in hashes.items():
            data = z.read(name)
            assert signature == hashlib.sha256(data).hexdigest()
            if name.endswith(".md"):
                for link in re.findall(r"\]\(([^)]+)\)", data.decode()):
                    if not link.startswith("http"):
                        assert link in hashes, link
            if name.endswith(".png"):
                Image.open(io.BytesIO(data)).verify()
            if name.endswith("/window.npz"):
                with np.load(io.BytesIO(data)) as w:
                    assert len(w["offsets"]) == len(w["frame_id"]) + 1 and w["offsets"][-1] == len(w["geom"])
                    assert np.isfinite(w["qpos"]).all()
            if name.endswith("/050.npz") or name.endswith("E_050.npz"):
                with np.load(io.BytesIO(data)) as w:
                    assert np.isfinite(w["candidate"]).all()
        assert len(z.read("force_trace.csv").splitlines()) == 162711
        assert len(z.read("decisions.csv").splitlines()) == 6267
        assert len(z.read("trials.csv").splitlines()) == 61
        print(
            "verified", len(z.namelist()), "files, checksums, 60 trials, 6266 ticks, 162710 frames, windows and links"
        )
    path.with_suffix(".partial").replace(path)
    print(path, path.stat().st_size, digest(path))


if __name__ == "__main__":
    main()
