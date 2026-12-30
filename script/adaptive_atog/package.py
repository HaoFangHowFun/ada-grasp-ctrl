"""Package only selected portable experiment records and verify links after extraction."""

from pathlib import Path
import csv
import json
import os
import re
import shutil
import tempfile
import zipfile
from adaptive_contact_sweep import sha

ROOT = Path(os.environ["ATOG_ROOT"])
SOURCE = Path(__file__).resolve().parent


def main() -> None:
    scripts = ROOT / "tools"
    scripts.mkdir(exist_ok=True)
    for p in [*SOURCE.glob("*.py"), SOURCE / "reproduce.sh"]:
        if p.parent != scripts:
            shutil.copy2(p, scripts / p.name)
    if SOURCE != ROOT:
        shutil.copy2(SOURCE / "reproduce.sh", ROOT / "reproduce.sh")
    with (ROOT / "examples/index.json").open() as f:
        items = json.load(f)
    for item in items:
        assert sha(ROOT / "examples" / item["file"]) == item["sha256"]
    fixed = [
        x for x in csv.DictReader((ROOT / "fixed_solver.csv").open()) if x["pose"] == "c0263" and int(x["tick"]) == 58
    ][0]
    dest = ROOT / "examples/DE_B_c0263_600_058_SI.npz"
    shutil.copy2(fixed["matrix"], dest)
    assert sha(dest) == fixed["sha256"]
    names = """report.md README.md validation.md manifest.json run_manifest.yaml run_report.json failures.jsonl
    tests.log fixed.log examples.log audit.log diag.log supplement.log smoke.log single.log v2.log verified8089.log
    ruff.log compile.log static.log baseline.sha256 pilot_runner.py collision_runner.py reproduce.sh""".split()
    files = [ROOT / n for n in names] + list(ROOT.glob("*.csv"))
    for sub, ext in (("figures", "*.png"), ("screens", "*.png"), ("tools", "*.py"), ("examples", "*.npz")):
        files.extend(sorted((ROOT / sub).glob(ext)))
    files.extend([scripts / "reproduce.sh", ROOT / "examples/index.json"])
    for p in files:
        assert p.is_file() and not p.is_symlink()
        if p.suffix in (".md", ".py", ".sh", ".json", ".yaml", ".log", ".jsonl", ".csv"):
            with p.open() as stream:
                for line in stream:
                    if re.search(
                        r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY|"
                        r"(?:ghp_|AKIA)[a-zA-Z0-9]{16,}|sk-[a-zA-Z0-9]{32,}",
                        line,
                    ):
                        raise ValueError(f"Unexpected credential-like string in {p.name}")
    inventory = ROOT / "SHA256SUMS"
    inventory.write_text("".join(f"{sha(p)}  {p.relative_to(ROOT)}\n" for p in sorted(files)))
    files.append(inventory)
    name = ROOT / f"Adaptive_MPC_AtoG_Handoff_{ROOT.name}.zip"
    pending = name.with_suffix(".zip.tmp")
    with zipfile.ZipFile(pending, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            z.write(p, p.relative_to(ROOT))
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(pending) as z:
        assert z.testzip() is None
        z.extractall(tmp)
        base = Path(tmp)
        for p in files:
            assert sha(p) == sha(base / p.relative_to(ROOT))
        links = 0
        for md in base.glob("*.md"):
            for link in re.findall(r"\]\(([^)]+)\)", md.read_text()):
                if link.startswith("http://127.0.0.1:8089"):
                    continue
                assert (base / link).is_file(), (md, link)
                links += 1
        assert len(list(csv.DictReader((base / "raw_index.csv").open()))) == 105
        assert len(list(csv.DictReader((base / "fixed_solver.csv").open()))) == 360
        print("CRC, extracted hashes, links, inventory OK", len(files), links)
    pending.replace(name)
    print(name, name.stat().st_size, sha(name))


if __name__ == "__main__":
    main()
