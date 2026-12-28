"""Recompute published v5 records under a temporary root. No simulation or baseline writes."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import numpy as np
from ada_grasp_ctrl.paths import resolve_external_root
from evaluation import assess
from provenance import audit, read, verify_files, check


def verify(args: tuple) -> int:
    b, entry = args
    label = entry["id"]
    root = b / "cases" / label
    check(root / "done.json", entry["done_sha256"])
    done = read(root / "done.json")
    verify_files(root, done)
    old = read(b / "derived" / label / "trial.json")
    for k, v in entry.items():
        assert v == ("" if old.get(k) is None else str(old[k])), (label, k)
    meta = read(root / "case.json")
    with TemporaryDirectory() as temp:
        out = Path(temp)
        for name in (
            "execution_report.json",
            "control.pkl.gz",
            "mpc_episode.json",
            "replay.npz",
            "replay.json",
            "contacts.npz",
            "measurements.jsonl",
            "events.json",
        ):
            if (root / name).is_file():
                (out / name).symlink_to(root / name)
        j = dict(
            old,
            settings=meta["settings"],
            gains=read(b / "review/runtime.json")[old["method"]]["gains"],
            group="old_" + old["method"],
            fingerprint=old["recorder"],
            exp={"physical_mu": 0.5},
        )
        now = assess(j, out, dict(done, runtime_mu=None if old["method"] == "position" else 0.5))
        for key, expected in old.items():
            if key in ("path", "done_sha256", "recorder"):
                continue
            if isinstance(expected, float):
                np.testing.assert_allclose(now[key], expected, rtol=1e-5, atol=1e-6, err_msg=f"{label} {key}")
            else:
                assert now[key] == expected, (label, key)
        return now["v5_clean"]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    baseline = resolve_external_root("data", "output/benchmark600_187/validated")
    audit(baseline)
    with (baseline / "summary_600.csv").open() as f, ProcessPoolExecutor(2) as pool:
        scores = list(pool.map(verify, [(baseline, x) for x in csv.DictReader(f)]))
    print(len(scores), "published records matched,", sum(scores), "strict successes")
