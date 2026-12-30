"""Rebuild the selected local presentation set from its original saved inputs."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ada_grasp_ctrl.paths import resolve_from_root
from ada_grasp_ctrl.placement.session import write_json
from .episode import execute
from .video import export


def prepare(root: Path) -> None:
    """Execute the recorded recipes in a fresh directory and publish an indexed catalog."""
    entries = json.loads(Path(__file__).with_name("recordings.json").read_text())
    root.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema_version=1, episodes=[])
    for entry in entries:
        directory = root / entry["path"]
        result = execute(resolve_from_root(entry["source"]), directory, entry["speed"], entry["mass"])
        with np.load(directory / "trajectory.npz") as trajectory:
            digest = sha256(trajectory["time"].tobytes() + trajectory["qpos"].tobytes()).hexdigest()
        entry["matches_reviewed_recording"] = digest == entry["trajectory_fingerprint"]
        if not entry["matches_reviewed_recording"]:
            entry["label"] = f"Review new outcome — {entry['path'].split('/')[-1]}"
            entry["description"] = f"Measured trajectory differs from the slide recording. Status {result['status']}."
        export(directory)
        manifest["episodes"].append(entry)
        write_json(root / "manifest.json", manifest)
