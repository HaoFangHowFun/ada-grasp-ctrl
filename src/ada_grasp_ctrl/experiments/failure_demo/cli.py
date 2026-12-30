"""Local viewer and headless experiment entry point."""

import argparse
from pathlib import Path

from ada_grasp_ctrl.paths import resolve_from_root
from .episode import execute


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--episode", type=Path, help="Original reviewed episode directory for a fresh physical run")
    mode.add_argument("--export", type=Path, help="Recorded failure-demo directory to encode")
    mode.add_argument(
        "--prepare", action="store_true", help="Rebuild the selected recordings from saved simulation inputs"
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=resolve_from_root("output/failure_demos"),
        help="Viewer catalog directory or fresh destination for --prepare",
    )
    parser.add_argument("--playback-speed", type=float, choices=(0.25, 0.5, 1, 2), default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--speed", type=float, default=1)
    parser.add_argument("--mass", type=float, default=1)
    args = parser.parse_args()
    if args.prepare:
        from .catalog import prepare

        prepare(args.root)
    elif args.export:
        from .video import export

        print(export(args.export, args.playback_speed))
    elif args.episode:
        if not args.output:
            parser.error("--episode requires --output")
        print(execute(args.episode, args.output, args.speed, args.mass), flush=True)
    else:
        from .viewer import serve

        serve(args.root)
