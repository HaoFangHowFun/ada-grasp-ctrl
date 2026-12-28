#!/usr/bin/env bash
# Run detached from terminal with a unique persistent log for every invocation.
set -eu
cd "$(dirname "$(realpath "$0")")/.."
exec "${PYTHON_BIN:-.conda/bin/python}" - "$@" <<'PY'
from pathlib import Path
import subprocess,sys,time,yaml
args=sys.argv[1:] or ["resume"]
path=args[args.index("--manifest")+1] if "--manifest" in args else "config/benchmarks/friction.yaml"
folder=Path(yaml.safe_load(Path(path).read_text())["output"])/"logs"
folder.mkdir(exist_ok=True,parents=True)
with (folder/f"{args[0]}-{time.time_ns()}.log").open("x") as log:
    p=subprocess.Popen(["bash","script/palm187.sh",*args],stdin=subprocess.DEVNULL,
                       stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print(p.pid,log.name)
PY
