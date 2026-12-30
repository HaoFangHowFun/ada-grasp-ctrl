# Palm187 six-controller replay

The local experiment branch is based on production 7f5a7dc plus the local A1 Weld implementation.
The A1 runtime digest was checked against the archived full-speed Weld run before starting.
The source of the 1,000 historical results is the five-controller analysis/trials.csv on 68c8575.
The sixth group uses the original A1 plan and the archived full-speed Weld adaptive run as its arm
command reference through the shared interval, following the fifth group's hold200/batch.py.
The current arm command is retained when the adaptive reference has ended. The experiment hook
holds the 22 finger commands after 25 consecutive unsupported lift or hold samples. The original
solver still runs. The default MPC policy is unchanged.

## Local use

From the palm187_six worktree, use the existing tmux session palm187_six_view at
http://127.0.0.1:8089/. If the service is down and the address is free, start it with

```bash
tmux new-session -d -s palm187_six_view -c "$PWD" 'bash script/palm_six/view.sh'
```

The Viser session shares its controls and playback position among connected browsers.
Focus and Overview use the archived Palm187 and A1 camera settings. The force folder uses
the original 0.01 m/N scale. Arrows into solid objects can be occluded. Rotate the camera
or adjust Force scale to inspect them. The green hand normals are 25 mm long.
The current request comes from decisions.csv, within its recorded phase. Missing requests
include Position, Position 2× and the fixed-command CoorGrasp carry. A diagnostic request
continues to be displayed after either Fix Hold switch.

## Read-only verification

The code depends on the adjacent worktrees and their original model and trajectory archives.
The env script imports the archived production shell environment and then selects this worktree's
code and separate output/six_01 directory. Use a separate shell for these checks.

```bash
source script/palm_six/env.sh
python -m unittest palm_six.test_display -v
python -m palm_six.check_approach
python -m palm_six.analysis
python -m palm_six.check_player
```

The last three commands refresh derived reports. check_player creates no network listener.
The interactive check, python -m palm_six.browser, temporarily takes control of the live replay.
If a cache rebuild is needed, python -m palm_six.archive five and python -m palm_six.archive sixth
read the original contacts and replays without physics stepping. Run them before serving.
The batch already completed. The first trial is the smoke test. The recorded exit code of 1
is from one rejected solve on bowl_c0215_600. The terminal classification was drop.
Keep all existing raw data, including the incomplete-stage trials.
