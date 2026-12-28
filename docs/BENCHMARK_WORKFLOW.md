# Palm187 simulation benchmark

This workflow extends the approved 600-run experiment at `fb63f813086e6c084b54665ad3c4cd3a00b6bfaa`. It runs the ME231A simulation executor directly. It never selects a new grasp, launches ROS, sends hardware commands or edits the historical dataset.

## Run on the experiment host

Use the isolated checkout. Its Python 3.10 environment is linked from the main checkout. Keep the three sibling directories in place. The historical plans contain absolute asset references.

```bash
cd /home/hao-fang/hugs-workspace/palm187_fb63f81
bash script/palm187.sh status
tail -n 15 output/palm187_friction/logs/run-*.log
# Start a new batch or resume an interrupted one. Run only one of these.
bash script/palm187_launch.sh run
bash script/palm187_launch.sh resume
```

The launcher prints a PID and a unique log path, starts a new session and closes terminal input. Use `bash script/palm187.sh run` for foreground execution. A file lock prevents concurrent writers in the same output directory. Start with 8 workers on this 8-core host. Each worker uses one BLAS thread. The runner caps concurrency at the available CPU affinity minus two logical CPUs, with a minimum of one. Check free disk space and RAM before a large run. The historical 600 cases alone occupy about 13 GiB. Allow at least twice that for a new 1,200-run matrix, plus headroom for temporary files and any prior fingerprints.

The first invocation spends time checking inputs before publishing a matrix. Status reads the last published matrix and counts atomic completions, including failed grasps. It is a quick progress view. Resume and report recheck file hashes. After a disconnect, first check the log and the printed PID. After a reboot or process loss, repeat the same command with `resume`, including any subset flags. To pause between trials, create `output/palm187_friction/PAUSE`, wait for the running process to exit and move the marker to a different filename before resuming. An interrupted process may leave pending directories. Use `report` for a partial report listing missing IDs. Never promote a pending directory manually.

## Replay

Open [local Viser](http://127.0.0.1:8089/). When stopped, start it with the following command.

```bash
bash script/palm187_launch.sh replay
```

The viewer binds to loopback only. Use an SSH local port forward for remote access. If 8089 is occupied, identify the service first. A separate test viewer can use `--port 18090`. The controls select object, approved fixture, mass and experiment. Labels give ratio, physical sliding friction and MPC cone coefficient. Legacy labels show the hand-side exception. Jump to Lift or Hold or use the 4 ms slider. The server reads recorded states and loads pending starts from the frozen pregrasp. It refreshes completion counts while the batch runs. Restart the viewer after changing the matrix. A completed simulation can fail strict scoring.

## Inputs and provenance

The versioned manifest is [config/benchmarks/friction.yaml](../config/benchmarks/friction.yaml). Paths resolve from this checkout. The local archive and source trees are required, and are intentionally excluded from Git.

| Manifest field | Local content |
|---|---|
| baseline | `output/benchmark600_187/validated` including the complete review, published CSV, derived trials, compiled MJBs, tools, checksums, baselines and raw cases |
| preflight | `../preflight_635096c/output/generalization` with the identical unified review, settings and canonical source inputs |
| sources | `../ada-grasp-ctrl/output` including raw native predictions, scene configs and the approved CRX/Sharpa robot snapshot |
| output | Separate writable root. Historical paths cannot be reused as the output. |

Keep the original approved `../Generalization_Benchmark_Preflight_635096c.zip` for checksum verification. No report ZIP is generated. Use the package versions pinned in the baseline review and `dependencies.txt`, including MuJoCo 3.6.0, NumPy 1.26.4 and SciPy 1.15.3. The launcher sets Python and BLAS environment variables. Override `PYTHON_BIN` for a compatible interpreter. Only use trusted local input trees. The runner imports the archived scene builder and observer after verifying their checksums. The controller diagnostic pickle is read only from the current simulation or verified historical files.

```bash
bash script/palm187.sh audit
bash script/palm187.sh preflight
bash script/palm187.sh smoke
bash script/palm187.sh report
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .conda/bin/python -B script/palm187/check_reduction.py
```

- Audit checks the pinned historical contract, model and review hashes, matrix and published summary, all completion records and their raw file inventories. It tests both tangential sliding components by geom pair in every historical contact.
- Preflight also checks input references, environment versions, gains, geometry, IK and stability. The 10 s stability check starts from the approved reset with stationary robot commands and the original object-only gravity. The last 250 samples require linear RMS at most 1 mm/s, angular RMS at most 0.5 degrees/s and continuous support. Unstable scenes stop the batch with the measurements in the preflight folder. Never alter the reset or tune contact parameters to clear this gate.
- Smoke selects one deterministic fixture and mass per selected configuration, observes the live MPC instance, validates logs, then repeats the lookup with zero expected submissions. Strict failures remain completed data. Run and resume perform these phases automatically.
- Report revalidates the selected inputs, rebuilds the selected matrix and aggregates the matching cases without executing new trials. The optional reduction check recomputes all historical trial metrics in temporary directories and compares them to the published records. It does not replay control.
- Exit 0 means the requested action completed normally. An aggregate exit 1 indicates missing cases, execution errors or solver degradation. Inspect `run_report.json` and `failures.jsonl`. Exit 2 indicates a blocking error, such as a checksum mismatch, failed smoke or a locked output. The detached launcher's exit code only describes process creation. Review the log for the batch outcome.

## Edit a manifest

Copy the supplied YAML, keep all four input/output path settings explicit, choose a new output for a separate study and edit the experiments and comparisons together. The following is a complete small example.

```yaml
schema_version: 1
baseline: output/benchmark600_187/validated
preflight: ../preflight_635096c/output/generalization
sources: ../ada-grasp-ctrl/output
output: output/palm187_example
workers: 2
objects: [can]
grasps: [can_c0251]
masses: [100, 800]
experiments:
  P1: {controller: position, ratio: 1.0, physical_mu: 0.6}
  P2: {controller: position, ratio: 2.0, physical_mu: 0.6}
comparisons: [[P1, P2]]
```

Save as `config/benchmarks/example.yaml`. Use the same `--manifest` on all actions.

```bash
bash script/palm187.sh smoke --manifest config/benchmarks/example.yaml
bash script/palm187_launch.sh run --manifest config/benchmarks/example.yaml
bash script/palm187.sh status --manifest config/benchmarks/example.yaml
bash script/palm187.sh report --manifest config/benchmarks/example.yaml
bash script/palm187_launch.sh replay --manifest config/benchmarks/example.yaml --port 18090
```

For a subset of the main study, use the following syntax when no batch is active. Subsets change the active matrix, status and report scope. Re-run the unfiltered report to return to the full matrix. Raw cases persist.

```bash
bash script/palm187.sh run --groups E F --controllers load_adaptive --objects can --grasps can_c0251 --masses 100 800 --workers 2
```

- Objects, grasps, controller names and masses are optional YAML lists. Use the exact fixture IDs from the approved review manifest, with no replacement for failures. CLI selections override the corresponding lists. Configuration IDs must begin with a letter. Reserve `old_position`, `old_coorgrasp` and `old_load_adaptive` for historical comparisons.
- Supply positive `ratio` and `physical_mu` for every configuration. Position rejects MPC fields and overrides. For `coorgrasp` and `load_adaptive`, specify `mpc_mu` separately. Supported MPC overrides are `target_normal_force` and `lock_rp`. This workflow fixes the adaptive posture group to E. Preserve the agreed 15 N CoorGrasp and 5 N adaptive base target when extending this study.
- The baseline 200% plans are reused byte for byte. Other ratios decode the approved right_full sample from `inference_native/original_auto.npz`. The formula is `grasp + ratio * (raw_squeeze - grasp)` for each finger joint and wrist translation, preserving the predicted squeeze rotation. Apply the frozen world transform and seed squeeze IK from the approved grasp. Only the squeeze, lift and hold suffix is rebuilt. The 50 vertical steps are each 2 mm and 0.1 s. Hold lasts 2 s. Adaptive execution retains its original private reference update.
- Each job records source and protocol hashes, dependencies, resolved settings, simulator assets, table calibration, original plan, actual plan, reset, pregrasp and initial state. The source hash includes the runner, evaluator, simulation and controller code and YAML. A source change can conservatively invalidate more than one method. The group ID is also part of the key. Worker count and submission order do not enter trial identity. Code and inputs must remain fixed while the batch runs.
- Each trial publishes from `pending/` to `cases/<fingerprint>/<id>/` by atomic rename. A changed identity produces a separate directory. An existing record with a failed hash check blocks reuse. Preserve that directory for investigation. Restore the trusted input or use a fresh output root before retrying. All historical trials enter comparisons as separate groups only.

## Physics caveat and evaluation

**Historical contact friction differs from the scene setting.** The ten compiled baseline models use sliding friction 0.8, while the legacy Feedback hook sets hand-object contacts to 0.5 before solving. All other recorded contacts use 0.8. The old MPC cone is 0.5. A uses effective 0.8 everywhere and B–F use 0.6. The isolated override changes the sliding geom component and both hand-contact sliding components. Other friction components, contact dimensions, solver settings, collision decompositions, PD gains, 250 Hz physics, 50 Hz references and 10 Hz MPC remain unchanged. The adaptive load estimate still divides by 0.5 as in the original Group E formulation. Only the MPC cone changes between E and F.

The A to historical Position contrast changes squeeze and hand friction simultaneously. It cannot estimate a pure squeeze effect at 0.8. Historical Position to C changes hand friction from 0.5 to 0.6 and other contact friction from 0.8 to 0.6. Use B to C for squeeze alone, A to B for uniform physical friction and E to F for cone friction. C, D and E compare controller policies at the same physical setting and ratio.

Strict success uses the published `v5_clean` rules, including continuous 500-frame airborne Hold, 30 mm height above pre-lift, positive grip, no table contact, the native sampled gates, no carry grip loss, completed pipeline and no solver degradation. All attempts count for the main strict rate. The valid-only denominator is reported separately. Stable-window metrics additionally require the 1,250-frame lift, continuous grip and no loss of the airborne condition after first crossing. Motion is relative to the last pre-lift palm-object transform. Hand tracking RMS is measured against commands across the 22 finger joints. Slip recovery requires five consecutive retained 50 Hz observations of the same track at or below 5 mm/s within 0.5 s.

Read the `output` field of `run_report.json` to locate the current timestamped result directory. Open its standalone `dashboard.html` for interactive object and mass filters. The folder also contains the trial table, overall, mass, object and object-by-mass summaries, matched transitions, comparisons, failure records and ranked episode peak forces. `won` is failure to success from the first group to the second. Continuous paired differences use common stable windows. Force outliers exceed the within-group third quartile plus 1.5 interquartile ranges. They remain in the analysis. Joint diagnostics distinguish any measured exceedance, the recorder's 5-degree threshold and command excess. Solver means are weighted by call counts. Missing targets or calls remain empty. Per-case raw replay, contacts, events, diagnostics and controller inputs remain local at full resolution.

## Force-matched study

The opt-in [force-matched manifest](../config/benchmarks/force_matched.yaml) uses the historical B and C
case identities as P100 and P200. The permanent source of those cases is the original friction archive.
Use commit `29f50d4` and its original working paths to reproduce earlier fingerprints. Keep the original
archive read-only. Never run the default friction manifest into that archive from this branch.

Run the following commands from this checkout, using a free tmux session name for a new session.
If the session already exists, use a new window in that session. Check status before resuming.
The immutable matrix contains the 600 new cases. The verified alias table `reuse.json` supplies 400 more.
Worker count can change without changing fingerprints. Full-matrix runs preserve all six smoke cases.

```bash
m=config/benchmarks/force_matched.yaml
bash script/palm187.sh status --manifest "$m"
tmux new-session -d -s palm187-matched "bash script/palm187.sh resume --manifest $m"
tmux new-window -d -t palm187-matched -n replay "bash script/palm187.sh replay --manifest $m --port 8089"
```

The original shell launcher fixes the simulation environment. The benchmark can also use
`preflight`, `smoke` and `report` with the same manifest. Run one writer only. A report with solver
degradation exits 1 even when every case is present. Inspect `run_report.json` before interpreting it.
The benchmark checks against the approved D, E and F settings and the B plan, including exact gains,
control dictionaries, native settings, reset and initial-state hashes. The matched manifest is specific
to this experiment. For a different friction study use a separate manifest and output directory,
without `reuse`, and configure `physical_mu`, `torsion`, `mpc_mu` and `unified_mu` as applicable.
The approved uniform setting keeps the archived 0.02 torsion and 0.0001 rolling coefficients.
The opt-in feedback hook checks both sliding channels before each solve and bypasses the historical write.
The recorder checks every contact's five components. Position records keep their original IDs and settings.

The live adaptive pipeline runs through `mpc_episode.Episode`, `NativeAdaptive.memory` and
`dual_mpc.native_force.joint_solve`. A shared resolved controller parameter supplies both the load
denominator and the cone. Historical execution keeps 0.5 for the load denominator. The separate
per-contact legacy fallback in `load_feedback.py` is inactive on this native path. CoorGrasp retains
its own policy. Its configured final force is 19 N and the existing ramp can reach 19.2 N. Carry
holds the final finger command. The 1× reference retains the planner's wrist rotation, scaling translation
and joint displacement from Grasp. Neither optimizer clips finger motion to the nominal squeeze pose.
Existing joint, command velocity, wrist and contact constraints remain active.

### Offline analysis

Run after the complete report. No simulation, raw writes or hardware are involved.
The streaming extractor can also start while cases are being atomically published.
If a previous run was interrupted, resume the runner first and restart extraction after completion.

```bash
export PYTHONPATH=src:script:script/palm187 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
.conda/bin/python -B script/palm187/measure.py history
.conda/bin/python -B script/palm187/measure.py extract
.conda/bin/python -B script/palm187/comparison.py
```

Open `output/palm187_matched/analysis/report.html`. The 4 ms reduction uses positive normal
forces from the right-hand and object geom subtrees in either order. Targets are held from the
decision until the next decision or phase boundary. The initial recorded sample has no duration.
The last 25 Squeeze samples require a transition to Lift. The raw last Squeeze value is also
available on aborted attempts. Time-series sample counts change with actual exposure.
Matched rows in distributions require all five strict successes. Paired distributions use each pair's
own common successes with differences second minus first. Historical equivalents use all nine
groups and all 36 pairings. Each movement and force column carries its own denominator.
See the [paper](https://arxiv.org/pdf/2607.03557), [official scoring](https://github.com/ada-grasp-ctrl/ada-grasp-ctrl/blob/main/src/ada_grasp_ctrl/tasks/control_stat.py)
and [terminal sampling](https://github.com/ada-grasp-ctrl/ada-grasp-ctrl/blob/main/src/ada_grasp_ctrl/tasks/control_eval_func/base.py).
The official simulation lifts 200 mm over 2 s. Palm187 lifts 100 mm over 5 s and holds another 2 s.
Its strict filter differs from the official absolute vertical error below half the lift height.
