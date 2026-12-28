# ME231A mug placement, +10 degrees

This fixture replays one fixed right-hand grasp in single-hand MuJoCo simulation. It uses candidate
`right:right_full:c0263`, IK seed index 2, seed 4, the original placement schedule, 400 g at execution,
4 ms physics and 10 Hz MPC. No hardware, ROS workspace, training data or DexLearn checkpoint is required.

## Linux x86-64

```bash
git clone --recurse-submodules --branch me231a/mug-10deg-lite https://github.com/HaoFangHowFun/ada-grasp-ctrl.git
cd ada-grasp-ctrl
conda env create --prefix "$PWD/.conda" -f environment.yml
conda activate "$PWD/.conda"
python script/run_me231a_mug_regression.py --prepare-only
```

Run all four cases with `python script/run_me231a_mug_regression.py`. To run only one, add
`--case position`, `--case coorgrasp`, `--case b1_video` (1 s) or `--case b1_report` (2.5 s).
B1 uses 0.5 s alignment in both cases. Each invocation creates a new directory under
`output/me231a_mug/`. The runner records per-case exit codes, continues after a case fails and
returns nonzero if any case failed. Check each case's `case.json` and `execution_report.json`.
A successful preparation establishes input integrity only. In local tests at the baseline revision,
Position and B1 (2.5 s) reached `table_support_timeout` both with and without the original binary.

## Input integrity

The base revision is `363ff999e850bf4e6b9ad9128a865ec3d8bbcc71`. The runner checks the pinned
[manifest](manifest.json) and all listed files before creating the runtime copies. Paths in the
manifest are relative to the checkout. The optional `runtime` field is relative to the generated
inputs directory. The original paths and hashes identify historical records. In templates,
`@repo/` and `@run/` expand to the current checkout and the generated inputs directory.
The two files in `reviewed/` are the actual references of the +10 degree plan. They differ
from the endpoint and report next to the validator's original target in `source/`.

The original plan and source MJB hashes are retained as provenance. The validator recompiles
the scene from the URDF, the mug and robot meshes and the scene settings, then restores the
reviewed settled state. The source MJB embedded machine-specific paths and earlier arm gains.
The derived references bind the manifest and current inputs through the unchanged `verify_plan`.
The replay MJB is generated under the new output directory. Run preparation again after moving
a checkout. Do not use these templates with tools that directly load a historical source MJB.

## Sources and notices

- The fixed simulation inputs come from the ME231A mug experiment. Training, inference, machine
  and deployment paths have been removed or replaced. The runtime retains the plane normal and
  offset and uses the existing three-camera table record. The mug uses the
  [DGN 2k subset](../../assets/object/DGN_2k/ATTRIBUTION.md) already in this checkout.
- The [robot manifest](robot/manifest.json) records assembly revisions and mesh hashes.
  The simulation URDF contains the two-arm kinematic tree with local mesh paths and a fixed
  mounting configuration. Only the right hand executes this trial. The original Xacro sources,
  ROS packages, hardware setup and raw snapshot are excluded. The assembly package
  `dual_crx_control` had no declared package license at the recorded revision. No new license
  is asserted for the assembly.
- [FANUC CRX-5iA](https://github.com/FANUC-CORPORATION/fanuc_description) geometry uses the
  existing [Apache license](../../../assets/robot/crx5ia_sharpa_wave_left/licenses/fanuc_Apache-2.0.txt).
  [Mesh conversion](robot/mesh_conversion.json) records the DAE to STL conversion.
- [Sharpa Wave](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) geometry comes from revision
  `0d19cac602f46456b819e4b6a2c09a74982c9a3e` via the recorded dual_sharpa_wave_ros2 revision.
  See the [full license](robot/licenses/000_LICENSE), [Sharpa license](../../../assets/robot/crx5ia_sharpa_wave_left/licenses/sharpa_LICENSE.txt)
  and [notice](../../../assets/robot/crx5ia_sharpa_wave_left/licenses/sharpa_NOTICE.txt).

## Adaptive Placement (simulation only)

The pinned runtime index is now [manifest-main.json](manifest-main.json). The original
[manifest.json](manifest.json) remains unchanged. The scene builder added optional can
support geometry. This mug does not set `object.physics.table_support`. The new index
retains the historical scene-builder hash for the reviewed references and checks the
merged builder separately. The original four-case command still runs only those four.

```bash
python script/run_me231a_mug_regression.py --case adaptive_placement
# Use the fresh run directory printed above, including after a motion timeout.
run="output/me231a_mug/<run-id>/adaptive_placement"
python script/analyze_adaptive_placement.py "$run"
python script/replay_adaptive_placement.py "$run" --port 8091
```

WR-REF-NATIVE owns Grasp through Hold. Descent reuses the native Lift solve, measured
Lift-entry posture, load memory, whole-hand soft floor and friction cones. The first
reference is the applied Hold command. Over the original two-second tilt interval the
wrist joins the reviewed horizontal position and final orientation. Z descends at
20 mm/s up to the reviewed endpoint, then stays there for the remainder of the 5.5 s
clock. The controller subtracts the reference increment before evaluating contact
stiffness. Confirmed support hands off to the original B1 alignment and 1 s unloading.

`trace.csv` contains per-step force and contact readings and post-step FK. Pose drift
is relative to the last pre-Lift sample in the palm frame. The signed gap uses mug
collision mesh vertices projected on the table normal. A missing grip target before
MPC starts is recorded as NaN. `mpc_episode.json` gives each solve and its decision.
Inspect `execution_report.json` for the actual outcome and stages reached.

## Round 2: Slow Descent

```bash
python script/run_me231a_mug_regression.py --case slow_descent
run="output/me231a_mug/<run-id>/slow_descent"
python script/analyze_slow_descent.py "$run"
python script/replay_adaptive_placement.py "$run" --port 8091
```

This opt-in case uses Round 1 until the first endpoint sample, replacing its
remaining dwell with up to 15 mm at 5 mm/s in world −Z. The separate 4 s clock
allows 3 s of travel plus 1 s for interruptions and confirmation. At 250 Hz
a sample above 0.2 N freezes advancement of the extension and arm interpolation.
Eight consecutive loaded steps confirm support. A zero-time observation cannot
reset this counter. The existing 10 Hz solve continues with the same state.
Alignment freezes the applied wrist command, and the original B1 1 s unloading
ramp is followed by the existing gate before opening.

The new trace and milestones CSVs include world-frame forces (N), torques about
object COM (N m), table contact positions (m), and wrist rotation-vector X/Y
components relative to the frozen command (degrees). Forces describe the last
integration interval; positions and angles are sampled at its end. Ramp end and
the last sample before opening can differ. The two-second tilt observation
begins after opening completes. The runner retains the Round 1 entry
`--case adaptive_placement` and the original four-case default.
