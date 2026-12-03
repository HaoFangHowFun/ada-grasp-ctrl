# Simulation visualization restoration

Implemented against `da28f8d09acdc3f8bcb4a788c7a041de6db53b49`. Final changes are limited to simulation rendering.
The two existing untracked task notes remain untouched. No canonical asset, planning/control/physics code,
dependency, hardware rendering, CLI flag, or recording mode changed.

The additional wrist-speed experiment was reverted at the user's request after a previously successful
MPC OFF case dropped the object during faster Reorient (35.56 → 17.83 s). All five timing implementation
files were restored byte-for-byte to HEAD, and the experiment-only timing tests were removed. Both arms
retain the original 0.15 rad/s nominal joint-speed policy. Experimental evidence remains under
`output/simulation/wrist_timing_validation_20261202/`; it does not describe the final production policy.

## Rendering decisions

- `pipeline/simulation_visuals.py` restores the retained material parts from
  `assets/robot/crx5ia_sharpa_wave_left/model.urdf` and `visual_materials/`. The actual displayed snapshot had
  one uniform `[0.5, 0.5, 0.5, 1]` visual per CRX link on both arms. Both sides' visual origins and scales were
  inspected against the retained parts; they agree at this snapshot. The implementation still reads each
  side's own visual transform and attaches to its current MuJoCo body pose. White, green, red, gray, black,
  and original component details are retained. Material parts are combined into one vertex-colored mesh per
  link (14 meshes total), loaded once. Only the 14 replaced visual geoms in `SceneBuilder.display.model`
  become invisible; collision geoms, hands, table, canonical model and physics models are unchanged.
- `pipeline/simulation_ui.py` creates those visual meshes before `ViserMujocoScene` and updates only their
  link poses at initial display, preview/live rendering, and Reset.
- `contact/simulation_forces.py` formats the existing `SimulationForceSnapshot.totals` in a light HUD.
  Headline is left plus right normal loads; an unavailable side withholds the combined value. Genuine zeros,
  both hands, separate table loads, timestamp, errors, MPC ON/OFF and enabled target remain visible.
  All displayed forces use two decimals. Force sampling, categories, arrow behavior and generation/error
  lifecycle are untouched. `contact/force_hud.py` and hardware output are unchanged.
- `placement/target_ui.py` selects the new target renderer only when the existing captured state explicitly
  says `environment=simulation`. Hardware uses the original point-cloud call unchanged.
- `placement/target_visual.py` retains `/placement_target` and its points/visible/remove interface.
  Installed **Viser 1.0.27** has no alpha parameter on `add_point_cloud`; `add_batched_meshes_simple` does.
  The final representation is one instanced **3 mm octahedral marker per original point**, RGB `(70,160,245)`,
  opacity **0.25**, float32 centers, LOD off, no cast/received shadows. Every original point is retained.
  Eight triangles per marker avoid the much larger cost of the initially evaluated 80-face spheres.
  The geometry is created once; target movement sends instance positions, never rebuilt meshes per frame.
  This intentionally changes the rasterized point shape to a tiny solid marker to obtain true alpha with
  the installed API. No RGB fading, subsampling, disappearance-on-place, site-packages patch or upgrade is used.

## Browser evidence

Fresh artifacts: `output/simulation/visualization_validation_20261202/`.

`before_overview.png` / `after_overview.png`, `before_target_overlap.png` / `after_target_overlap.png`,
`before_target_alone.png` / `after_target_alone.png`, and `after_mpc_on.png` were rendered by installed Chrome
against Viser. They use identical recorded placement state (78.36 s), camera and original 8,192-point target.
The comparison harness uses production display/overlay/target components; it does not run a new physical
experiment. The real 8089 application lifecycle is covered separately by the existing WebSocket tests.

A separate browser pixel probe uses the actual target class with one marker and an opaque green object.
For both background-only and overlapping-object views, screenshots compare alpha 0, 0.25 and 1 without
changing point color. `alpha_pixel_verification.json` records the inferred displayed blend fraction:
**0.2547** over white (8-bit rounding) and **0.2500** over the opaque green object. Moving the marker behind
that object produces pixels exactly equal to the object-only control. This verifies rendered transparency
and depth occlusion, rather than only checking a Python constant.

The screenshot browser uses SwiftShader software WebGL. Final frame-cadence samples average **500.0 ms before / 519.0 ms after** (11 / 7 observed frames), recorded in
`browser_performance_final.json`. This small software-only sample shows a roughly 4% difference after reducing
marker triangles and arm draw calls; it is not a GPU benchmark or a guarantee across machines. GPU performance
and long-duration recording performance were not measured.
Intermediate sphere/per-material measurements are superseded by the final eight-face/one-mesh-per-link
implementation. No screenshots or actual GPU runs are inferred from unit tests.

## Regression results

- Initial focused coverage: 24 tests passed.
- Final focused UI/HUD/target suite: **30 tests passed** (111.548 s), including the real single/bimanual
  placement review, target movement, stale result, execution and reset lifecycle.
- After final per-link material batching: **3 tests passed** (21.029 s), including real Execute/Hold/Reset.
- Final unit run: **24 tests passed** (1.253 s). It covers both missing-side combinations, both missing, zero/single/both-hand loads, MPC state,
  escaped errors, hardware force behavior, colors, current link transforms at initial and multiple nonzero
  configurations, no per-frame mesh loads, exact target point count/size, movement and removal.
- Full discovery after fixture path isolation: **991 tests, 898 passed, 90 skipped, 3 failures**, 279.313 s.
  Two failures are the previously reproduced hardware-selection baseline failures:
  `test_hardware_placement_integration...test_one_viewer_target_planning_packet_preview_and_readonly_execution_gate`
  and `test_nominal_hardware_placement...test_real_calibrated_model_selection_and_complete_plan_without_physics`.
  The third run had loaded an interim HUD reset assertion before its correction. The final existing browser
  test now passes and still verifies clearing on Reset. Its old fingertip text and arrow-toggle expectation
  were updated to the requested whole-hand HUD and existing behavior (arrows can be disabled while measured
  totals stay visible). No production toggle/reset behavior changed. A full-suite green result is not claimed.
- Ruff lint, changed-file formatting, compileall, and diff whitespace checks pass.

The first full run also exposed runtime-root state leaking into the new asset-backed test from earlier
suite members. Its fixture now explicitly isolates/restores roots; the subsequent full run has no errors.
Existing Viser tests may log pending async-task cleanup warnings. These were not suppressed.

## Nominal physical replays

Both fresh replays report `completed`, `pipeline_completed=true`, and return within the existing arm
arrival tolerance. See `single/`, `bimanual/` and `replay_summary.json` under the evidence root.

- Single-arm MPC OFF: its entire `physics.jsonl` is byte-identical to the retained nominal fixture.
- Bimanual MPC OFF: the first 2,151 physics rows are byte-identical to the successful prior replay. The first
  difference is within Retreat at 86.60 s. RRT uses the same 42 iterations / 31 original waypoints, while
  the existing wall-clock shortcut budget retains more waypoints under concurrent validation load. This
  replay completes with a different valid return trajectory; exact full-run reproducibility is not claimed.
  No planner code or time budget changed. This is distinct from visual geometry validation.
- MPC ON formatting and existing UI compatibility were tested; no new MPC ON physical replay is claimed.

No release golden or tolerance was changed. A quick classification gate was not used to judge a rendering-only
change; the representative MuJoCo replays and existing real-UI tests exercise the affected integration.

## Commands and retained logs

All Python runs use the maintained Python 3.10 environment and initialize torch before Pinocchio.

```bash
export PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.conda/bin/python -c 'import torch; import unittest; unittest.main(module=None, argv=["unittest", "test_simulation_forces", "test_simulation_visuals", "test_fingertip_forces", "test_dual_mujoco_web.SimulationWebTests.test_preview_execute_hold_reset_same_server_and_passive_editor", "test_placement_aware_web", "-v"])'
.conda/bin/python -c 'import torch; import unittest; unittest.main(module=None, argv=["unittest", "discover", "-s", "tests", "-v"])'
.conda/bin/python script/validate_release_aware_simulation.py \
  output/simulation/squeeze_cases_20261202_003635/attempt_0007/placement/target_0010 \
  output/simulation/visualization_validation_20261202/bimanual \
  --use-plan output/simulation/paired_rrt_retreat_20261202/off/simulation_plan.json
.conda/bin/python script/validate_release_aware_simulation.py \
  output/simulation/transition_placement_20261130_right_on_v1/session/attempt_0001/placement/target_0002 \
  output/simulation/visualization_validation_20261202/single \
  --use-plan output/simulation/mpc_stability_20261201_agent/baseline_nominal_parity/simulation_plan.json
.conda/bin/python -m compileall -q src tests
ruff check src tests script
ruff format --check src/ada_grasp_ctrl/contact/simulation_forces.py src/ada_grasp_ctrl/pipeline/simulation_ui.py src/ada_grasp_ctrl/pipeline/simulation_visuals.py src/ada_grasp_ctrl/placement/target_ui.py src/ada_grasp_ctrl/placement/target_visual.py tests/test_simulation_forces.py tests/test_simulation_visuals.py tests/test_dual_mujoco_web.py
git diff --check
```

Detailed logs and temporary browser harnesses are retained in the evidence root's `checks/`. Output directories
must be fresh when rerunning the commands. The existing 8089 application launch command and MPC checkbox
remain unchanged.
