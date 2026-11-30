# Three stationary camera defaults — 2026-11-29

Historical snapshot: the D405 entries were subsequently replaced by the operator-selected cube result in `../cube_d405_20261129/`. The D415 and table records here remain unchanged.

The operator explicitly selected the new D415, left D405, and diagnostic right D405 results as pipeline defaults after reviewing the right-camera limitation. The active master JSON stores optical-to-left-base matrices; the three matrix YAMLs here are readable exports of the same values. Robot base and hand-mount geometry is unchanged.

All three results remain pending independent validation. The right D405 has nearly single-axis fit poses and weakly constrained translation: coupled 10 cm shifts leave the training reprojection error almost unchanged. The existing exact-entry pending policy selects only these two D405 entries; no validation threshold or loader was weakened. See right_feasibility.json. The physically implausible earlier right result was not installed.

The original solver/config/manifest bytes are preserved here. Historical raw-input paths inside manifests refer to archived captures, not runtime source dependencies. Active provenance paths use the Ada data root. Previous intrinsics and geometry remain in previous_calibration.json.

The table was recaptured using this D415 transform and fitted on bare tabletop, excluding both stationary D405 bodies and cables. `table/table_plane.json` is the byte-preserved active plane (RMS 1.916 mm, inlier ratio 99.52%). Two independently captured regional fits are retained. Right-region extrapolation differs by up to 11.49 mm over the main support, above the unchanged 10 mm repeat threshold. The operator explicitly accepted this disclosed limitation and requested the table default. The plane remains `preview_unaccepted`; the separate 2026-11-29 operator-attestation record enables the existing policy without claiming independent world-reference validation.

Raw images, clouds, inlier indices, and original capture paths in the archived metadata remain under ignored `output/`. They are diagnostic archives, not files required by the runtime plane loader. The active table and its review are tracked here.

Rollback: stop any running extrinsics publisher, restore previous_calibration.json to ../dual_system_calibration.json and previous_multi_camera.yaml to ../../experiments/multi_camera.yaml, then restart consumers. Restore `table/previous_grasp_pipeline.yaml` and `table/previous_dual_grasp_pipeline.yaml` to the experiment-config directory when rolling back the table default.
