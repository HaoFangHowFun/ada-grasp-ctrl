# Operator-selected stationary D405 cube calibration

The operator reviewed two cube poses and a third capture after moving the cube approximately 118 mm, then requested installing the same candidate as the active D405 extrinsics. The master now uses these two matrices. D415, robot bases, hand mounts, table geometry and other legacy fields are unchanged. The master bundle ID is retained for this stationary-camera-only extension; its SHA256 and each stationary-camera entry digest identify this revision.

The method uses explicit manual RGB corner correspondences and robust depth-plane samples on a colored cube. The operator confirmed white/yellow and red/orange as opposite faces and supplied an approximate 60 mm edge. Edge lengths were estimated from RGB-D, approximately 54.3–56.4 mm, rather than treating 60 mm as an exact dimension. Each camera's cube pose is solved independently. The stationary transform is derived relative to the existing D415 matrix. No ICP or arbitrary translation was used.

Only `capture_02` determines the installed matrices. `capture_01` and `capture_03` are checks, not extra fitting samples. The new-position check used the same frozen candidate without adjusting any camera parameters:

| Camera | Original center disagreement | Installed center disagreement | Remaining rotation disagreement |
| --- | ---: | ---: | ---: |
| Left D405 | 13.52 mm | 3.58 mm | 2.18 degrees |
| Right D405 | 69.65 mm | 3.31 mm | 0.71 degrees |

These are cube-pose consistency measurements relative to D415, not certified extrinsic accuracy. Approximate corner annotations, limited pose coverage, cube-model uncertainty and the independently unverified D415/table remain limitations. The installed entries truthfully retain `pending_independent_validation`, one fitting observation, two check observations, and `independent_validation_passed: false`.

## Runtime provenance

The existing exact-entry `accepted_pending_calibrations` policy selects these entries. A method-specific cube branch checks the operator selection, source-file hashes, disjoint fit/check IDs, actual counts, object-solver convergence, unchanged D415 reference, explicit transform convention and exact matrix derivation. The old static-board path still requires at least three fitting observations. No general validation threshold or controller check was removed.

Small source artifacts are preserved in this directory, so runtime loading does not depend on ignored `output/` captures. Raw RGB-D captures remain in `output/cube_alignment_20261129_171950/`; `capture_manifest.json` records their locations and hashes. `candidate_extrinsics.json` is the byte-preserved pre-install result. `new_position_validation.json` adds an explicit observation ID and the original report identity. Archived `.py.txt` files preserve the exact experimental implementations as evidence, not new importable runtime modules.

`previous_calibration.json` and `previous_multi_camera.yaml` are byte-preserved backups. Because only stationary-camera entries changed, the existing verified predecessor mechanism recognizes the previous master SHA256 for D415/table use. Table bytes, table acceptance and old run snapshots were not rewritten.

## Operation and rollback

Use `ada_grasp_ctrl.pipeline.dual_runner --multi-camera` with the active master, not a historical ego-only config that pins an old calibration copy. Local ready-to-run scripts using the existing new table are documented in `output/cube_alignment_20261129_171950/RUN_THREE_CAMERA.md`. Each pipeline invocation freezes the current calibration for its own run.

To roll back, stop consumers or stationary extrinsics publishers using the current master, restore `previous_calibration.json` to `../dual_system_calibration.json` and `previous_multi_camera.yaml` to `../../experiments/multi_camera.yaml`, then restart consumers. Leave D415/table files unchanged. This calibration selection does not initiate robot motion.
