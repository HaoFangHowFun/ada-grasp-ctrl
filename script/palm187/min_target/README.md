# Palm187 minimum tested setting vs Adaptive A

Run from the palm187_overgrip worktree at 7c90aba with the original sibling archives. Only the new experiment directory and output/palm187_min_target_01 belong to this study. The launcher uses the archived Python 3.10 environment and headless MuJoCo. No changes to installed controllers are required.

## Reproduction and resume

The input freeze uses the original rank order before inspecting outcomes. The preparation script authenticates the archived inputs, resets and raw A recordings. For 200 g the earlier review tool settles the object, then the same Palm187 trial scene restores it. The discarded attempt using the new palm during settling is preserved under invalid_palm_settle. It failed the selector pose check before the first simulation trial. The 25 conditions never changed.

```bash
bash script/decay.sh min_target/freeze
bash script/decay.sh min_target/prepare
tmux new-session -d -s cgmin187_01 'bash script/decay.sh min_target/batch >>output/palm187_min_target_01/logs/run.log 2>&1; echo $? >>output/palm187_min_target_01/logs/exit.log'
```

Resume using only the tmux command once inputs.json exists. The lock prevents concurrent runs. The same matrix and validated atomic case directories are reused. Configuration or source drift invalidates fingerprints. A separate new experiment must use a distinct empty root. The solver policy returns 1 for the completed matrix with degraded trials. Check run_report.json, failures.jsonl and the log before analyzing. In this run, execution_errors.jsonl contains only the initial failed preflight attempt. smoke_matrix.json identifies all four pilot conditions. smoke.json includes an extra archived A audit from the pilot debugging stage.

```bash
bash script/decay.sh min_target/analyze
bash script/decay.sh min_target/plots
bash script/decay.sh min_target/verify
```

## Interpretation

CG and A share the physical model, pregrasp state and six-axis reference waypoints. CG reads only the arm part of A's reanchored reference. The controllers' actual actions need not be equal. The native CG policy uses a 0.2 N contact-establishment floor, a stage-2 reference ceiling of T + 0.2 N and a completion test of observed force strictly greater than T after 16 reference steps. No new force gate is applied. The 3x clock scales its increment by the remaining nominal reference fraction. The original wait allowance is 44 steps. At Lift, CG holds its last actuator command for the fingers. Measured grip can change.

The two Box trials at 1 N are minima by configuration only. Stage 1 was still active and the last inequality bound exceeded the setting substantially. Always show the last demand, gate measurement and stage. stage2_setting_sensitivity.csv reselects the lowest tested strict success ending in stage 2. omit_stage1_sensitivity.csv drops those two pairs without reselection. Neither changes the primary definition.

trials.csv contains all attempts, including solver degradations. lift_only means Lift passed but the trial did not meet the complete strict criterion. Inspect hold_ok separately to separate physical retention from solver rejection. Off is the first of 25 consecutive 4 ms samples with no object-table contact during carry. Each strategy uses its own event. Lift and Hold require complete stages and use the last 125 samples. Full is the complete Lift. A uses a held command over the following samples. Force is independently reconstructed from positive normal forces. An empty field is unavailable. The minimum is selected within the tested set, with no claim of monotonicity, equivalence or a single fixed-policy rate. search.py specifies the integer schedule, including upper exploration after a completely unsuccessful grid. The verified run needed only one fine wave. A is labeled C in the original closing-speed archive and identified by baseline_3x.

The original execution source is pinned by source.json, including experiment.py which re-exports runner.digest for batch.py. Output tables and figures are independently checked by verify.py. See report.md for the Chinese report and audit.sha256 for artifact hashes.
