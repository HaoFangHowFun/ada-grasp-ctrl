# Palm187 switch ablation

Use the experiment/palm187-rotation-ablation checkout beside the original worktrees. Original preparation and physics modules are imported from the archived Palm187 setup. No installation or shared controller edits are required. Keep the original 200 g states, matrix, approved plans, scene models and source trees available.

Run these from the worktree root with the original archived 3.10 environment.

```bash
bash script/decay.sh ablation/run
bash script/decay.sh ablation/analyze
bash script/decay.sh ablation/verify
bash script/decay.sh ablation/figures
```

The run root is output/rotation_ablation_01. The exact simulation runner used for the first batch is preserved at source/run.py in that directory. The formatted entry point dispatches to the hash-checked pinned file when resuming the original study. The batch uses the existing atomic publisher and a file lock. Completed cases are checked before dispatch. A is compared with all original raw traces before the six branch pilots. The two pre-switch failures are retained in outcomes.csv using source A. The reported branch counts are 25 A, 23 B and 23 C. The 75 matrix entries enumerate candidates before switch eligibility.

The after-step observer latches once, on the 25th consecutive sample without table contact. It writes the full integration state plus controller history, signals and interpolation metadata. The switch file is an audit record. Branches replay the deterministic prefix from the same input reset. For B only the finger actuator commands are held. B predictions are diagnostics. For C the existing decision updates consume slip events and keep load memory active, with the compensation value restored before computing the target. Both branches apply A's recorded arm commands over the overlapping portion, retaining the original arm plan and returning to native arm control if the A recording ends early.

The reductions use the prior rotation study's contact decomposition, with an independent Euler check. Analysis scripts regenerate derived files in analysis. Keep the published snapshot if a new study is needed. Verify checks the identical prefixes, physical controls, held fingers versus actual motion, no-addition controls, angle windows and normal force totals. Use the common flag for the primary 20-condition paired set. Read analysis/report.md for the full interpretation.
