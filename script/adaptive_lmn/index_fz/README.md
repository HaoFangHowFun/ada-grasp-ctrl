# Index finger force diagnosis

These scripts read the 800 g L trials for c0263 and c0245. They use the original
batch's frozen tools, recorded decision matrices and native MuJoCo contacts.
The analysis window is [1.000, 3.000) seconds from the first Lift decision.
World +Z is upward. Forces refer to the hand acting on the cup.

Run from the repository root on the experiment workstation with the original
LMN batch available. The raw recordings and generated results remain local.

```bash
source_dir="$PWD/output/adaptive_mpc_lmn/20261221_172943"
dest="$(mktemp -d)"
cp script/adaptive_lmn/index_fz/*.py "$dest/"
.conda/bin/python "$dest/diagnose.py" --source "$source_dir" --out "$dest"
.conda/bin/python "$dest/offline.py"
.conda/bin/python "$dest/figures.py"
echo "$dest"
```

- `physics.csv` and `points.csv` separate normal and tangential contributions at 250 Hz.
- `comparison.csv` aligns each MPC prediction with measurements at 4 and 100 ms.
- `cost_slice.csv` evaluates the recorded objective along a fixed-command force
  interpolation. It does not estimate the cost of reoptimizing the entire hand.
- `inputs/` holds the reduced contact records and original decision matrices for
  the offline NumPy checks. Figure generation uses Matplotlib and a CJK font.
