# Second, separate set of checks of the uniqueness proof

Written without using the scripts in ../global. Needs numpy, scipy, sympy, mpmath, numba. Run from inside this folder.

| Script | What it tests | Result |
|---|---|---|
| `run_jets.py 30 16` | For 210 random spirals (7 families), finds every real spiral whose drawing agrees to 5th order at a point, then compares orders 6 to 11 | the true lift always found; no other lift survives (log: `run_jets_30_16.log`) |
| `near.py` (uses `refine.py`, `near.json`) | re-solves the closest impostors with 40 digits | all differ from the target drawing |
| `asym.py` | Lemma 1 and Lemma 2 on 5 spirals, both ends | agree, a+.a- to 6 decimals |
| `imaginary_axis.py` | Case C at real and imaginary arc length, 5 spirals | log coefficient +d^2/2L and -d^2/2L to about 3 decimals; tilt exp(-pi k^2/4L) < 1 at the real end and exp(+pi k^2/4L) > 1 at the imaginary end |
| `thm3.py` | gluing at degenerate points, symmetric fold, Lemma 3 series, exceptional family formula | agree with the paper |
| `short.py` | how long a different spiral can imitate a drawing | to 0.1 % of the length over 12 to 133 degrees of turning in the cases tested |
