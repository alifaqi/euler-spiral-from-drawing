# Checks for the global uniqueness proof

None of these scripts is part of the proof. Each tests a claim used in it with code that does not use the proof's formulas. Needs numpy, scipy, sympy and gcc with OpenMP.

| Script | Tests | Result (2026-12-26) |
|---|---|---|
| `symbolic_checks.py` | helix identity; fold lemma (r^3 and r^5 coefficients) | identity holds; r^5 obstruction is -kappa1*tau1/360 |
| `asymptotics.py` | drift, coil size and the angle between the two end axes on 8 integrated spirals | end-axis angle matches 2exp(-pi d^2/2L)-1 to 6 decimals |
| `recover_from_drawing.py TYPE SEED LENGTH` | recovers slope of the axis, growth rate and shape from the 2D path alone (types G, P, Q) | within 1 to 2 % at length 90, signed axis slope to 1e-4 |
| `folding_case.py` | the case where the drawing retraces itself; continuation to imaginary arc length | log coefficients +0.360 and -0.352, predicted +0.368 and -0.368 |
| `tilt_both_ends.py` | Case C: tilt measured at the real and at the imaginary end, 3 spirals | below 1 and above 1, within 0.0002 of exp(-/+ pi k^2/4L) |
| `count_solutions.py P N FAMILY` | exhaustive count of all solutions over a finite field, K to K^(8), families 0 to 8 | exactly the 8 trivial symmetries in families 0 to 6; many solutions in 7 and 8 (view along the axis) |

`count_solutions.py` was run with P=103, N=40 for all families and P=127, N=30 for families 0 to 6.

`check_fold_coefficient.py` and `check_tilt_formula.py` are two later, separate checks of the r^5 coefficient in Lemma 3 and of the tilt formula in Proposition 5.
