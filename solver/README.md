# euler3d

Recovers a piecewise 3D Euler spiral (curvature and torsion both linear in arc length, continuous at the joints) from a single orthographic 2D curve.

## Use

Needs Python 3 with numpy and scipy, and gcc with OpenMP. The C core compiles on first import (Linux; `-march=native`).

```python
import numpy as np
from euler3d import reconstruct

pts = np.loadtxt("curve.txt")                  # (n, 2) points, in order along the curve
sols = reconstruct(pts, tol=1e-7)              # exact synthetic input
sols = reconstruct(pts, tol=1e-7, noise="auto")# evenly spaced points, independent noise or rounded coordinates
sols = reconstruct(pts, tol=2e-3)              # sketch: accept a misfit of 0.2 % of the length

best = sols[0]
s, xyz, tangent, curv_tors = best.sample(1000)
best.converged, best.expected_error, best.probability, best.segments, best.ambiguous
best.out_of_order     # neighbouring input points matched in the wrong order (many when the noise exceeds the point spacing)
```

- `converged=False`: the drawing was not matched. Do not use the depth. Retry with another `seed` or a higher `restarts`.
- `expected_error`: predicted RMS 3D error / curve length. It is only meaningful if the true curve really is a piecewise Euler spiral.
- `ambiguous`: `''`, or `'line'`, `'arc'`, `'flat spiral'` when the drawing is one of these within its uncertainty. Then infinitely many spirals share it. For an arc or a flat spiral (one or more segments) the list holds examples from that family, spaced evenly in |cos(a)| (they show the range of solutions and are not equally probable answers): curvature sin(a)^2 K, torsion sin(a) cos(a) K, where K is the curvature of the drawing and a the angle between tangent and view direction. Do not use the depth without other information. A drawing merely close to these cases is not marked, but gets a large `expected_error`.
- The mirror image in z (`best.mirrored()`) always has the same projection. No method can tell them apart.

## Test

`python3 tests/test_fixes.py` takes a minute or two.

## How it works

1. Starting points come from 300,000 random spirals built in memory, matched up to in-plane rotation, translation and scale.
2. Levenberg-Marquardt minimises the distance from the input points to the projected curve.
3. For several segments: fit one spiral to a prefix of the drawing, find where it stops fitting (the joint), extend, repeat, from either end.
4. With noise, solutions with different shapes and segment counts are weighted by their Laplace evidence. The weights give `probability` and `expected_error`.

## Details worth knowing

Each of these cured a fault of an earlier version.

1. **Distance to the curve near sharp turns.** Where a spiral runs nearly along the view direction, its drawing turns back within one or two integration steps. The solver then measured the distance to the wrong branch, so even the true curve appeared not to fit. This caused both the extra segments and most false `converged=False`. Now all steps near the point at the same fraction of the projected length are searched on a quintic interpolant (see 6).
2. **Acceptance level under noise.** It is three standard deviations above the noise level. The noise estimate uses a clipped RMS and also works for rounded coordinates.
3. **Sparse input.** Points were interpolated on the chords, off the curve, when there were 100 or fewer. Now the given points are used (below 15 points, chords are still used).
4. **Ambiguous drawings.** See `ambiguous` above.
5. **Unfinished fits.** A fit goes on while another round of 60 steps still lowers the misfit by more than 1 %. Cutting it off made the solver reject correct spirals and add segments.
6. **Closest-point search.** Candidates are all local minima of the distance within 12 of 128 integration steps of the point at the same fraction of the projected length (the code comments call it the current match), and the window ends where the distance still decreases outwards. On each step they are the roots of a polynomial of degree 9, separated by the sign changes of its Bernstein coefficients (halving the interval where there is more than one) and then found by bracketed Newton steps. They are ranked by squared distance plus a penalty on the shift. A step is skipped only if a lower bound of that score excludes it. A closest point outside the window is not found.
7. **Penalty on extreme values.** Curvature and torsion above 60 radians for a curve of unit length cost extra. The penalty now has the sign of the value, so mirrored and reversed curves cost the same.
8. **Unneeded joints** are removed at the end if the shorter model still fits. `segments=` fixes the number of segments if it is known.

Known limits (rates from the fresh evaluation in `../comparison`):
- **Short arcs** can fail even without noise. On 5 of 30 exact arcs that turn by 22 to 90 degrees the result was more than 1 % off, all with `converged=True`.
- **Several segments with noise**: at 0.1 % noise the median error is 5.6 % of the length, the number of segments is wrong on 39 of 100 curves, and `expected_error` is no reliable warning (14 of 41 results below 5 % were more than 5 % off).
- **One spiral with noise** sometimes gets a second segment: 2 of 100 at 0.1 % noise, 1 of 60 at 0.3 %, 4 of 60 at 1 %.
- `converged=True` only means that the drawing is matched. Clearly different spirals can have drawings that agree to about 5e-8 of the length, so even at `tol=1e-7` a wrong one is possible. Use a smaller tolerance if the input is that accurate.
- If the original is not a piecewise Euler spiral, there is no warning.
