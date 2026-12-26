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
```

- `converged=False`: the drawing was not matched. Do not use the depth. Retry with another `seed` or a higher `restarts`.
- `expected_error`: predicted RMS 3D error / curve length. It is only meaningful if the true curve really is a piecewise Euler spiral.
- `ambiguous`: `''`, or `'line'`, `'arc'`, `'flat spiral'` when the drawing is one of these within its uncertainty. Then infinitely many spirals share it. For an arc or a flat spiral (one or more segments) the list holds equally probable members of that family: curvature sin(a)^2 K, torsion sin(a) cos(a) K, where K is the curvature of the drawing and a the angle between tangent and view direction. Do not use the depth without other information. A drawing merely close to these cases is not marked, but gets a large `expected_error`.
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

1. **Distance to the curve near sharp turns.** Where a spiral runs nearly along the view direction, its drawing turns back within one or two integration steps. The solver then measured the distance to the wrong branch, so even the true curve appeared not to fit. This caused both the extra segments and most false `converged=False`. Now every step that can contain the closest point is searched, and the foot point is found by safeguarded Newton iteration on a quintic interpolant.
2. **Acceptance level under noise.** It is three standard deviations above the noise level. The noise estimate uses a clipped RMS and also works for rounded coordinates.
3. **Sparse input.** Points were interpolated on the chords, off the curve, when there were 100 or fewer. Now the given points are used (below 15 points, chords are still used).
4. **Ambiguous drawings.** See `ambiguous` above.

Known limits: with noise, a few drawings of one spiral still get a second segment (4 of 60 at 1 % noise in the comparison), and `expected_error` is somewhat too small at noise of 0.3 % and more. Clean curves with several segments can still fail; `converged=False` marks them.
