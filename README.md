# Uniqueness and reconstruction of 3D Euler spirals from a single orthographic projection

Code and data for the paper "Uniqueness and reconstruction of 3D Euler spirals from a single orthographic projection" by Ali Fakih.

A 3D Euler spiral is a space curve whose curvature and torsion are linear in arc length. The paper proves that one exact orthographic drawing fixes such a curve up to its mirror image in depth, except when the drawing is a straight line, a circular arc or a planar Euler spiral. The solver here recovers the curve, in one or several segments, from the drawing.

## Contents

| Folder | Content |
|---|---|
| `solver/` | the reconstruction method, with a short manual and a test |
| `comparison/` | synthetic test curves, reimplementations of three earlier methods, tuning, and the result for every curve |
| `hand-drawn/` | five traced hand drawings, synthetic curves with the same wobble, and a scanned pen spring |
| `theory-checks/` | numerical and symbolic checks of the theorems. They are not part of the proofs |
| `figures-and-tables/` | makes the figures and the result tables of the paper from the stored results |

## Quick start

Linux, Python 3 and gcc with OpenMP.

```
pip install -r requirements.txt
cd solver && python3 tests/test_fixes.py
```

```python
import numpy as np
from euler3d import reconstruct
best = reconstruct(np.loadtxt("../hand-drawn/traced/loops_row.txt"), tol=0.005)[0]
s, xyz, tangent, curvature_torsion = best.sample(1000)
```

## Where the numbers of the paper come from

| In the paper | Script | Data |
|---|---|---|
| All result tables | `figures-and-tables/tables.py` | `comparison/fresh/` |
| Figures | `figures-and-tables/figures.py <out folder>` | stored results |
| Text on the synthetic tests | `comparison/fresh_summary.py` | `comparison/fresh/summary-all.txt` |
| Without the segment search, known number of segments, sampling, numerical tolerance | `comparison/ablation.py`, `known_count.py`, `sampling.py`, `proportional.py` | `comparison/extra/` |
| Prior widths, Fréchet distance; old against new curves | `comparison/side.py`, `diag.py` | `comparison/fresh/` |
| Hand drawings and spring | `figures-and-tables/hn.py`, `hand-drawn/code/measure.py` | `hand-drawn/results/` |
| Numerical checks (a) | `theory-checks/global/asymptotics.py`, `theory-checks/after-review/far_error_orders.py` | `theory-checks/after-review/second-round/lz8.log` |
| Numerical checks (b) | `theory-checks/global/symbolic_checks.py`, `theory-checks/after-review/symbolic.py` | |
| Numerical checks (c) | `theory-checks/global/count_solutions.py` | |
| Numerical checks (d) | `theory-checks/referee/run_jets.py`, `near.py` | `theory-checks/referee/run_jets_30_16.log` |
| Corollaries 1 and 2, and the example without a uniform error bound | `theory-checks/publication-review/checks.py` | |
| Lemma 6, Corollary 3 | `theory-checks/second-review/` | |
| Short arcs that are nearly ambiguous | `theory-checks/referee/short.py` | |

Run each script from inside its own folder.

## Read before use

- A good fit to the drawing is no evidence that the depth is right. If the original curve is not a piecewise Euler spiral, the solver gives no warning.
- A small tolerance is not the same as an exact drawing. Two different spirals can have drawings that agree to about 5e-8 of the length. On 240 exact development curves (`comparison/proportional.py`), one result was 0.31 % off without a warning. On short exact arcs, 5 of 30 results were more than 1 % off.
- With noise or short curves the depth is uncertain, and the predicted error can be too small. For two or three segments it is no reliable warning.
- Reruns on another machine can differ slightly from the stored results. For hand-like input the result can also depend strongly on the tolerance: in one synthetic example (`loopy`, curve 12) the error is 4.9 % at a tolerance of 0.5 % and 0.9 % at 1 %.
- The earlier methods are reimplementations, tuned on separate curves. They are not the original programs.

## Versions

The solver was revised on 27 December 2026: fits are no longer cut off early, the closest-point search was corrected, and unneeded joints are removed. The first version is commit e81c475. After a second review the closest-point search was made exhaustive within its window, the penalty on extreme values and the evidence were corrected (commit f0fdaea is the version before). This last version was frozen and tested on new curves: see `comparison/PROTOCOL.md`.

## Origin

The code was written and the experiments were run with Claude (Anthropic) under the author's direction, as declared in the paper. The pen spring data are derived from Juurakko, Purisha and Sarkka (2019), "CT Data of a Pen-Spring", https://doi.org/10.5281/zenodo.3266936, CC BY 4.0.

## Licence

Code: MIT (`LICENSE`). Data: CC BY 4.0 (`LICENSE-DATA.md`). Please cite the paper if you use them.
