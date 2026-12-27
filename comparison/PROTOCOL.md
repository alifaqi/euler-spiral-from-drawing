# Fresh evaluation, fixed before the run (2026-12-27)

The curves of seed 20270105 and those of `proportional.py` are now development data: some were examined while the solver was revised. The solver, the settings, the older methods and the rules below were frozen first; `FROZEN.txt` holds the checksums. The seed is the start of the SHA-256 of the two solver files, so the curves are reproducible. (Wording corrected after the run; it said that the seed could not be chosen, which a checksum does not prove.)

**Input.** 200 points at equal steps of projected length, computed on the exact curve, for exact and noisy drawings alike. The new solver uses all 200. Noise: independent, Gaussian, in each coordinate, in units of the drawing length. No curve is used in two sets or at two noise levels.

**Main sets** (`fresh_curves.py`). One spiral: 200 exact, 100 at 0.1 % noise, 60 each at 0.01, 0.3 and 1 %. 2-3 segments: 100 exact, 100 at 0.1 %. Helix: 60 exact, 40 each at 0.1, 0.3 and 1 %. Not a spiral: 40 exact. All methods run on all of them (the helix method on helices only).

**Harder sets**, 30 curves each, exact and at 0.1 %, new solver and no depth only: seen 1 to 10 degrees from the axis (torsion proportional to curvature); short arcs (turning 22 to 90 degrees); folds (seen along a tangent, or 1 degree beside one); drawings that cross themselves; torsion proportional to curvature; a sign change in only one of curvature and torsion.

**Ambiguous sets**, 20 curves each, exact and at 0.1 %: arcs, flat spirals, flat curves of two spirals, straight lines. The true curve is a random member of the family. Reported apart from everything else.

**Settings of the new solver.** Exact: tol 1e-7, max_segments 4. Noisy: tol 1e-5, noise "auto", max_segments 4. Not a spiral: tol 5e-4. Everything else default (192 starts, beam 8, at most 2 attempts, seed 0). Older methods: `settings.json`, tuned on seed 777; with noise they get the smoothed drawing.

**Reported.** The first returned curve is scored, also when the solver returns a family; the number of flagged drawings is given beside it. Median, 90th percentile, worst case, number above 1 % and 5 %, not converged, flagged ambiguous, missed and extra joints, pairs of points matched out of order, how often a coefficient exceeds 60. For predicted-error thresholds of 1, 2 and 5 %: the share of curves kept and the share of these with more than 5 % error. Nothing is left out or rerun with other settings. A crash or a missing result counts as a failure.

**Side checks**: prior widths halved and doubled; the 2023 method with discrete Frechet instead of equal-index distance; the older methods on the raw and the new solver on the smoothed noisy drawing.
