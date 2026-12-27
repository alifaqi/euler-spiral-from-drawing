# Comparison of the new solver with older methods

## Fresh evaluation (the numbers in the paper)
`PROTOCOL.md` was fixed before the run, and `FROZEN.txt` holds the checksums of the solver, the older methods and the scripts as they were in commit b80264a (`git checkout b80264a`, then `sha256sum -c comparison/FROZEN.txt` from the repository root). Later, only the count of points matched in the wrong order was corrected in `euler3d.py`, which changes no fit, and the seed was written out in `fresh_curves.py`, so these two checksums no longer match. The seed was computed from the frozen solver files. `fresh_curves.py` makes the curves, `run_fresh.sh` runs everything, `fresh_summary.py` prints every number (`fresh/summary-all.txt`), and `fresh/*.csv` has every curve. All errors are RMS distances in % of the 3D curve length, up to the mirror image.
- **Position error**: the depth offset is free. **Shape error**: what is left after the best 3D rotation, shift and mirror flip, no rescaling. Errors near 0.0001 % are the resolution of the measurement.

Main findings (medians, position error):
- **Exact drawings**: all 200 single spirals, 100 curves of 2-3 segments and 60 helices are recovered (largest error 0.0005 %) with the right number of segments. Older methods on spirals 8.8-10.5 %, no depth 11 %. Without its segment-by-segment search the solver misses by more than 1 % on 45 of the 100 curves of 2-3 segments, and reports all 45 as not converged.
- **Short exact arcs**: 5 of 30 are more than 1 % off, the worst 10.7 %, all reported as converged. The wrong spirals match the drawing to 2e-10 to 5e-8 of its length, within the tolerance of 1e-7; the true ones fit to about 1e-13.
- **Noise, one spiral**: 0.22, 0.67 and 3.3 % at 0.1, 0.3 and 1 % noise.
- **Noise, 2-3 segments**: 5.6 % at 0.1 % noise, and 56 of 100 are more than 5 % off.
- **Helices**: better median than the 2016 method up to 0.3 % noise, worse at 1 %. The 2016 method has the lower 90th percentile at every noise level, but rare runaway fits (up to 867 %).
- **Curves that are not spirals**: 12.8 %, worse than no depth (8.4 %) and than the tuned older methods. The solver has no test for this.
- **Predicted error**: at 0.1 % noise, 1 of 86 single spirals with a prediction below 5 % is more than 5 % off, but 14 of 41 curves of 2-3 segments.

The set called `fold` in the protocol and the files is seen along a tangent (up to about 1e-7 radians) or 1 degree beside it. Its drawings have cusps or nearly so, not folds in the sense of the paper, so the paper calls it "near cusp". Drawings that fold back and retrace themselves were not tested.

Side checks: `side.py` (widths of the priors and of the shift penalty, Fréchet distance in the 2023 method), `raw.csv` in `fresh/` (older methods on raw input), `diag.py` (the version before and the frozen solver on old and new curves). `ablation.py` and `known_count.py` use the fresh curves and write to `extra/`.

`recount.py` and `recount_summary.py` (results in `recount/`) rerun the noisy sets. They give the corrected count of points matched in the wrong order (the column `out_of_order` in `fresh/` holds the old count), the errors of the joint positions, and the test of smoothing in the paper, where only the points fitted by the second stage are smoothed. `smooth.csv` in `fresh/` is an earlier version of that test, in which the noise setting and the acceptance level changed as well.

## Development data
Seed 20270105, `compare.py`, `results/`, `report.py`, `tables.txt`. The solver was revised after some of these curves had been examined, so they are no fair test of it. `results/new_*.csv` are from the version before the last one (commit f0fdaea), except `new_hand.csv` (strokes without 3D truth), which is from the frozen solver. `sampling.py` (random spacing; tolerance of the noisy runs) and `proportional.py` (240 curves with torsion proportional to curvature) also use development curves, with the frozen solver. Tuning curves of the older methods: seed 777.

## Methods
| Name in the tables | What it is |
|---|---|
| new | the solver in `../solver` |
| flat | the drawing with no depth |
| 2023 published T | our reimplementation, T = 0.2 as printed |
| 2023 coarse | T = 0.05, joining loss computed with the drawing scaled to length 1000. A few long pieces |
| 2023 fine | T = 0.018, length 100. Lowest position error on clean tuning curves, but every piece is cut to the minimum length (79 pieces) and the joints have large corners, so in practice it is a wavy, almost flat curve |
| thesis free-form | our reimplementation of thesis section 4.3 |
| 2016 helix (refined) | our reimplementation of Cordier, Melkemi and Seo 2016, one helix only. "Refined" adds the nonlinear fit the paper uses in its section 7.3 |

All older methods are reimplementations. None of them is the original program. "2023 coarse" gives curvature and torsion differences (median 0.32 and 0.62) in the range of Table 1 of the 2023 paper (0.09-0.43 and 0.23-1.11); its 2D distance is about twice the paper's median (0.27 against 0.12), and the paper's six curves are selected examples, so this is a plausibility check only.

## Choices the sources leave open
- **2023**: see the header of `baseline2023.py`. New here: pieces are scaled and turned so their ends meet on the drawing's split points, and the unit of length in the loss is tuned, because curvature (1/length) and unit vectors are added with weight 1 and the unit is not stated. It matters.
- **Free-form**: radius bounds are user inputs in the thesis. Tuned: 0.02-0.15 of the drawing length (0.01-0.1 with noise), delta 0.99 with lengths in units of the drawing length, 50 points, log-spaced radii. Giving it bounds from the TRUE curvature did not help on the tuning curves. With bounds suited to the thesis's own helix it gives 1-4 % position error there, so the reimplementation behaves as the thesis describes. Other choices: header of `freeform_thesis.py`.
- **2016 helix**: header of `helix2016.py`.
- With noise, the older methods get a smoothed drawing (for the helix method, tuning showed that this helps). The new solver gets the raw drawing and estimates the noise itself.

Tuning grids and all their results are in `tuning/`. The new solver was not tuned here.

## Rerun
Python 3 with numpy, scipy, matplotlib, and gcc. Run everything from inside this folder: `sh run_fresh.sh`, `python3 side.py priors`, `python3 side.py frechet`, `python3 ablation.py`, `python3 known_count.py`, `python3 sampling.py`, `python3 proportional.py`. The first run of the 2023 method builds its database of 1.4 million segments in the system's temporary folder. A set is written family:noise/count, for example one:0.003/60.

`older_on_drawings.py ../hand-drawn/traced <out>` and `spring.py ../hand-drawn/spring/views <out>` run the older methods on the traced drawings and on the spring. `tune.py` and `tsum.py` made and summarised the tuning grids. `experiments.py` holds the generators of the development curves and the position error; its own command line is an earlier version of `compare.py`.
