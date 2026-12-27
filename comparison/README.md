# Comparison of the new solver with older methods

Test curves: seed 20270105. The older methods were not tuned on them. The solver was not tuned on them either, but it was revised once after six of the exact multi-segment curves (12, 36, 43, 47, 60, 94), on which the first version returned an extra segment, had been examined. Tuning curves: seed 777. All errors are RMS distances in % of the 3D curve length, up to the mirror image.
- **Position error**: as before; the depth offset is free.
- **Shape error**: what is left after the best 3D rotation, shift and mirror flip, no rescaling (checked against a brute-force optimiser).
- Errors near 0.0001 % are the resolution of the measurement, not of the solver.

`tables.txt` has every number, `results/*.csv` every curve.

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
Python 3 with numpy, scipy, matplotlib, and gcc. `sh run_new.sh`; `python3 compare.py 2023 results/old.csv <sets>`; `python3 compare.py free results/free.csv <sets>`; `python3 ablation.py`; then `report.py > tables.txt`. Run everything from inside this folder. The first run of the 2023 method builds its database of 1.4 million segments in the system's temporary folder. A set is written family:noise/count, for example sign:0.003/30.

## Main findings (medians, position error)
- **Exact drawings of spirals**: the new solver recovers all 200 single spirals and all 100 curves of 2-3 spirals (largest error 0.0004 %), always with the right number of segments. The tuned older methods stay around 9-11 %, about the same as a flat curve (11 %); the 2023 method as published (T = 0.2) is at 23-32 %. Without its segment-by-segment search the new solver misses by more than 1 % on 44 of the 100 curves of 2-3 spirals, and flags all 44 as not converged.
- **Noise, one spiral**: 0.43 % at 0.1 % noise, 1.0 % at 0.3 %, 3.2 % at 1 %. The tails are long: 9, 18 and 28 of 60 curves are more than 5 % off. At 1 % noise it beats the free-form method on 73 % of the curves.
- **Noise, 2-3 spirals**: 3.0 % already at 0.1 % noise, and 15 of 40 curves are more than 5 % off.
- **Helices**: level with the 2016 method on exact drawings and at 0.3 % noise; at 1 % noise the 2016 method is better on 68 % of curves (0.81 % against 1.3 %). The 2016 method misses by more than 5 % on 6 of 60 exact helices, the new one on none. Means for the 2016 method under noise are dominated by single runaway curves, so use medians.
- **Curves that are not spirals**: the new solver is WORSE (12 %) than a flat curve (9.7 %) and the 2023 method (9.6 %), and level with the free-form method (11 %). Its shape error is worse too (9.1 % against 6.8 % flat). It reports convergence on all 40 and predicts an error about 2.5 times too small.
- **Predicted error** (actual divided by predicted, median): about 0.6-1.1 for noisy spirals and helices, but in the worst tenth the actual error is 1.3-2 times the prediction or more. For exact drawings both numbers are far below 0.1 %, so the ratio has no meaning.
- **Hand-style strokes** (no 3D truth; new solver at tol 0.002): fit 0.06 % of length for the new solver with a median of 5 segments and no jumps at the joints; 0.40 % for 2023 coarse with 7 segments, 11 degree tangent jumps; 0.03 % for 2023 fine, with 79 pieces and 70 degree jumps; 0.08 % for free-form, which follows the drawing by construction.

## Other scripts
`sampling.py` (equal and random spacing of the input points), `known_count.py` (true number of segments given) and `proportional.py` (240 further exact curves with torsion proportional to curvature) write to `extra/`. `older_on_drawings.py ../hand-drawn/traced <out>` and `spring.py ../hand-drawn/spring/views <out>` run the older methods on the traced drawings and on the spring. `tune.py` and `tsum.py` made and summarised the tuning grids. `ablation.py` runs the new solver without its segment-by-segment search. `experiments.py` holds the generators of the test curves and the position error; its own command line is an earlier version of `compare.py`.
