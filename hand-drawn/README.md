# Hand drawings and pen spring

## Hand drawings
- `traced/`: ordered centrelines of five drawings by the author, y up. The order through crossings was set by waypoints read off the image by eye (`code/trace.py`). `trace-check.png` shows the traces on the scans. The scanned images themselves are not included, so `trace.py` and `look.py` are here as documentation.
- `new-solver/`: reconstructions by the new solver (tolerance 0.5 % of the length). `other-methods/`: the older methods, see the README there.
- `results/r_<drawing>_<tolerance>.json`: solutions of the new solver. `results/strokes.txt`: misfit, segments, change of the 3D result with the tolerance, size of the wobble. No true 3D shape exists for these drawings.

## Synthetic curves with the wobble of the drawings
Computer-generated spirals of known shape, plus the deviation measured on the five drawings (0.18-0.34 % RMS of the length). The deviation is stored in `wobble/`. It was measured with the first version of the solver and kept, so that all methods and versions get the same input. They are NOT hand-drawn.
- `synth`: 24 curves of 0.25-1.5 turns. `loopy`: 18 single spirals of 2.5-5 turns.
- `results/synth_*.csv`, `loopy_*.csv`: new solver; columns are explained in the scripts. `tuned_*.csv`: older methods with the settings of `../comparison` (columns: set, curve, method, 3D error, misfit). `noiseset_*.csv`: helix and free-form methods with their settings for noisy input; the conclusions are the same.
- 3D error = RMS distance in % of the 3D length, up to the mirror image, depth centred. `results/synthetic-summary.txt`: percentiles (0, 25, 50, 75, 100).

## Pen spring
Data: Juurakko, Purisha, Sarkka 2019, "CT Data of a Pen-Spring", doi 10.5281/zenodo.3266936, CC BY 4.0. Cite it if you use these files. `results/pen.npz` and everything in `spring/` are derived from it.
- `code/pen.py` reconstructs the slices from the original data (`pen.npz`). `spring/slice_centres_mm.txt`: centre of the wire in 33 slices, 0.25 mm apart. `spring/centreline_mm.txt`: cubic spline through them (8 mm high, 3 turns). `spring/views/`: 24 random orthographic views; x y = drawing, z = true depth. The views are computed, not photographed.
- The scale within the slices is not part of the data. It comes from the stated 4 mm diameter and 0.5 mm wire (centreline 3.5 mm). `spring_4.0_*` repeats the test with 4.0 mm.
- `springwob_*`: the same views with the wobble of the looped drawings added.

## Rerun
From `code/`: `run1.py <drawing> <tolerance> <most segments>`, `measure.py`, `synth.py <0|1|2>`, `loopy.py <0|1|2>`, `spring.py <0|1|2> 3.5 [wobble]`, `rounding.py` (tiny changes of the input), `tuned.py <0-3>`, `noiseset.py <0|1|2>`, `sumt.py`. They overwrite the files in `results/`.
