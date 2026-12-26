# Older methods on the five traced drawings

One file per drawing and method, columns x y z, in the drawing's own units. Input: the traced points resampled to 400. `summary.csv` holds the measurements. There is no 3D truth, so depth cannot be judged.

- `thesis_freeform`: section 4.3 of the thesis, our reimplementation. Radius bounds (user inputs there) are the tuned ones, scaled by the drawing's median radius of curvature. 200 points.
- `2023_coarse`: reimplementation of the 2023 method, T = 0.05, loss computed with the drawing scaled to length 1000 (few, longer pieces).
- `2023_fine`: same, T = 0.018, length 100. The threshold is so tight that almost every piece is cut to the minimum length (79 pieces).
- `helix2016`, `helix2016_refined`: one helix for the whole drawing, so a loose fit is expected.

Both 2023 settings differ from the paper's T = 0.2; they had the lowest 3D error on separate synthetic curves.
Lengths and jumps are relative to the drawing length: fit in % of it, curvature and torsion jumps multiplied by it.
`sharpest_corner_deg` is the largest turn between neighbouring steps of 0.5 % of the length, minus the median turn. The hand drawings have small corners of their own.
`flat_spiral__helix2016_refined` ran away in depth (20 times the drawing length). Ignore its depth.
