"""older_on_drawings.py <traced dir> <out dir> : the older methods on the five traced drawings (no 3D truth).
Free-form radius bounds are user inputs in the thesis. Here the bounds tuned on test-like curves are scaled by the drawing's
median 2D radius of curvature, and delta is adjusted for the same change of scale."""
import os; os.environ['OMP_NUM_THREADS'] = '4'
import sys, glob, json, csv, time, numpy as np, common as C, experiments as E
from freeform_thesis import reconstruct_freeform, tangent_curvature; from baseline2023 import reconstruct2023; from helix2016 import reconstruct_helix
from compare import rough
from scipy.spatial import cKDTree
def r2d(Q, n=200, q=6): _, k = tangent_curvature(C.resample(Q, n), q); return np.median(1 / np.maximum(abs(k), 1e-9)) / np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()
if __name__ == '__main__':
    P = json.load(open('settings.json')); C.load_db(); os.makedirs(sys.argv[2], exist_ok=True); rows = []
    R0 = np.median([r2d(C.curve(777, s, i)[0]) for s in ('sign', 'positive', 'piecewise', 'spline', 'helix') for i in range(10)]); print('median 2D radius of tuning curves', R0)
    for f in sorted(glob.glob(sys.argv[1] + '/*.txt')):
        name = os.path.basename(f)[:-4]; Q = C.resample(np.loadtxt(f), 400); L = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum(); c = r2d(Q) / R0; g = P['free']['clean']; d = g['delta'] / (1 - g['delta']) / c ** 2
        def free(): return reconstruct_freeform(Q, g['rmin'] * c, g['rmax'] * c, d / (1 + d), 200, 30, 6, g['spacing']) + (None, None)
        def old(k): a = P['2023'][k]; return reconstruct2023(Q, n=400, T=a['T'], join='ends', unit=a['unit'], details=True)
        def hel(ref): X, kt, _ = reconstruct_helix(Q, refine=ref); return X, kt, 1, None
        for me, fn in (('thesis_freeform', free), ('2023_coarse', lambda: old('coarse')), ('2023_fine', lambda: old('fine')), ('helix2016', lambda: hel(False)), ('helix2016_refined', lambda: hel(True))):
            t = time.time(); X, kt, M, J = fn(); t = time.time() - t; np.savetxt(f'{sys.argv[2]}/{name}__{me}.txt', X, fmt='%.6g', header='x y z')
            D = cKDTree(C.resample(X[:, :2], 5000)).query(Q)[0] / L * 100; J = J.max(0) if J is not None and len(J) else ['', '', '']
            rows.append(dict(drawing=name, method=me, fit_rms_pct=round(np.sqrt((D ** 2).mean()), 4), fit_max_pct=round(D.max(), 3), segments=M or '', max_tangent_jump_deg=J[0], max_curvature_jump_x_length=J[1], max_torsion_jump_x_length=J[2], sharpest_corner_deg=round(rough(X, L), 1), depth_range_pct=round(np.ptp(X[:, 2]) / L * 100, 1), seconds=round(t, 1)))
            print(rows[-1], flush=True)
    w = csv.DictWriter(open(sys.argv[2] + '/summary.csv', 'w', newline=''), rows[0]); w.writeheader(); w.writerows(rows)
