"""spring.py <views dir> <out dir> : older methods on a real spring seen from 24 directions (x y z in mm; z only for scoring)."""
import pool, sys, glob, json, os
def job(f):
    import common as C, numpy as np, experiments as E; from older_on_drawings import r2d
    from freeform_thesis import reconstruct_freeform; from baseline2023 import reconstruct2023; from helix2016 import reconstruct_helix
    P = json.load(open('settings.json')); C.load_db(); v = os.path.basename(f)[:-4]; G = np.loadtxt(f); G = C.resample(G, 600); Q = C.resample(G[:, :2], 400); rows = []
    S = np.linalg.norm(np.diff(G, axis=0), axis=1).sum(); c = r2d(Q) / 0.3401512890681834; g = P['free']['clean']; d = g['delta'] / (1 - g['delta']) / c ** 2
    old = lambda k: reconstruct2023(Q, n=400, T=P['2023'][k]['T'], join='ends', unit=P['2023'][k]['unit'])
    pub = lambda: reconstruct2023(Q, n=400, T=.2)
    for me, fn in (('flat', lambda: (np.c_[Q, 0 * Q[:, 0]], 0)), ('thesis_freeform', lambda: reconstruct_freeform(Q, g['rmin'] * c, g['rmax'] * c, d / (1 + d), 200, 30, 6, g['spacing'])), ('2023_published', pub),
                   ('2023_coarse', lambda: old('coarse')), ('2023_fine', lambda: old('fine')), ('helix2016', lambda: reconstruct_helix(Q)), ('helix2016_refined', lambda: reconstruct_helix(Q, refine=True))):
        X = fn()[0]
        if me != 'flat': np.savetxt(f'{sys_out}/{v}__{me}.txt', X, fmt='%.6g', header='x y z')
        k = np.zeros((len(X), 2)); m = E.metrics(X * 10 / S, k, G * 10 / S, np.zeros((600, 2))); s, tilt = C.shape_error(X * 10 / S, G * 10 / S)
        rows.append(dict(view=v, method=me, position_error_pct=m['e3d'], shape_error_pct=s, fit_rms_pct=E.dist2d(Q, X)))
    return rows
sys_out = sys.argv[2] if len(sys.argv) > 2 else 'spring-out'
if __name__ == '__main__':
    os.makedirs(sys_out, exist_ok=True); pool.run(job, sorted(glob.glob(sys.argv[1] + '/*.txt')), sys_out + '/summary.csv', 'view method position_error_pct shape_error_pct fit_rms_pct'.split())
