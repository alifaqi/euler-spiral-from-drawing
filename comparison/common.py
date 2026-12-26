"""Curves, error measures and shared data for the comparison."""
import pool, os, tempfile, numpy as np, experiments as E, euler3d, baseline2023 as B
from euler3d import resample
DB = os.environ.get('DB2023', os.path.join(tempfile.gettempdir(), 'db2023'))
def load_db():
    if B._db is None:
        if not os.path.exists(DB + '_D.npy'): P, D = B.database(); np.save(DB + '_P.npy', P); np.save(DB + '_D.npy', D)
        B._db = np.load(DB + '_P.npy', mmap_mode='r'), np.load(DB + '_D.npy', mmap_mode='r')

def curve(seed, st, i):
    """st = family[:noise]; families sign, positive (one spiral), piecewise (2-3), helix, spline (not a spiral).
    The same i gives the same curve at every noise level. Returns drawing, 3D curve, (curvature, torsion)."""
    fam, _, sig = st.partition(':'); g = np.random.default_rng([seed, ['sign', 'positive', 'piecewise', 'helix', 'spline'].index(fam), i])
    if fam == 'helix':      # turning in [pi/2, 5 pi], |torsion| in [pi/4, 2 pi]
        k = g.uniform(np.pi / 2, 5 * np.pi) / 10; t = g.choice([-1, 1]) * g.uniform(np.pi / 4, 2 * np.pi) / 10
        G, K = E.truth(np.array([0, 10.]), np.full(2, k), np.full(2, t), E.rot(g))
    elif fam == 'spline': G, K = E.spline3d(g)
    else: G, K = E.sample(g, fam)
    return (E.noisy(G, float(sig), np.random.default_rng([seed, 99, i])) if sig else G[:, :2]), G, K

def shape_error(X, G, n=200):
    """RMS distance / length (%) after the best rotation, mirror flip and translation; no scaling. Also the tilt of
    the depth axis (degrees) in that alignment."""
    X, G = resample(X, n), resample(G, n); X = X - X.mean(0); G = G - G.mean(0); o = []
    for m in (1, -1):
        Y = X * [1, 1, m]; U, S, V = np.linalg.svd(Y.T @ G); R = U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V
        o.append((np.sqrt(((Y @ R - G) ** 2).sum(1).mean()) * 10, np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))))
    return min(o)

def score(X, kt, G, K, Q):
    r = E.metrics(X, kt, G, K); r['shape'], r['tilt'] = shape_error(X, G); r['fit2d'] = E.dist2d(Q, X); return r
