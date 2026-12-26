"""Usage: experiments.py single|piecewise|ablation|noise|noise_piecewise|not_euler N  -> results/<name>.csv"""
import sys, time, csv
import numpy as np
from scipy.integrate import solve_ivp
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'solver'))
from euler3d import reconstruct, resample
import euler3d

def truth(kn, kv, tv, F0, n=600):
    """Independent ground truth: Frenet equations with DOP853, total length 10."""
    def f(s, y):
        k, t = np.interp(s, kn, kv), np.interp(s, kn, tv); T, N, B = y[3:6], y[6:9], y[9:12]
        return np.r_[T, k * N, -k * T + t * B, -t * N]
    y = np.r_[0, 0, 0, F0[:, 0], F0[:, 1], F0[:, 2]]; S = np.linspace(0, 10, n); out = [y]
    ev = np.unique(np.r_[S, kn])
    Y = np.empty((len(ev), 12)); Y[0] = y
    for a, b in zip(kn[:-1], kn[1:]):
        m = (ev >= a - 1e-12) & (ev <= b + 1e-12); r = solve_ivp(f, (a, b), y, 'DOP853', ev[m].clip(a, b), rtol=1e-11, atol=1e-12)
        Y[m] = r.y.T; y = r.y[:, -1]
    X = Y[np.searchsorted(ev, S)][:, :3]
    return X, np.stack([np.interp(S, kn, kv), np.interp(S, kn, tv)], 1)

def rot(g):
    Q, _ = np.linalg.qr(g.normal(size=(3, 3))); return Q * [1, 1, np.linalg.det(Q)]

def turning(kn, v): s = np.linspace(0, 10, 2000); return abs(np.interp(s, kn, v)).mean() * 10

def sample(g, kind):
    """total turning in [pi/2, 3pi], total |torsion| in [pi/4, 2pi]"""
    if kind == 'sign': kn = np.array([0, 10.]); sg = lambda: np.array([-1, 1]) * g.choice([-1, 1]) * g.uniform(.2, 1, 2)
    elif kind == 'positive': kn = np.array([0, 10.]); sg = lambda: g.uniform(.1, 1, 2)
    else:
        M = g.integers(2, 4); w = g.uniform(.6, 1.4, M); kn = np.r_[0, np.cumsum(w) / w.sum()] * 10; sg = lambda: g.uniform(-1, 1, M + 1)
    k, t = sg(), sg()
    k *= g.uniform(np.pi / 2, 3 * np.pi) / turning(kn, k); t *= g.uniform(np.pi / 4, 2 * np.pi) / turning(kn, t)
    return truth(kn, k, t, rot(g))

def metrics(X, kt, G, Gkt, n=200):
    """X rescaled to nothing: the xy position and scale are given by the input. Mirror-invariant."""
    def rs(P, v):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; g = np.linspace(0, s[-1], n)
        A = np.c_[P, v]; return np.stack([np.interp(g, s, c) for c in A.T], 1)
    A, B = rs(X, kt), rs(G, Gkt); res = []
    for m in (1, -1):
        D = A[:, :3] * [1, 1, m] - B[:, :3]; D[:, 2] -= D[:, 2].mean()
        res.append((np.sqrt((D**2).sum(1).mean()) * 10, abs(m * A[:, 4] - B[:, 4]).mean()))   # % of length 10
    e3, dt = min(res)
    return dict(e3d=e3, d_p=np.linalg.norm(A[:, :2] - B[:, :2], axis=1).mean(), d_c=abs(abs(A[:, 3]) - abs(B[:, 3])).mean(), d_t=dt)

def ours(Q, G, Gkt, **kw):
    a = time.time(); S = reconstruct(Q, **kw); dt = time.time() - a; m = []
    for s in S: _, X, _, kt = s.sample(1000); m.append(metrics(X, kt, G, Gkt))
    r = m[0]; r['best_of_list'] = min(x['e3d'] for x in m); r['n_sol'] = len(S); r['segments'] = S[0].segments; r['fit_rms'] = S[0].rms; r['predicted'] = S[0].expected_error * 100; r['prob'] = S[0].probability; r['converged'] = int(S[0].converged); r['time'] = dt
    return r

def old(Q, G, Gkt, T):
    from baseline2023 import reconstruct2023
    a = time.time(); X, kt, M = reconstruct2023(Q, T=T); r = metrics(X, kt, G, Gkt); r['segments'] = M; r['time'] = time.time() - a; return r

NEW, PUB, TUNED = 'new', '2023 T=0.2', '2023 T=0.025'
COLS = 'set i method e3d best_of_list d_p d_c d_t segments n_sol fit_rms predicted prob converged time'.split()

def freeform(g, n=300):
    """Smooth random stroke with slight hand jitter; it is not an Euler spiral and has no 3D truth."""
    from scipy.interpolate import CubicSpline
    m = 7; P = np.cumsum(g.normal(size=(m, 2)) + [0.9, 0], 0); Q = resample(CubicSpline(np.arange(m), P)(np.linspace(0, m - 1, 2000)), n)
    L = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum(); j = np.cumsum(g.normal(size=(n, 2)), 0); j -= euler3d._smooth(j, 1)
    return Q / L + j / j.std() * 5e-4

def dist2d(Q, X):
    """RMS distance from input points to the projected result, % of input length"""
    from scipy.spatial import cKDTree
    L = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum(); return np.sqrt((cKDTree(resample(X[:, :2], 5000)).query(Q)[0]**2).mean()) / L * 100

def flat(Q, G, Gkt):
    """sanity baseline: no depth at all"""
    d = np.gradient(Q, axis=0); s = np.linalg.norm(d, axis=1); th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    r = metrics(np.c_[Q, 0 * s], np.c_[np.gradient(th) / s, 0 * s], G, Gkt); r['time'] = 0; r['segments'] = 0; return r

def spline3d(g, n=600):
    """smooth random space curve that is not an Euler spiral, length 10"""
    from scipy.interpolate import CubicSpline
    m = 6; f = CubicSpline(np.arange(m), np.cumsum(g.normal(size=(m, 3)), 0)); X = resample(f(np.linspace(0, m - 1, 20000)), n)
    X *= 10 / np.linalg.norm(np.diff(X, axis=0), axis=1).sum(); h = 10 / (n - 1)
    a, b, c = (np.gradient(X, h, axis=0),) + (None, None); b = np.gradient(a, h, axis=0); c = np.gradient(b, h, axis=0)
    x = np.cross(a, b); q = (x**2).sum(1); return X, np.stack([np.sqrt(q) / np.linalg.norm(a, axis=1)**3, (x * c).sum(1) / (q + 1e-9)], 1)

def noisy(G, sig, h):
    Q = resample(G[:, :2], 200); return Q + h.normal(size=Q.shape) * sig * np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()

SEED = 20261227
def main(name, n):
    euler3d._library(); f = open(f'results/{name}.csv', 'w', newline=''); w = csv.DictWriter(f, COLS); w.writeheader()
    def add(st, i, me, r): w.writerow(dict(set=st, i=i, method=me, **r)); f.flush()
    if name in ('single', 'piecewise', 'ablation'):
        kinds = ['sign', 'positive'] if name == 'single' else ['piecewise']
        for j, kind in enumerate(kinds):
            g = np.random.default_rng([SEED, j, name == 'single'])
            for i in range(n):
                G, Gkt = sample(g, kind); Q = G[:, :2]
                if name == 'ablation':
                    seq = euler3d._sequential; euler3d._sequential = lambda *a: []
                    add(kind, i, 'without sequential', ours(Q, G, Gkt, tol=1e-7, max_segments=4)); euler3d._sequential = seq; continue
                add(kind, i, NEW, ours(Q, G, Gkt, tol=1e-7, max_segments=4)); add(kind, i, 'flat', flat(Q, G, Gkt))
                add(kind, i, PUB, old(Q, G, Gkt, .2)); add(kind, i, TUNED, old(Q, G, Gkt, .025))
    if name.startswith('noise'):
        multi = name == 'noise_piecewise'
        for sig in ((1e-3,) if multi else (1e-4, 1e-3, 3e-3, 1e-2)):
            g = np.random.default_rng([SEED, 5, multi]); h = np.random.default_rng([SEED, 6, multi])
            for i in range(n):
                G, Gkt = sample(g, 'piecewise' if multi else ['sign', 'positive'][i % 2]); Q = noisy(G, sig, h)
                add(f'{sig:g}', i, NEW, ours(Q, G, Gkt, tol=1e-5, noise='auto', max_segments=4)); add(f'{sig:g}', i, 'flat', flat(euler3d._smooth(Q, sig), G, Gkt))
                if i < 60: add(f'{sig:g}', i, TUNED, old(euler3d._smooth(Q, sig), G, Gkt, .025))
    if name == 'not_euler':
        g = np.random.default_rng([SEED, 7])
        for i in range(n):
            G, Gkt = spline3d(g); Q = G[:, :2]
            add('spline', i, NEW, ours(Q, G, Gkt, tol=5e-4, max_segments=8)); add('spline', i, 'flat', flat(Q, G, Gkt)); add('spline', i, TUNED, old(Q, G, Gkt, .025))

if __name__ == '__main__': main(sys.argv[1], int(sys.argv[2]))
