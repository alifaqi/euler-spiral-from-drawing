"""sampling.py : how much depends on the sampling of the drawing? Same curves as the 0.1 % noise rows (60 single spirals, 40 of 2-3 pieces),
always 200 input points, all used by the solver. Points lie on the exact drawing: arc-length positions come from a dense integration, then
the curve is integrated again to those positions (no interpolation on chords). Noise vectors are those of the paper's 0.1 % rows."""
import pool, sys, time
SEED = 20270105; N = 200
COND = {   # sampling, noise, solver settings
    'equal, exact': ('equal', 0, dict(tol=1e-7, points_used=N)), 'equal, exact, settings of noisy runs': ('equal', 0, dict(tol=1e-5, noise='auto', points_used=N)),
    'irregular, exact': ('irregular', 0, dict(tol=1e-7, points_used=N)), 'equal, 0.1 %, level estimated': ('equal', 1e-3, dict(tol=1e-5, noise='auto')),
    'equal, 0.1 %, level given': ('equal', 1e-3, dict(tol=1e-5, noise=1e-3)), 'irregular, 0.1 %, level given': ('irregular', 1e-3, dict(tol=1e-5, noise=1e-3))}
def points(kn, k, t, F, s):
    import numpy as np; from scipy.integrate import solve_ivp
    def f(x, y): a, b = np.interp(x, kn, k), np.interp(x, kn, t); T, U, B = y[3:6], y[6:9], y[9:12]; return np.r_[T, a * U, -a * T + b * B, -b * U]
    y = np.r_[0, 0, 0, F[:, 0], F[:, 1], F[:, 2]]; out = np.empty((len(s), 3))
    for a, b in zip(kn[:-1], kn[1:]):
        m = (s >= a) & (s < b); r = solve_ivp(f, (a, b), y, 'DOP853', np.r_[s[m], b], rtol=1e-12, atol=1e-13); out[m] = r.y[:3, :-1].T; y = r.y[:, -1]
    out[s >= kn[-1]] = y[:3]; return out
def job(a):
    import common as C, numpy as np, experiments as E, euler3d
    cond, st, i = a; how, sig, kw = COND[cond]; rec = []; old = E.truth
    E.truth = lambda *q, **z: (rec.append(q[:4]), old(*q, **z))[1]; _, G, K = C.curve(SEED, st, i); E.truth = old; kn, k, t, F = rec[0]
    D, _ = old(kn, k, t, F, n=20001); u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(D[:, :2], axis=0), axis=1))]
    fr = np.linspace(0, 1, N) if how == 'equal' else np.r_[0, np.sort(np.random.default_rng([SEED, 98, i]).uniform(size=N - 2)), 1]
    Q = points(kn, k, t, F, np.interp(fr * u[-1], u, np.linspace(0, 10, 20001)))[:, :2]
    if sig: Q = Q + np.random.default_rng([SEED, 99, i]).normal(size=Q.shape) * sig * u[-1]
    c = time.time(); s = euler3d.reconstruct(Q, max_segments=4, **kw)[0]; c = time.time() - c; _, X, _, kt = s.sample(1000); r = C.score(X, kt, G, K, Q)
    return [dict(condition=cond, set=st, i=i, e3d=r['e3d'], shape=r['shape'], fit2d=r['fit2d'], segments=s.segments, true_segments=len(kn) - 1, predicted=s.expected_error * 100, converged=int(s.converged), time=c)]
import os
if __name__ == "__main__":
    os.makedirs("extra", exist_ok=True)
    pool.run(job, [(c, s, i) for c in (sys.argv[1:] or COND) for s, n in (('sign', 30), ('positive', 30), ('piecewise', 40)) for i in range(n)], 'extra/sampling.csv', 'condition set i e3d shape fit2d segments true_segments predicted converged time'.split())
