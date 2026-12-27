"""proportional.py [seed count]: exact drawings of single spirals whose torsion is proportional to the curvature (240 new curves).
These drawings are often close to an exceptional view, so different spirals can match them almost equally well.
Writes extra/proportional.csv. Position error and predicted error in % of the curve length."""
import os, pool, sys, time
SEED = 90210; COUNT = 240
def curve(seed, i):
    import numpy as np, experiments as E
    g = np.random.default_rng([seed, 77, i]); s0 = g.uniform(-4, 16, 1); T = g.uniform(np.pi / 2, 3 * np.pi, 1)
    a = np.where(s0 < 0, np.maximum(10 * T - s0 ** 2, .05), 10 * T + s0 ** 2) ** .5; k = np.r_[s0, a]
    turn = k.sum() / 2 if s0 >= 0 else (k ** 2).sum() / (2 * (k[1] - k[0])); k = k * T / turn
    t = k / g.uniform(2, 50, 1); return E.truth(np.array([0, 10.]), k / 10, t / 10, E.rot(g))
def job(a):
    import experiments as E, euler3d
    seed, i, tol = a; G, K = curve(seed, i); c = time.time(); s = euler3d.reconstruct(G[:, :2], tol=tol, max_segments=4)[0]; c = time.time() - c; _, X, _, kt = s.sample(1000)
    return [dict(seed=seed, i=i, tol=tol, e3d=E.metrics(X, kt, G, K)['e3d'], predicted=s.expected_error * 100, rms=s.rms, segments=s.segments, converged=int(s.converged), ambiguous=s.ambiguous, time=c)]
if __name__ == '__main__':
    os.makedirs('extra', exist_ok=True)
    # curve 138 of seed 31337: two different spirals agree with the drawing to about 5e-8 of its length
    jobs = [(SEED, i, 1e-7) for i in range(COUNT)] + [(31337, 138, 1e-7), (31337, 138, 1e-8)]
    pool.run(job, jobs, 'extra/proportional.csv', 'seed i tol e3d predicted rms segments converged ambiguous time'.split())
