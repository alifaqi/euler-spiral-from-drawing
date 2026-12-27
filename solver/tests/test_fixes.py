"""Quick checks for the fixes of 2026-12-26 (about a minute): python3 tests/test_fixes.py"""
import os, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path[:0] = [R, os.path.join(R, '..', 'comparison')]
import numpy as np
from scipy.spatial import cKDTree
import experiments as E
from euler3d import reconstruct


def flat_spiral(a, b, n=401):
    """Exact points of the flat curve with heading a*u + b*u^2, u in [0, 1]."""
    x, w = np.polynomial.legendre.leggauss(12); s = np.linspace(0, 1, n); h = 1 / (n - 1)
    q = ((s[:-1] + s[1:]) / 2)[:, None] + x * h / 2
    z = np.r_[0, np.cumsum(np.exp(1j * (a * q + b * q * q)) @ w * h / 2)]; return np.c_[z.real, z.imag]


def view_near_tangent(g):
    """A single spiral seen almost along one of its tangents: the drawing has a very sharp turn."""
    kn = np.array([0, 10.]); k, t = g.uniform(-1, 1, 2), g.uniform(-1, 1, 2)
    k *= g.uniform(5, 14) / E.turning(kn, k); t *= g.uniform(1, 9) / E.turning(kn, t)
    G, K = E.truth(kn, k, t, E.rot(g)); d = np.gradient(G, axis=0)[g.integers(60, 540)]
    z = d / np.linalg.norm(d) + g.normal(size=3) * .01; z /= np.linalg.norm(z)
    x = np.cross(z, [1, 0, 0]); x /= np.linalg.norm(x); return G @ np.stack([x, np.cross(z, x), z]).T, K


def error(s, G, K):
    _, X, _, kt = s.sample(1000); return E.metrics(X, kt, G, K)['e3d']


g = np.random.default_rng(1)
for i in range(10):                                       # one segment, converged, correct
    G, K = view_near_tangent(g)
    for kw in (dict(tol=1e-7), dict(tol=1e-5, max_segments=1)):
        s = reconstruct(G[:, :2], **kw)[0]
        assert s.segments == 1 and s.converged and error(s, G, K) < 0.01 and not s.ambiguous, (i, s)
print('sharp turns: ok')
for d in (3, 4, 6):                                       # rounded coordinates
    G, K = E.sample(g, 'positive'); s = reconstruct(np.round(G[:, :2], d), tol=1e-7, noise='auto')[0]
    assert s.segments == 1 and s.converged and error(s, G, K) < 1, (d, s)
G, K = E.sample(g, 'sign'); s = reconstruct(G[np.linspace(0, 599, 30).round().astype(int), :2], tol=1e-7)[0]    # only 30 points
assert s.segments == 1 and s.converged and error(s, G, K) < 0.01, s
print('rounded and sparse input: ok')
for want, P in (('line', flat_spiral(0, 0)), ('arc', flat_spiral(4, 0)), ('flat spiral', flat_spiral(-3, 4))):
    P = P * 7 + [3, -2]
    for noise in (0, 1e-3):
        S = reconstruct(P + g.normal(size=P.shape) * noise * 7, tol=1e-6, noise='auto')
        assert all(s.ambiguous == want and s.expected_error > 0.1 for s in S), (want, noise, S)
        if want != 'line' and not noise:
            assert len({round(s.expected_error, 6) for s in S}) == 4
            assert all(cKDTree(s.sample(20000)[1][:, :2]).query(P)[0].max() < 1e-7 for s in S)
print('ambiguous drawings: ok')

# 2026-12-27: a slow fit must be finished, and joints that are not needed must go
def proportional(seed, i):
    """The curves on which an earlier version added segments: torsion = curvature / c."""
    g = np.random.default_rng([seed, 77, i]); s0 = g.uniform(-4, 16, 1); T = g.uniform(np.pi / 2, 3 * np.pi, 1)
    a = np.where(s0 < 0, np.maximum(10 * T - s0 ** 2, .05), 10 * T + s0 ** 2) ** .5; k = np.r_[s0, a]
    turn = k.sum() / 2 if s0 >= 0 else (k ** 2).sum() / (2 * (k[1] - k[0])); k = k * T / turn
    t = k / g.uniform(2, 50, 1); return E.truth(np.array([0, 10.]), k / 10, t / 10, E.rot(g))
for seed, i in ((20270105, 40), (31337, 24), (90210, 189)):
    G, K = proportional(seed, i); s = reconstruct(G[:, :2], tol=1e-7, max_segments=4)[0]
    assert s.segments == 1 and s.converged and error(s, G, K) < 0.01, (seed, i, s)
G, K = E.sample(np.random.default_rng([20270105, 2, 12]), 'piecewise'); s = reconstruct(G[:, :2], tol=1e-7, max_segments=4)[0]
assert s.segments == 2 and error(s, G, K) < 0.01, s
print('slow fits and unneeded joints: ok')

# 2026-12-27, second review: the closest-point search finds every minimum, and the penalties do not depend on signs
import euler3d
from numpy.polynomial import polynomial as pol


def check_step(X, T, N, h, Q):
    """minima found on one step against the roots of the stationarity polynomial"""
    X, T = (np.r_[a[:2], 0, a[2:], 0] for a in (X, T)); o = np.zeros(8); n = euler3d._c.step_minima(np.array([0, 1.]), X, T, N, h, Q, o); G = np.zeros(10)
    for q in range(2):
        a, b = h * T[q], h * N[q] / 2; A, B, C = X[3 + q] - X[q] - a - b, h * T[3 + q] - a - 2 * b, h * N[2 + q] - 2 * b
        c = np.array([X[q] - Q[q], a, b, 10 * A - 4 * B + C / 2, -15 * A + 7 * B - C, 6 * A - 3 * B + C / 2]); G += pol.polymul(c, pol.polyder(c))
    r = pol.polyroots(G); r = r[abs(r.imag) < 1e-9].real; r = np.sort([x for x in r if 0 < x < 1 and pol.polyval(x, pol.polyder(G)) > 0]); f = np.sort(o[:n])
    assert len(f) == len(r) and (not n or abs(f - r).max() < 1e-6), (f, r); return f


c, d = (lambda t: np.array([np.cos(t), 1e-3 * np.sin(t)])), (lambda t: np.array([-np.sin(t), 1e-3 * np.cos(t)])); a, b = -.01, .09      # a circle seen almost edge-on
f = check_step(np.r_[c(a), c(b)], np.r_[d(a), d(b)], -np.r_[c(a), c(b)] * (b - a), b - a, np.array([np.cos(.008), -1e-6]))
assert np.allclose(a + f * (b - a), [-0.00789009, 0.00785783], atol=1e-8)
for i in range(5000):
    m = 10 ** g.uniform(-4, 0); check_step(g.normal(size=4) * m / 10, g.normal(size=4) * m, g.normal(size=4) * g.choice([.1, 1]), .1, g.normal(size=2) * m / 10 * g.choice([.1, 1, 3]))
def cost(k, t):                                           # only the residuals of the priors on curvature and torsion
    p = np.r_[k, t, 0, 0, 1, 0, 0, 0, 0, 0].astype(float); r = np.zeros(100); Q = np.zeros((20, 2)); euler3d._c.set_prior(.01, 0, 0, 0)
    m = euler3d._c.residuals(p, 1, Q, np.linspace(0, 1, 20), 20, 1, r); return (r[42:46] ** 2).sum()
assert np.isclose(cost([70, 80], [65, -90]), cost([-70, -80], [-65, 90])) and np.isclose(cost([70, 80], [65, -90]), cost([70, 80], [-65, 90]))
print('closest points and penalties: ok')

# 2026-12-27: the point-order count must use the matches of the fit. Drawings with small loops, where a point
# near a crossing has a candidate on each branch; compared with a dense scan of the curve.
def scan(p, Q, u, sigma, n=128 * 400):
    """shift of the best local minimum of the distance within 12 of 128 steps, by brute force"""
    s, X, T, _ = euler3d.curve(p, 1, n); X = X[:, :2]; U = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; U /= U[-1]; out, two = [], 0
    for q, v in zip(Q, u):
        j = min(int(np.searchsorted(U, v, 'right') - 1) // 400, 127); a, b = max(j - 12, 0) * 400, min(j + 12, 128) * 400
        d = ((X[a:b + 1] - q) ** 2).sum(1); m = np.flatnonzero((np.r_[np.inf, d[:-1]] >= d) & (np.r_[d[1:], np.inf] >= d)); h = U[a + m] - v
        out.append(h[np.argmin(d[m] + (sigma / euler3d.FRACTION_STD * h) ** 2)]); two += len(m) > 1
    return np.array(out), two


changed = 0
for i in range(6):
    k = g.uniform(55, 70); p = np.r_[k, k, np.ones(2) * k * g.uniform(.15, .3), 0, 0, 1, 0, 0, 0, 0, 0]; q = np.r_[1, .8, 0, 0] + g.normal(size=4) * .1; p[6:10] = q / np.linalg.norm(q)
    X = euler3d.curve(p, 1, 4096)[1][:, :2]; p[5] -= np.log(np.linalg.norm(np.diff(X, axis=0), axis=1).sum()); X = euler3d.curve(p, 1, 128 * 400)[1][:, :2]
    U = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; U /= U[-1]; u = np.linspace(0, 1, 200); sigma = 3e-3
    Q = np.stack([np.interp(u, U, c) for c in X.T], 1) + g.normal(size=(200, 2)) * sigma; P = euler3d._Problem(Q, Q, u, sigma, sigma, 8)
    ref, two = scan(p, Q, u, sigma); h = P.shifts(p, 1); assert two > 50 and np.quantile(abs(h - ref), .98) < 1e-3, (i, two, np.sort(abs(h - ref))[-5:])
    assert abs(P.out_of_order(p, 1) - (np.diff(u + ref) < -1e-9).sum()) <= 2
    changed += (abs(scan(p, Q, u, euler3d.FRACTION_STD)[0] - ref) > 1e-3).sum()      # weight 1, as the count used before
assert changed > 20, changed
print('point order: ok')
