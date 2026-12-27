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
