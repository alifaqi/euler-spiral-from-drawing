"""Reimplementation of the free-form method of section 4.3 of A. Fakih's thesis (2023MULH6268).

From the thesis: at the midpoint of every segment of the drawing, ellipses with the drawing's tangent and
curvature, semi-axes a < b from m = 30 samples each of [rmin, rmax]; each is the projection of a circle of
radius b (a candidate osculating circle); a shortest path picks one per segment with the cost
delta (dr^2 + |dcentre|^2) + (1 - delta)(binormal angle^2 + tangent angle^2); depth follows from the tangents.
Not stated there and chosen here (values tuned on separate curves, see tuning/): delta, rmin, rmax (user inputs in
the thesis), spacing of the radius samples, number of points, unit of length (drawing length = 1), window
of the curvature estimate (local parabola fit in the spirit of Lewiner et al.), all four circles per ellipse (two
points with the right curvature, two depth signs), depth step between neighbouring midpoints taken from
the two candidate tangents when comparing centres, segments without any candidate (near inflections of the
drawing) are skipped and their slope interpolated. Layered dynamic programming gives the same optimum as Dijkstra.
"""
import ctypes, os, subprocess
import numpy as np
from euler3d import resample
_d = os.path.dirname(os.path.abspath(__file__)); _so = os.path.join(_d, 'libfreeform.so')
if not os.path.exists(_so):
    subprocess.check_call(['gcc', '-O3', '-march=native', '-ffast-math', '-fopenmp', '-shared', '-fPIC', os.path.join(_d, 'freeform_dp.c'), '-o', _so, '-lmvec', '-lm'])
_c = ctypes.CDLL(_so); _D = np.ctypeslib.ndpointer(np.float64, flags='C'); _I = np.ctypeslib.ndpointer(np.int32, flags='C')
_c.freeform_dp.argtypes = [_D, _I, _D, _D, ctypes.c_int, ctypes.c_double, _I]; _c.freeform_dp.restype = ctypes.c_double

def tangent_curvature(Q, q):
    """angle and signed curvature at segment midpoints: parabola in arc length through 2q neighbours"""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; n = len(Q); ph, k = [], []
    for i in range(n - 1):
        a, b = max(0, i + 1 - q), min(n, i + 1 + q); x = s[a:b] - (s[i] + s[i + 1]) / 2
        c = np.linalg.lstsq(np.stack([x ** 0, x, x * x / 2], 1), Q[a:b], rcond=None)[0]; d, e = c[1], c[2]
        ph.append(np.arctan2(d[1], d[0])); k.append((d[0] * e[1] - d[1] * e[0]) / np.hypot(*d) ** 3)
    return np.array(ph), np.array(k)

def candidates(ph, k, A, B):
    """Circles of radius b, tilt acos(a/b), whose projection has direction ph and curvature k at the point.
    With c the length of the projected unit tangent, k = a / (b^2 c^3)."""
    c = (A / (B * B * abs(k) + 1e-300)) ** (1 / 3); m = A / B; ok = c < 1; c, m, b = c[ok], m[ok], B[ok]
    s = np.sqrt(1 - c * c); u = s * m / c; v2 = 1 - u * u - m * m; ok = v2 >= 0
    c, m, b, s, v2 = (x[ok] for x in (c, m, b, s, v2)); out = []
    if not len(c): return np.zeros((0, 11))
    C, S, sg = np.cos(ph), np.sin(ph), np.sign(k)
    for e in (1, -1):
        for g in (1, -1):
            T = np.stack([c * C, c * S, e * s], 1); u = -e * s * sg * m / c; v = g * np.sqrt(v2)
            Bn = np.stack([u * C - v * S, u * S + v * C, sg * m], 1); N = np.cross(Bn, T)
            out.append(np.c_[b, N, Bn, T, e * s / c])
    return np.vstack(out)

def reconstruct_freeform(Q, rmin=0.03, rmax=0.5, delta=0.5, points=100, m=30, q=3, spacing='log'):
    """returns xyz, (curvature, torsion) at the points; None if no segment has a candidate"""
    Q = resample(Q, points); L = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum(); P = Q / L
    g = np.geomspace(rmin, rmax, m) if spacing == 'log' else np.linspace(rmin, rmax, m)
    A, B = np.meshgrid(g, g, indexing='ij'); o = A < B; A, B = A[o], B[o]
    ph, k = tangent_curvature(P, q); F = [candidates(a, b, A, B) for a, b in zip(ph, k)]
    use = np.array([i for i in range(points - 1) if len(F[i])], int)
    if len(use) < 2: return None
    d = np.linalg.norm(np.diff(P, axis=0), axis=1); mid = (P[1:] + P[:-1]) / 2
    s = np.r_[0, np.cumsum(d)]; sm = (s[1:] + s[:-1]) / 2
    # after a skipped segment the two halves cover the gap
    gap = np.diff(sm[use]); h = np.r_[gap[0], (gap[1:] + gap[:-1]) / 2, gap[-1]] / 2
    off = np.r_[0, np.cumsum([len(F[i]) for i in use])].astype(np.int32); path = np.zeros(len(use), np.int32); G = np.ascontiguousarray(np.vstack([F[i] for i in use]))
    _c.freeform_dp(G, off, np.ascontiguousarray(mid[use]), h, len(use), delta, path); R = G[path]
    sl = np.interp(sm, sm[use], R[:, 10]); X = np.c_[Q, np.r_[0, np.cumsum(sl * d)] * L]
    s3 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; sm3 = (s3[1:] + s3[:-1]) / 2
    kap = np.interp(s3, sm3[use], 1 / R[:, 0]) / L; Bn = R[:, 4:7]; Nn = R[:, 1:4]
    tau = -np.einsum('ij,ij->i', np.gradient(Bn, sm3[use], axis=0), Nn)
    return X, np.c_[kap, np.interp(s3, sm3[use], tau)]
