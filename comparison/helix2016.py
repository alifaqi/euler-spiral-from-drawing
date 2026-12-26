"""Reimplementation of Cordier, Melkemi & Seo, Reconstruction of helices from their orthogonal projection,
CAGD 46 (2016). Fits ONE helix (constant curvature and torsion).

From the paper: 500 end parameters alpha in ]0, 10 pi]; linear map L (eq. 2), radius and pitch (eq. 6),
orthonormal 3x2 matrix R (eq. 8), lowest error wins; the drawing is resampled by the fitted helix's projected
arc length and the fit repeated until the error stops falling.
Not stated there and chosen here: the unbalanced Procrustes problem is solved by completing the third column and
repeating the balanced solution (each step lowers the error); alpha values where eq. 6 gives 1/r^2 or 1/p^2 <= 0 are
skipped, and if none is left the least-squares values are clamped to a small positive number; after the 500 values
alpha is refined between its neighbours; 200 points; eps = 1e-12 relative; the best iterate is returned.
refine=True adds a nonlinear least-squares fit of all helix parameters (the paper does this in its section 7.3 to
measure how far its answer is from the optimum), here with the resampling inside the residual.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from euler3d import resample

def _unit(al, n):
    t = np.linspace(-1, 1, n)[None] * np.atleast_1d(al)[:, None]
    M = np.stack([np.cos(t), t, np.sin(t)], 2); return M - M.mean(1, keepdims=True)

def _polar(H):
    U, _, V = np.linalg.svd(H); return U @ V

def _fit(C, al, G0, H0, iters):
    """vectorised over alpha; G0 = MU'MU, H0 = MU'C"""
    L = np.linalg.solve(G0, H0); a, b, c, d, e, f = L[:, 0, 0], L[:, 0, 1], L[:, 1, 0], L[:, 1, 1], L[:, 2, 0], L[:, 2, 1]
    A = np.stack([np.stack([c * c, a * a + e * e], 1), np.stack([c * d, a * b + e * f], 1), np.stack([c * d, a * b + e * f], 1), np.stack([d * d, b * b + f * f], 1)], 1)
    AtA = np.swapaxes(A, 1, 2) @ A; Atb = np.swapaxes(A, 1, 2) @ np.array([1., 0, 0, 1])
    det = AtA[:, 0, 0] * AtA[:, 1, 1] - AtA[:, 0, 1] ** 2; det = np.where(abs(det) < 1e-300, 1e-300, det)
    X = np.stack([AtA[:, 1, 1] * Atb[:, 0] - AtA[:, 0, 1] * Atb[:, 1], AtA[:, 0, 0] * Atb[:, 1] - AtA[:, 0, 1] * Atb[:, 0]], 1) / det[:, None]
    bad = (X <= 0).any(1); X = np.maximum(X, 1e-3 / (C ** 2).sum(1).max())
    p, r = 1 / np.sqrt(X[:, 0]), 1 / np.sqrt(X[:, 1]); D = np.stack([r, p, r], 1)
    G = G0 * D[:, :, None] * D[:, None, :]; H = H0 * D[:, :, None]
    Z = L / D[:, :, None]; R = _polar(np.concatenate([Z, np.cross(Z[:, :, 0], Z[:, :, 1])[:, :, None]], 2))
    for _ in range(iters): R = _polar(np.concatenate([H, G @ R[:, :, 2:]], 2))
    P = R[:, :, :2]; err = (C ** 2).sum() - 2 * (P * H).sum((1, 2)) + (P * (G @ P)).sum((1, 2))
    return np.where(bad, np.inf, err), err, r, p, R

_cache = {}
def _grid(n):
    if n not in _cache:
        al = np.linspace(0, 10 * np.pi, 501)[1:]; M = _unit(al, n); _cache[n] = al, M, np.swapaxes(M, 1, 2) @ M
    return _cache[n]

def _helix(al, r, p, R, t): return np.stack([r * np.cos(t), p * t, r * np.sin(t)], 1) @ R

def _arcs(al, r, p, R, n, k=8):
    """fractions of projected arc length at the n helix samples"""
    X = _helix(al, r, p, R, np.linspace(-al, al, (n - 1) * k + 1))[:, :2]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))][::k]; return s / s[-1]

def reconstruct_helix(Q, n=200, refine=False, max_iter=60):
    """returns xyz (1000,3), (curvature, torsion), RMS of the point pairs"""
    Q = np.asarray(Q, float); u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; L = u[-1]; u /= L; Q = Q / L
    at = lambda f: np.stack([np.interp(f, u, c) for c in Q.T], 1)
    al, M, G0 = _grid(n); f = np.linspace(0, 1, n); prev, best = np.inf, None
    for _ in range(max_iter):
        C = at(f); cen = C.mean(0); C = C - cen
        e, raw, r, p, R = _fit(C, al, G0, np.swapaxes(M, 1, 2) @ C, 30); e = e if np.isfinite(e).any() else raw
        i = int(e.argmin()); lo, hi = al[max(i - 1, 0)], al[min(i + 1, len(al) - 1)]; b = (e[i], al[i], r[i], p[i], R[i])
        for _ in range(5):                                # refine alpha between its neighbours
            g = np.linspace(lo, hi, 21); m = _unit(g, n); e, raw, r, p, R = _fit(C, g, np.swapaxes(m, 1, 2) @ m, np.swapaxes(m, 1, 2) @ C, 200)
            e = e if np.isfinite(e).any() else raw; j = int(e.argmin())
            if e[j] < b[0]: b = (e[j], g[j], r[j], p[j], R[j])
            lo, hi = g[max(j - 1, 0)], g[min(j + 1, 20)]
        if best is None or b[0] < best[0]: best = b + (cen,)
        if not prev - b[0] > 1e-12 * n * 1e-4: break
        prev = b[0]; f = _arcs(*b[1:], n)
    e, a, r, p, R, cen = best; t = np.linspace(-a, a, n); off = cen - _helix(a, r, p, R, t)[:, :2].mean(0)
    if refine:
        def model(x): return x[0], np.exp(x[1]), x[2], Rotation.from_rotvec(x[3:6]).as_matrix() @ R
        def res(x):
            q = model(x); return (_helix(*q, np.linspace(-q[0], q[0], n))[:, :2] + x[6:] - at(_arcs(*q, n))).ravel()
        s = least_squares(res, np.r_[a, np.log(r), p, 0, 0, 0, off], x_scale=[1, 1, .1, 1, 1, 1, .1, .1], method='trf', max_nfev=200, xtol=1e-14, ftol=1e-14, gtol=1e-14)
        if np.isfinite(s.cost) and abs(s.x[0]) > 1e-3: (a, r, p, R), off, e = model(s.x), s.x[6:], 2 * s.cost
    X = _helix(a, r, p, R, np.linspace(-a, a, 1000)); X[:, :2] += off; k = r / (r * r + p * p); t = p / (r * r + p * p)
    return X * L, np.tile([k / L, t / L], (1000, 1)), np.sqrt(max(e, 0) / n)
