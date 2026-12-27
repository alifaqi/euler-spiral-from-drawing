"""Reconstruct a piecewise 3D Euler spiral from a planar polyline (orthographic view).

    from euler3d import reconstruct
    sols = reconstruct(points_2d)        # list of Solution, best first

Curvature and torsion are continuous and piecewise linear by construction, so tangent,
curvature and torsion are continuous at every joint. The mirror image in z of each
solution has the same projection and is never distinguishable from it.
"""
import ctypes, os, subprocess
from dataclasses import dataclass
import numpy as np
from scipy.stats import chi2

_dir = os.path.dirname(os.path.abspath(__file__))
_so = os.path.join(_dir, "libeuler3d.so")
if not os.path.exists(_so):
    subprocess.check_call(["gcc", "-O3", "-march=native", "-ffast-math", "-fno-finite-math-only", "-fopenmp",
                           "-shared", "-fPIC", os.path.join(_dir, "euler3d.c"), "-o", _so, "-lm"])
_c = ctypes.CDLL(_so)
_D = np.ctypeslib.ndpointer(np.float64, flags="C"); _F = np.ctypeslib.ndpointer(np.float32, flags="C")
_i = ctypes.c_int
_c.curve3d.argtypes = [_D, _i, _i, _D, _D, _D, _D]
_c.fit_many.argtypes = [_D, _i, _i, _D, _D, _i, _i, _i, _D]
_c.library.argtypes = [_D, _i, _i, _F]
_c.set_prior.argtypes = [ctypes.c_double] * 4
_c.set_flat.argtypes = [_i]
_c.residuals.argtypes = [_D, _i, _D, _D, _i, _i, _D]
_c.step_minima.argtypes = [_D, _D, _D, _D, ctypes.c_double, _D, _D]
_c.scan.argtypes = [_F, _i, _i, _F, _F, _F]


def curve(p, M, n=1024):
    """Integrate parameters; returns s, xyz, tangent, (curvature, torsion) in physical units."""
    S, X, T, kt = np.zeros(n + 1), np.zeros((n + 1, 3)), np.zeros((n + 1, 3)), np.zeros((n + 1, 2))
    _c.curve3d(np.ascontiguousarray(p, float), M, n, S, X, T, kt)
    L = np.exp(p[3 * M + 2])
    return S * L, X, T, kt / L


def resample(P, n):
    """n points equally spaced in arc length along polyline P (any dimension)."""
    P = np.asarray(P, float)
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return np.stack([np.interp(np.linspace(0, u[-1], n), u, c) for c in P.T], 1)


def fit_many(P, M, Q, u, mode, iters, sort=True):
    P = np.ascontiguousarray(P, float).copy(); r = np.zeros(len(P))
    _c.fit_many(P, len(P), M, np.ascontiguousarray(Q, float), np.ascontiguousarray(u, float), len(Q), mode, iters, r)
    o = np.argsort(r) if sort else np.arange(len(r))
    return P[o], r[o]


_lib = None
def _library(n=300_000, nb=32, seed=0):
    """Random single spirals, used only to pick starting points. Built in memory once."""
    global _lib
    if _lib is None:
        g = np.random.default_rng(seed); P = np.zeros((n, 12))
        sc = g.uniform(0.1, 1, (n, 2)) * np.array([22., 22.])
        P[:, 0:2] = g.uniform(-1, 1, (n, 2)) * sc[:, :1]
        P[:, 2:4] = g.uniform(-1, 1, (n, 2)) * sc[:, 1:]
        P[:, 6:10] = g.normal(size=(n, 4)); P[:, 6:10] /= np.linalg.norm(P[:, 6:10], axis=1)[:, None]
        out = np.zeros((n, 2 * nb), np.float32); _c.library(P, n, nb, out)
        z = out[:, 0::2] + 1j * out[:, 1::2]
        nz = np.linalg.norm(z, axis=1)
        _lib = P, (z / nz[:, None]).astype(np.complex64), nz
    return _lib


def _starts(Q, count, rng):
    """Library entries closest to Q up to in-plane similarity, aligned with Q."""
    P, Z, nz = _library(); q = resample(Q, Z.shape[1]); q = q[:, 0] + 1j * q[:, 1]
    q0 = q - q.mean(); w = Z.conj() @ q0.astype(np.complex64)
    top = np.argpartition(-abs(w), 8 * count)[:8 * count]; top = top[np.argsort(-abs(w[top]))]
    pick = np.r_[top[:count // 2], rng.choice(top[count // 2:], count - count // 2, replace=False)]
    S = P[pick].copy(); a = np.angle(w[pick]) / 2; c, s = np.cos(a), np.sin(a); x = S[:, 6:10].copy()
    S[:, 6:10] = np.stack([c * x[:, 0] - s * x[:, 3], c * x[:, 1] - s * x[:, 2],
                           c * x[:, 2] + s * x[:, 1], c * x[:, 3] + s * x[:, 0]], 1)
    S[:, 5] = np.log(np.maximum(abs(w[pick]) / nz[pick], 1e-6)); S[:, 10:] = Q[0]
    return S


def _split(p, M, i, f=0.5):
    """Same curve with an extra knot inside segment i."""
    k, t, w, rest = p[:M + 1], p[M + 1:2 * M + 2], p[2 * M + 2:3 * M + 2], p[3 * M + 2:]
    mid = lambda a: np.insert(a, i + 1, a[i] + f * (a[i + 1] - a[i]))
    w2 = np.insert(w, i, w[i] + np.log(f)); w2[i + 1] = w[i] + np.log(1 - f)
    return np.r_[mid(k), mid(t), w2, rest]


def _merge(p, M, i):
    """Same ends without the interior knot i."""
    k, t, w, rest = p[:M + 1], p[M + 1:2 * M + 2], p[2 * M + 2:3 * M + 2].copy(), p[3 * M + 2:]
    w[i - 1] = np.logaddexp(w[i - 1], w[i])
    return np.r_[np.delete(k, i), np.delete(t, i), np.delete(w, i), rest]


def _extend(p, M, ratio, jit):
    """Append a segment so the length grows by `ratio`, continuing k and t."""
    k, t, w, rest = p[:M + 1], p[M + 1:2 * M + 2], p[2 * M + 2:3 * M + 2], p[3 * M + 2:].copy()
    e = np.exp(w); W = e.sum()
    rest[0] += np.log(ratio)
    return np.r_[k * ratio, (k[-1] + jit[0]) * ratio, t * ratio, (t[-1] + jit[1]) * ratio,
                 np.log(np.r_[e / W, ratio - 1]), rest]


def _z(p, M, n=100):
    X = curve(p, M, 256)[1]; X = resample(X, n); return X - X.mean(0)


def _distinct(P, r, M, k, tol=0.02):
    keep, zs = [], []
    for i in range(len(P)):
        if not np.isfinite(r[i]) or r[i] > 1: continue
        X = _z(P[i], M); Y = X * [1, 1, -1]
        if all(min(np.sqrt(((X - Z) ** 2).sum(1).mean()), np.sqrt(((Y - Z) ** 2).sum(1).mean())) > tol for Z in zs):
            keep.append(i); zs.append(X)
            if len(keep) == k: break
    return P[keep], r[keep]


# log(3D length / projected length): a random view shortens a curve to pi/4 of its length on average
LEN_MEAN, LEN_STD = np.log(4 / np.pi), 0.25
FRACTION_STD = 0.03  # how far a point may slide along the curve, as a fraction of its length
PRIOR_STD = 15.0   # prior std of curvature and torsion for a curve of unit length (radians)


ROUNDS = 20        # most extra rounds of 60 steps for a fit that is still improving


@dataclass
class Solution:
    params: np.ndarray      # model parameters in input units
    segments: int
    rms: float              # RMS distance of input points to the projection, / input length
    probability: float      # relative to the other solutions returned (up to the z mirror image)
    expected_error: float   # predicted RMS 3D error / curve length, alternatives included
    converged: bool         # False: the fit did not reach the tolerance, do not trust the depth
    ambiguous: str = ''     # 'line', 'arc' or 'flat spiral': the drawing is one of these within its
                            # uncertainty, so infinitely many spirals share it (see _family)
    out_of_order: int = 0   # neighbouring input points whose closest points on the curve are in the wrong order
    def sample(self, n=1024): return curve(self.params, self.segments, n)
    def mirrored(self, n=1024): return self.sample(n)[1] * [1, 1, -1]


def estimate_noise(Q):
    """Robust noise std / length from fourth differences, which cancel the smooth curve.
    Independent noise (or rounding) gives the same value from sixth differences; what is left
    of a smooth curve does not, and then the input counts as clean."""
    if len(Q) < 12: return 0.0
    def std(d):                                           # clipped RMS: a median would jump on rounded input
        s = 1.4826 * np.median(abs(d)) + 1e-300
        for _ in range(5): s = np.sqrt((d[abs(d) <= 3 * s] ** 2).mean() / 0.9733) + 1e-300
        return s
    a, b = (std(np.diff(Q, k, axis=0)) / np.sqrt(c) for k, c in ((4, 70), (6, 924)))
    return float(a / np.linalg.norm(np.diff(_smooth(Q, 1), axis=0), axis=1).sum()) if b > 0.5 * a else 0.0


def _smooth(Q, noise):
    """Local quadratic smoothing, only used to get reliable length fractions."""
    if noise <= 0: return Q
    n = len(Q); h = max(5, int(n * 0.06)); out = np.empty_like(Q); x = np.arange(n)
    for i in range(n):
        a, b = max(0, i - h), min(n, i + h + 1); V = np.vander(x[a:b] - i, 3)
        out[i] = np.linalg.lstsq(V, Q[a:b], rcond=None)[0][-1]
    return out


def reconstruct(points, tol=5e-4, noise=0.0, max_segments=8, starts=192, beam=8, n_solutions=4, seed=0,
                points_used=100, restarts=2, segments=None):
    """points: (n,2) polyline. tol: accepted RMS as a fraction of the input length.
    noise: noise std as a fraction of the input length (0 = clean input), or "auto" to estimate it,
           which assumes independent noise on roughly evenly spaced points.
    segments: the number of segments if it is known; otherwise it is found.
    Uses the fewest segments that reach tol, or the noise level within its statistical scatter. Returns solutions, most probable first."""
    rng = np.random.default_rng(seed); Q0 = np.asarray(points, float)
    auto = isinstance(noise, str)
    if auto: noise = estimate_noise(Q0)
    if len(Q0) < 15: Q0 = resample(Q0, 30)                # too few points to fit: accept chord errors
    cap = 400 if noise > 0 else points_used
    # only true vertices are used: points interpolated on the chords are off the curve
    idx = np.linspace(0, len(Q0) - 1, min(cap, len(Q0))).round().astype(int)
    raw = Q0[idx]; sm = _smooth(raw, noise)
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(sm if noise > 0 else Q0, axis=0), axis=1))]
    if noise <= 0: u = u[idx]
    scale = u[-1]; u /= scale
    org = raw.mean(0); Q, sm = (raw - org) / scale, (sm - org) / scale
    # The RMS of a correct fit scatters by 1/sqrt(2n), and an estimated noise level by about 0.8/sqrt(n):
    # accept three standard deviations, or correct fits are rejected and get needless segments.
    accept = noise * (1 + 3 * np.sqrt(0.5 / len(Q) + (0.7 / len(Q0) if auto else 0)))
    sigma = max(noise, tol)                               # tolerated misfit doubles as the data uncertainty
    fwd = _Problem(Q, sm, u, sigma, max(tol, accept), beam)
    rev = _Problem(Q[::-1], sm[::-1], 1 - u[::-1], sigma, fwd.goal, beam)
    goal = fwd.goal; fwd.noisy = noise > 0

    least = segments or 1; max_segments = segments or max_segments
    best, per_m = None, {}
    def consider(P, r, M):
        nonlocal best
        if len(P) and (M not in per_m or r[0] < per_m[M][1][0]): per_m[M] = (P, r)
        if len(P) and (best is None or best[2] < least <= M or
                       r[0] < best[1][0] and (best[1][0] > goal or M <= best[2])): best = (P, r, M)
    def done(): return best[1][0] <= goal and best[2] >= least
    for attempt in range(restarts):
        n = starts * 2 ** attempt
        P, r = fwd.solve(_starts(sm, n, rng), 1); consider(P, r, 1)
        if done(): break
        found = []
        for prob, back in ((fwd, False), (rev, True)):    # segment by segment, from either end
            new = [(_reverse(p, M) if back else p, M) for p, M in _sequential(prob, n, max_segments, rng)]
            for M in sorted({m for _, m in new}): consider(*fwd.solve(np.array([p for p, m in new if m == M]), M), M)
            found += new
            if done(): break
        if done() and noise == 0: break
        M = 1                                             # refinement: add knots to the best fits
        while M < min(max_segments, best[2] if done() else max_segments):
            M += 1
            cand = [_split(p, M - 1, i, f) for p in P for i in range(M - 1) for f in (0.3, 0.5, 0.7)]
            cand += [p for p, m in found if m == M]
            P, r = fwd.solve(np.array(cand), M); consider(P, r, M)
            if done(): break
        if done(): break
    P, r, M = best
    P, r = fwd.finish(P, r, M)
    while r[0] <= goal and M > least:                     # drop joints that are not needed
        A = np.array([_merge(p, M, i) for p in P for i in range(1, M)])
        A, x = _distinct(*fwd.finish(*fwd.fit(A, M - 1, 1, 60), M - 1, goal=goal), M - 1, beam)
        if not len(A) or x[0] > goal: break
        best = P, r, M = A, x, M - 1
    flat, kind = fwd.flat(M, r[0])
    if kind in ('arc', 'flat spiral'): return _family(flat[0], flat[1], flat[2], goal, n_solutions, scale, org, kind)
    sig = max(sigma, r[0]); pool = []
    def weigh(P, r, M):
        P, r = _distinct(*fwd.finish(*fwd.fit(P, M, 1, 200), M), M, len(P))
        new = [(p, M, x) + fwd.laplace(p, M, sig) for p, x in zip(P, r)]
        pool.extend(new); return max(a[3] for a in new)
    if sigma > 1e-6:                                      # simpler models that narrowly missed the tolerance
        for m, (p, x) in per_m.items():
            if least <= m < M and x[0] <= 1.5 * goal: weigh(p, x, m)
    ev = weigh(P, r, M)
    # Bayesian model comparison: one more segment is accepted, or averaged in, on its evidence
    while sigma > 1e-6 and M < max_segments and best[1][0] <= goal:
        P, r = fwd.solve(np.array([_split(p, M, i, f) for p in P for i in range(M) for f in (0.3, 0.5, 0.7)]), M + 1); M += 1
        e2 = weigh(P, r, M) if len(P) else -np.inf
        if e2 <= ev: break
        ev = e2
    w = np.array([a[3] for a in pool]); w = np.exp(w - w.max()); w /= w.sum(); out, used = [], []
    for i in np.argsort(-w):
        p, M, x, _, sd, X = pool[i]; X = X - X.mean(0)
        d2 = np.array([min(((X - (a[5] - a[5].mean(0)) * [1, 1, s]) ** 2).sum(1).mean() for s in (1, -1)) for a in pool])
        if len(out) == n_solutions or w[i] < 1e-3: break
        if any(np.sqrt(d2[j]) < 0.02 for j in used): continue     # same shape as one already listed
        used.append(i); L = np.exp(p[3 * M + 2]); e = np.sqrt((w * (np.array([a[4] for a in pool]) ** 2 + d2)).sum()) / L
        near = w[np.sqrt(d2) < 0.02].sum()
        wrong = fwd.out_of_order(p, M)
        p = p.copy(); p[3 * M + 2] += np.log(scale); p[3 * M + 7:] = p[3 * M + 7:] * scale + org
        out.append(Solution(p, M, float(x), float(near), float(e), bool(x <= goal), kind, wrong))
    return out


class _Problem:
    """Scaled input (total length 1) with the solver settings."""
    noisy = False
    def __init__(self, Q, sm, u, noise, goal, beam):
        self.Q, self.sm, self.u = map(np.ascontiguousarray, (Q, sm, u)); self.noise, self.goal, self.beam = noise, goal, beam

    def _prior(self, part=1.0):
        s = self.noise; _c.set_prior(s / PRIOR_STD, s / LEN_STD, LEN_MEAN + np.log(part), s / FRACTION_STD)

    def fit(self, P, M, mode, iters, f=1.0, sort=True):
        idx = self.u <= f + 1e-9; v = self.u[idx]; self._prior(v[-1])
        return fit_many(P, M, (self.Q if mode else self.sm)[idx], v / v[-1], mode, iters, sort)

    def solve(self, P, M, f=1.0, iters=60):
        """equal-length matching first, then point-to-curve distances for the best ones"""
        P, r = _distinct(*self.fit(P, M, 0, iters, f), M, 3 * self.beam)
        if len(P): P, r = _distinct(*self.fit(P, M, 1, iters, f), M, self.beam)
        # a slow fit that is cut off would be rejected and cost an unnecessary segment
        return _distinct(*self.finish(P, r, M, f, self.goal), M, self.beam)

    def finish(self, P, r, M, f=1.0, goal=0.0, iters=60):
        """Continue fits as long as another round lowers the misfit by more than 1 %, or until one reaches the goal."""
        todo = np.arange(len(P))
        for _ in range(ROUNDS):
            if not len(todo) or r.min() <= goal: break
            Q, x = self.fit(P[todo], M, 1, iters, f, sort=False)
            better = x < 0.99 * r[todo]; low = x < r[todo]
            P[todo[low]], r[todo[low]] = Q[low], x[low]
            todo = todo[better]
        o = np.argsort(r); return P[o], r[o]

    def out_of_order(self, p, M):
        """Pairs of neighbouring input points matched in the wrong order, for the matches that the fit itself uses:
        the weight of the shift also decides which candidate is the match, so it must be the one of the fit."""
        return int((np.diff(self.u + self.shifts(p, M)) < -1e-9).sum())

    def shifts(self, p, M):
        """How far each matched point lies from the point at the same length fraction, as a fraction of the length."""
        K = len(self.Q); r = np.zeros(2 * K + 80); self._prior()
        _c.residuals(np.ascontiguousarray(p, float), M, self.Q, self.u, K, 1, r)
        return r[K + 2:2 * K + 2] * FRACTION_STD / self.noise

    def laplace(self, p, M, sig):
        """log evidence of this solution, its RMS 3D standard error, and the curve"""
        self._prior(); K = len(self.Q)
        def res(p):
            r = np.zeros(2 * K + 80); m = _c.residuals(np.ascontiguousarray(p), M, self.Q, self.u, K, 1, r); return r[:m] / sig
        def X(p):
            s, x, _, _ = curve(p, M, 256); g = np.linspace(0, s[-1], 200)
            x = np.stack([np.interp(g, s, c) for c in x.T], 1); x[:, 2] -= x[:, 2].mean(); return x
        q = p[3 * M + 3:3 * M + 7] / np.linalg.norm(p[3 * M + 3:3 * M + 7]); pri = np.zeros((len(p), M + 4))
        # curvature of the priors on joint positions and orientation: directions that the data
        # do not constrain are then limited by the prior instead of inflating the evidence
        pri[2 * M + 2:3 * M + 2, :M] = (np.eye(M) - 1 / M) / 0.7
        pri[3 * M + 3:3 * M + 7, M:] = 2 * (np.eye(4) - np.outer(q, q))
        J, A = [], []
        for a in range(len(p)):
            h = 1e-5 * (1 + abs(p[a])); q, w = p.copy(), p.copy(); q[a] += h; w[a] -= h
            J.append(np.r_[(res(q) - res(w)) / (2 * h), pri[a]]); A.append((X(q) - X(w)).ravel() / (2 * h))
        r = res(p); D = K + 2; misfit = -(r ** 2).sum() / 2
        if self.noisy:                                    # noise level unknown: integrate it out (Student-t form)
            misfit = -K / 2 * np.log((r[:D] ** 2).sum()) - (r[D:] ** 2).sum() / 2
        U, S, V = np.linalg.svd(np.array(J).T, full_matrices=False)
        n = len(p) - 1                                    # the quaternion norm is not a real parameter
        B = np.array(A).T @ V[:n].T / S[:n]
        occam = -(M - 1) * (2 * np.log(PRIOR_STD) + np.log(0.7))   # prior volume of the 3 numbers per extra segment
        occam -= np.log(M) / 2                            # the mean log length is not a real parameter: undo its term in S
        return misfit + occam - np.log(S[:n]).sum(), np.sqrt((B ** 2).sum() / 200), X(p)


    def flat(self, M, r):
        """Is the drawing itself a flat (piecewise) Euler spiral, as far as the data can tell?
        r is the RMS of the best 3D fit with M segments. Returns ((params, segments, rms) of the
        flat fit, kind), or (None, '')."""
        K = len(self.Q); same = lambda x, dof: K * (x * x - r * r) <= self.noise ** 2 * chi2.ppf(0.99, dof)
        line = np.linalg.svd(self.Q - self.Q.mean(0), compute_uv=False)[1] / np.sqrt(K)
        if same(line, 4): return None, 'line'
        d = np.gradient(self.sm, self.u, axis=0); phi = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        for m in range(1, M + 1):
            P = []
            for j in range(1 if m == 1 else 16 * m):      # heading = integral of piecewise linear curvature
                kn = np.r_[0, np.cumsum(np.random.default_rng(j).dirichlet(np.full(m, 3.0)))]; kn[-1] = 1
                g = np.linspace(0, 1, 501); H = np.stack([np.interp(g, kn, e) for e in np.eye(m + 1)], 1)
                I = np.r_[np.zeros((1, m + 1)), np.cumsum((H[1:] + H[:-1]) / 2, 0) / 500]
                A = np.c_[np.stack([np.interp(self.u, g, c) for c in I.T], 1), np.ones(K)]
                c = np.linalg.lstsq(A, phi, rcond=None)[0]; h = c[-1] / 2
                P.append(np.r_[c[:-1], np.zeros(m + 1), np.log(np.diff(kn)), 0, np.cos(h), 0, 0, np.sin(h), self.sm[0]])
            _c.set_flat(1); _c.set_prior(0, 0, 0, 0)
            try: P, x = fit_many(np.array(P), m, self.Q, self.u, 1, 100)
            finally: _c.set_flat(0)
            if same(x[0], m + 3):
                c = np.r_[2 * self.Q.T, np.ones((1, K))].T; a = np.linalg.lstsq(c, (self.Q ** 2).sum(1), rcond=None)[0]
                R = np.sqrt(max(a[2] + a[0] ** 2 + a[1] ** 2, 0))
                D = np.hypot(*(self.Q - a[:2]).T); arc = np.sqrt(((D - D.mean()) ** 2).mean())
                return (P[0], m, x[0]), 'arc' if R < 1e3 and same(arc, 5) else 'flat spiral'
        return None, ''


def _family(p, M, rms, goal, count, scale, org, kind):
    """All 3D spirals whose drawing is the flat (piecewise) Euler spiral p of curvature K(u):
    curvature sin(a)^2 K and torsion sin(a) cos(a) K at 3D arc length s = u / sin(a), for any angle a
    between the tangent and the view direction. `count` members at equally spaced quantiles of a uniform
    prior on cos(a) are returned, the one with the smallest expected error first. The prior is a choice (a fixed
    tangent seen from a random direction): the members show the range of solutions, they are not equally probable."""
    from scipy.spatial.transform import Rotation
    out = []; x = (np.arange(1000) + 0.5) / 1000          # cos(a) of the possible true curves
    for c in (np.arange(count) + 0.5) / count:
        s = np.sqrt(1 - c * c); q = p.copy(); h = 2 * np.arctan2(p[3 * M + 6], p[3 * M + 3])
        q[M + 1:2 * M + 2] = c * p[:M + 1]; q[:M + 1] = s * p[:M + 1]; q[3 * M + 2] = p[3 * M + 2] - np.log(s) + np.log(scale)
        T = np.array([s * np.cos(h), s * np.sin(h), c]); N = np.array([-np.sin(h), np.cos(h), 0])
        r = Rotation.from_matrix(np.stack([T, N, np.cross(T, N)], 1)).as_quat(); q[3 * M + 3:3 * M + 7] = np.r_[r[3], r[:3]]
        q[3 * M + 7:] = p[3 * M + 7:] * scale + org
        # depth is u * cot(a), a straight ramp: the error is the difference of two ramps
        e = np.sqrt(((c / s - x / np.sqrt(1 - x * x)) ** 2 * (1 - x * x)).mean() / 12)
        out.append(Solution(q, M, float(rms), 1 / count, float(e), bool(rms <= goal), kind))
    return sorted(out, key=lambda a: a.expected_error)


def _reverse(p, M):
    """The same curve traversed from its other end."""
    from scipy.spatial.transform import Rotation
    s, X, T, kt = curve(p, M, 128 * M); q = p[3 * M + 3:3 * M + 7]
    F = _frame_end(p, M) * [-1, 1, -1]; q = Rotation.from_matrix(F).as_quat()
    return np.r_[p[:M + 1][::-1], p[M + 1:2 * M + 2][::-1], p[2 * M + 2:3 * M + 2][::-1], p[3 * M + 2], q[3], q[:3], X[-1, :2]]


def _frame_end(p, M):
    """end tangent from the integrator, end normal from the last tangent change (exact Frenet integration)"""
    from scipy.spatial.transform import Rotation
    q = p[3 * M + 3:3 * M + 7]; F = Rotation.from_quat(np.r_[q[1:], q[0]]).as_matrix()
    w = np.exp(p[2 * M + 2:3 * M + 2]); w /= w.sum(); k, t = p[:M + 1], p[M + 1:2 * M + 2]
    for i in range(M):
        n = 400; m = (np.arange(n) + 0.5) / n; h = w[i] / n
        v = np.stack([t[i] + m * (t[i + 1] - t[i]), 0 * m, k[i] + m * (k[i + 1] - k[i])], 1) * h
        for R in Rotation.from_rotvec(v).as_matrix(): F = F @ R
    return F


def _sequential(pb, starts, max_segments, rng):
    """Identify the first spiral on a prefix, find where it stops fitting (the joint), extend, repeat."""
    g = pb.goal; ok = lambda r: len(r) and r[0] <= g
    front = []
    for f in (0.75, 0.55, 0.4, 0.3, 0.2, 0.14):
        seg = pb.sm[pb.u <= f + 1e-9]
        if len(seg) < 10: break
        P, r = pb.solve(_starts(seg, starts, rng), 1, f)
        if ok(r): front += [(p, f) for p in P[r <= g]]
        if len(front) >= pb.beam or (front and f < 0.35): break
    M = 1; done = []
    while front and M <= max_segments:
        far = []
        for p, f in front[:2 * pb.beam]:                  # longest prefix this solution explains
            lo, hi, q = f, 1.0, p; trial = 1.0
            for _ in range(8):
                c, r = pb.fit(np.array([_stretch(q, M, trial / lo)]), M, 1, 60, trial)
                if r[0] <= g: q, lo = c[0], trial
                else: hi = trial
                if lo >= 1 or hi - lo < 0.01: break
                trial = (lo + hi) / 2
            far.append((lo, q))
        far.sort(key=lambda a: -a[0])
        if far[0][0] >= 1: done += [(q, M) for lo, q in far if lo >= 1]; break
        if M == max_segments: break
        nxt = []
        for lo, q in far[:pb.beam]:
            for step in (0.35, 0.2, 0.1):
                f = min(1.0, lo + step)
                # the new part may be foreshortened: its 3D length is at least its projected length
                C = [_extend(q, M, 1 + (f / lo - 1) * (1 + (j % 4) * rng.exponential(0.7)),
                             rng.normal(size=2) * (j > 0) * (3 if j % 2 else 10 * (f - lo) / f)) for j in range(32)]
                P, r = pb.solve(np.array(C), M + 1, f)
                if ok(r): nxt += [(f, p) for p in P[r <= g]]; break
        nxt.sort(key=lambda a: -a[0]); front = [(p, f) for f, p in nxt]
        if not front: done += [(_extend(q, M, 1 / lo, (0, 0)), M + 1) for lo, q in far[:3]]
        M += 1
    return done


def _stretch(p, M, ratio):
    """Continue the last segment with the same slopes so that the length grows by `ratio`."""
    if ratio <= 1: return p
    k, t, w, rest = p[:M + 1].copy(), p[M + 1:2 * M + 2].copy(), np.exp(p[2 * M + 2:3 * M + 2]), p[3 * M + 2:].copy()
    w /= w.sum(); a = (ratio - 1) / w[-1]
    k[-1] += a * (k[-1] - k[-2]); t[-1] += a * (t[-1] - t[-2]); w[-1] += ratio - 1; rest[0] += np.log(ratio)
    return np.r_[k * ratio, t * ratio, np.log(w / w.mean()), rest]
