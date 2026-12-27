"""Curves of the fresh evaluation. Every drawing has 200 points at equal steps of projected length, computed on the exact curve.
curve(set, i) with set = family or family:noise. No curve is used in two sets. The seed is taken from the frozen solver files,
so it could not be chosen after seeing results."""
import hashlib, os, numpy as np, experiments as E
from scipy.integrate import solve_ivp
_s = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'solver')
SEED = int(hashlib.sha256(b''.join(open(os.path.join(_s, f), 'rb').read() for f in ('euler3d.c', 'euler3d.py'))).hexdigest()[:8], 16)
N = 200; pi = np.pi
MAIN = ['one', 'piecewise', 'helix', 'spline']
HARD = ['near axis', 'short', 'fold', 'crossing', 'proportional', 'one sign change']
AMBIGUOUS = ['arc', 'flat spiral', 'flat piecewise', 'line']

def points(kn, k, t, F, s):
    """positions at the arc lengths s: Frenet equations with DOP853, no interpolation on chords"""
    def f(x, y): a, b = np.interp(x, kn, k), np.interp(x, kn, t); T, U, B = y[3:6], y[6:9], y[9:12]; return np.r_[T, a * U, -a * T + b * B, -b * U]
    y = np.r_[0, 0, 0, F[:, 0], F[:, 1], F[:, 2]]; out = np.empty((len(s), 3))
    for a, b in zip(kn[:-1], kn[1:]):
        m = (s >= a) & (s < b); r = solve_ivp(f, (a, b), y, 'DOP853', np.r_[s[m], b], rtol=1e-12, atol=1e-13); out[m] = r.y[:3, :-1].T; y = r.y[:, -1]
    out[s >= kn[-1]] = y[:3]; return out

def look_along(v, F, off, g):
    """frame F turned so that the direction v (in the coordinates of F's world) makes the angle off with the view direction"""
    z = v / np.linalg.norm(v); p = np.cross(z, g.normal(size=3)); p /= np.linalg.norm(p); z = np.cos(off) * z + np.sin(off) * p
    x = np.cross(z, g.normal(size=3)); x /= np.linalg.norm(x); return np.stack([x, np.cross(z, x), z]) @ F

def scaled(g, kn, v, lo, hi): return v * g.uniform(lo, hi) / E.turning(kn, v)
def crosses(D):
    P = D[::50, :2]; A, B = P[:-1], P[1:]; c = lambda a, b, p: (b[..., 0] - a[..., 0]) * (p[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (p[..., 0] - a[..., 0])
    a, b, p, q = A[:, None], B[:, None], A[None], B[None]; X = (c(a, b, p) * c(a, b, q) < 0) & (c(p, q, a) * c(p, q, b) < 0); return np.triu(X, 2).any()

def spiral(g, fam, i):
    """knots, curvature and torsion at the knots, first frame; length 10"""
    kn = np.array([0, 10.]); F = E.rot(g); same = lambda: g.uniform(.1, 1, 2); change = lambda: np.array([-1, 1]) * g.choice([-1, 1]) * g.uniform(.2, 1, 2)
    if fam in ('one', 'crossing', 'fold', 'short'): k, t = (change(), change()) if i % 2 == 0 else (same(), same())
    if fam == 'one sign change': k, t = (change(), same()) if i % 2 == 0 else (same(), change())
    if fam == 'piecewise': M = g.integers(2, 4); w = g.uniform(.6, 1.4, M); kn = np.r_[0, np.cumsum(w) / w.sum()] * 10; k, t = g.uniform(-1, 1, M + 1), g.uniform(-1, 1, M + 1)
    if fam == 'helix': k = np.ones(2); t = g.choice([-1, 1]) * np.ones(2); return kn, k * g.uniform(pi / 2, 5 * pi) / 10, t * g.uniform(pi / 4, 2 * pi) / 10, F
    if fam == 'short': return kn, scaled(g, kn, k, pi / 8, pi / 2), scaled(g, kn, t, pi / 16, pi / 2), F
    if fam in ('proportional', 'near axis') + tuple(AMBIGUOUS):
        if fam == 'flat piecewise': kn = np.array([0, g.uniform(3, 7), 10.]); k = g.uniform(-1, 1, 3)
        elif fam == 'arc': k = np.ones(2)
        else: k = change() if i % 2 == 0 and fam != 'line' else same()
        k = scaled(g, kn, k, *((pi / 4, 3 * pi / 4) if fam == 'line' else (pi / 2, 3 * pi)))
        if fam == 'line':                                 # a flat curve seen edge-on, without reversal
            t = np.linspace(0, 10, 2001); h = np.concatenate([[0], np.cumsum((np.interp(t[1:], kn, k) + np.interp(t[:-1], kn, k)) / 2 * .005)]); m = -(h.max() + h.min()) / 2; a = g.uniform(0, 2 * pi)
            R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]); return kn, k, 0 * k, R @ np.stack([[np.cos(m), 0, np.sin(m)], [-np.sin(m), 0, np.cos(m)], [0, -1, 0]], 1)
        if fam == 'proportional': return kn, k, k / g.uniform(2, 50), F
        c = np.cos(g.uniform(np.radians(20), np.radians(70))) if fam == 'near axis' else g.uniform(.1, .9)     # angle between tangent and axis
        s = np.sqrt(1 - c * c); off = np.radians(np.exp(g.uniform(0, np.log(10)))) if fam == 'near axis' else 0
        return kn, k, k * c / s, look_along(c * F[:, 0] + s * F[:, 2], F, off, g)
    k, t = scaled(g, kn, k, pi / 2, 3 * pi), scaled(g, kn, t, pi / 4, 2 * pi)
    if fam == 'fold':                                     # seen along a tangent (even i) or 1 degree beside it (odd i)
        D = points(kn, k, t, F, np.r_[0, g.uniform(2, 8) + np.array([-1e-3, 1e-3]), 10]); F = look_along(D[2] - D[1], F, np.radians(i % 2), g)
    return kn, k, t, F

def curve(st, i):
    """drawing (200 points), 3D curve (600 points), its curvature and torsion, number of segments (0: not a spiral)"""
    fam, _, sig = st.partition(':'); key = [SEED, int(hashlib.sha256(st.encode()).hexdigest()[:8], 16), i]; g = np.random.default_rng(key)
    if fam == 'spline': G, K = E.spline3d(g, 20001); Q = E.resample(G[:, :2], N); G, K = G[np.linspace(0, 20000, 600).round().astype(int)], K[np.linspace(0, 20000, 600).round().astype(int)]; m = 0
    else:
        while True:
            c = spiral(g, fam, i); D, _ = E.truth(*c, n=20001)
            if fam != 'crossing' or crosses(D): break
        u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(D[:, :2], axis=0), axis=1))]; m = len(c[0]) - 1
        Q = points(*c, np.interp(np.linspace(0, u[-1], N), u, np.linspace(0, 10, 20001)))[:, :2]; G, K = E.truth(*c)
    if sig: Q = Q + np.random.default_rng(key + [1]).normal(size=Q.shape) * float(sig) * np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()
    return Q, G, K, m
