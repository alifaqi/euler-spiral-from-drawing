"""Approximate reimplementation of Fakih, Cordier & Maillot, IJCSEIT 13(5), 2023.

From the paper: 1,400,832 segments of 30 points, tangent turning in [pi/4, pi], random rotations,
N=350, T=0.2, halving segmentation, junction loss on k, k', t, t', T, N with unit weights,
shortest path over candidates, joining and resampling.
Not stated there and chosen here: torsion range, centroid alignment, projected length as the unit,
exhaustive search in place of the K-d tree (exact, so never worse), N nearest candidates by mean
squared distance, and pointwise maximum distance as an upper bound of the Frechet distance.
join='chain' puts the pieces end to end. join='ends' (added 2026-12-26) also scales and turns each piece in the plane so that
its ends fall on the split points of the drawing, closer to the paper's "extremities intersect at the same location".
"""
import numpy as np
from euler3d import _c, resample, curve
NB, N, T = 30, 350, 0.2
_db = None
import ctypes, os, subprocess
_so = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libscan.so')
if not os.path.exists(_so): subprocess.check_call(['gcc', '-O3', '-march=native', '-ffast-math', '-shared', '-fPIC', _so[:-10] + 'scan_fast.c', '-o', _so, '-lm'])
_s = ctypes.CDLL(_so); _K = _I = None
_Fp, _Ip = np.ctypeslib.ndpointer(np.float32, flags='C'), np.ctypeslib.ndpointer(np.int32, flags='C')
for _f in (_s.below, _s.within): _f.argtypes = [_Fp, _Ip, _Fp, ctypes.c_int, ctypes.c_int, _Fp, ctypes.c_float, _Ip, _Fp, ctypes.c_int]
def database(n=1_400_832, seed=11):
    global _db
    if _db is None:
        g = np.random.default_rng(seed); P = np.zeros((n, 12))
        k = g.uniform(-1, 1, (n, 2)); a, b = k.T
        same = a * b >= 0
        turn = np.where(same, abs(a + b) / 2, (a * a + b * b) / (2 * abs(a - b) + 1e-12))
        P[:, 0:2] = k * (g.uniform(np.pi / 4, np.pi, n) / turn)[:, None]
        P[:, 2:4] = g.uniform(-2 * np.pi, 2 * np.pi, (n, 2))
        q = g.normal(size=(n, 4)); P[:, 6:10] = q / np.linalg.norm(q, axis=1)[:, None]
        D = np.zeros((n, 2 * NB), np.float32); _c.library(P, n, NB, D); _db = P, D
    return _db

_b = None
def _buf(n):
    global _b
    if _b is None: _b = np.zeros(n, np.int32), np.zeros(n, np.float32)
    return _b

def _candidates(piece, T, force=False):
    P, D = database(); q = resample(piece, NB); L = np.linalg.norm(np.diff(piece, axis=0), axis=1).sum()
    q = ((q - q.mean(0)) / L).astype(np.float32).ravel().copy()
    global _K, _I
    if _K is None:
        _I = np.argsort(D[:, 0]).astype(np.int32); _K = np.ascontiguousarray(np.c_[D[:, :2], D[:, NB // 2 * 2:NB // 2 * 2 + 2], D[:, -2:]][_I])
    n = len(P); idx, ms = _buf(n)
    m = _s.below(_K, _I, D, n, NB, q, T, idx, ms, n)
    if m < N:
        if not force: return None
        lim = 1e-5                  # shortest piece reached: take the N nearest (not in the paper)
        while True:
            m = _s.within(_K, _I, D, n, NB, q, lim, idx, ms, n)
            if m >= N: break
            lim *= 3
    c = np.argpartition(ms[:m], N - 1)[:N]; c = c[np.argsort(ms[c])]
    return idx[c].copy(), L

def reconstruct2023(Q, n=200, T=T, join='chain', unit=None, details=False):
    """returns xyz (n,3), (k,t) at the same samples, number of segments; details: also the jumps at the joints"""
    P, D = database(); Q = resample(Q, 400); v1, segs, cut = 0, [], [0]
    while v1 < len(Q) - 1:
        v2 = len(Q) - 1
        while True:
            c = _candidates(Q[v1:v2 + 1], T)
            if c is not None or v2 - v1 < 8: break
            v2 = v1 + (v2 - v1) // 2
        if c is None: c = _candidates(Q[v1:v2 + 1], T, True)
        segs.append(c); v1 = v2; cut.append(v2)
    info = []
    for c, L in segs:
        W = []
        for i in c:
            _, X, Tn, kt = curve(P[i], 1, 40); f = L / np.linalg.norm(np.diff(X[:, :2], axis=0), axis=1).sum()
            dT = (Tn[1] - Tn[0]), (Tn[-1] - Tn[-2])
            nrm = [d / (np.linalg.norm(d) + 1e-12) for d in dT]
            W.append((X * f, abs(kt[:, 0]) / f, kt[:, 1] / f, Tn[0], Tn[-1], nrm[0], nrm[1],
                      (kt[-1, 0] - kt[0, 0]) / f**2, (kt[-1, 1] - kt[0, 1]) / f**2))
        info.append(W)
    # the published loss adds curvature (1/length), its slope (1/length^2) and unit vectors with weight 1, so the unit of length
    # matters and is not stated: unit = length given to the whole drawing when the loss is computed (None: as it comes)
    v = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum() / unit if unit else 1.0; W8 = np.r_[v, v * v, v, v * v, np.ones(6)]
    cost = np.zeros(N); back = []
    for A, B in zip(info[:-1], info[1:]):
        g = lambda W, h: np.array([h(w) for w in W]).reshape(N, -1)
        a = np.hstack([g(A, lambda w: w[1][-1]), g(A, lambda w: w[7]), g(A, lambda w: w[2][-1]), g(A, lambda w: w[8]), g(A, lambda w: w[4]), g(A, lambda w: w[6])])
        b = np.hstack([g(B, lambda w: w[1][0]), g(B, lambda w: w[7]), g(B, lambda w: w[2][0]), g(B, lambda w: w[8]), g(B, lambda w: w[3]), g(B, lambda w: w[5])])
        a, b = a * W8, b * W8
        E = ((a[:, None] - b[None]) ** 2).sum(2) + cost[:, None]
        back.append(E.argmin(0)); cost = E.min(0)
    j = int(cost.argmin()); path = [j]
    for b in back[::-1]: j = int(b[j]); path.append(j)
    path = path[::-1]; X, k, t = [], [], []
    ends = []
    for i, (W, j) in enumerate(zip(info, path)):
        x, kk, tt, T0, T1 = W[j][:5]; x = x - x[0]
        if join == 'ends':
            want = Q[cut[i + 1]] - Q[cut[i]]; have = x[-1, :2]; z = complex(*want) / (complex(*have) + 1e-300)
            if 0.8 < abs(z) < 1.25 and abs(np.angle(z)) < 0.35:
                f = abs(z); c, d = z.real / f, z.imag / f; R = np.array([[c, d, 0], [-d, c, 0], [0, 0, 1]])
                x, kk, tt, T0, T1 = x @ R * f, kk / f, tt / f, T0 @ R, T1 @ R
            else: x = x + np.linspace(0, 1, len(x))[:, None] * np.r_[want - have, 0]     # nearly closed piece
        x = x + (X[-1][-1] if X else 0); o = 1 if X else 0; ends.append((T0, T1, kk[0], kk[-1], tt[0], tt[-1]))
        X.append(x[o:]); k.append(kk[o:]); t.append(tt[o:])
    X = np.vstack(X); X[:, :2] += Q.mean(0) - resample(X[:, :2], 200).mean(0)
    if join == 'ends': X[:, :2] += Q[0] - X[0, :2]
    A = np.c_[X, np.concatenate(k), np.concatenate(t)]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; g = np.linspace(0, s[-1], n)
    A = np.stack([np.interp(g, s, c) for c in A.T], 1)
    if not details: return A[:, :3], A[:, 3:], len(segs)
    J = [(np.degrees(np.arccos(np.clip(a[1] @ b[0], -1, 1))), abs(a[3] - b[2]) * s[-1], abs(a[5] - b[4]) * s[-1]) for a, b in zip(ends[:-1], ends[1:])]
    return A[:, :3], A[:, 3:], len(segs), np.array(J).reshape(-1, 3)
