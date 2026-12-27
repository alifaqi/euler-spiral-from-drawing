"""side.py priors|frechet : side checks on curves of the fresh evaluation, written to fresh/. See PROTOCOL.md."""
import pool, sys, time, os, json
W = {'half PRIOR_STD': ('PRIOR_STD', .5), 'double PRIOR_STD': ('PRIOR_STD', 2), 'half LEN_STD': ('LEN_STD', .5), 'double LEN_STD': ('LEN_STD', 2), 'half FRACTION_STD': ('FRACTION_STD', .5), 'double FRACTION_STD': ('FRACTION_STD', 2)}
def priors(a):
    import common as C, euler3d, fresh_curves as F
    name, st, i = a; Q, G, K, true = F.curve(st, i); key, f = W[name]; old = getattr(euler3d, key); setattr(euler3d, key, old * f)
    try: t = time.time(); s = euler3d.reconstruct(Q, points_used=200, tol=1e-5, noise='auto', max_segments=4)[0]; t = time.time() - t
    finally: setattr(euler3d, key, old)
    _, X, _, kt = s.sample(1000); r = C.score(X, kt, G, K, Q)
    return [dict(variant=name, set=st, i=i, e3d=r['e3d'], shape=r['shape'], predicted=s.expected_error * 100, segments=s.segments, true_segments=true, converged=int(s.converged), ambiguous=s.ambiguous, time=t)]
def candidates(piece, T, force=False):
    """baseline2023._candidates with the discrete Frechet distance as threshold and ranking"""
    import ctypes, subprocess, numpy as np, baseline2023 as B
    d = os.path.dirname(os.path.abspath(__file__)); so = os.path.join(d, 'libfrechet.so')
    f = ctypes.CDLL(so).below_frechet; f.argtypes = [B._Fp, B._Ip, B._Fp, ctypes.c_int, ctypes.c_int, B._Fp, ctypes.c_float, B._Ip, B._Fp]
    P, D = B.database(); q = B.resample(piece, B.NB); L = np.linalg.norm(np.diff(piece, axis=0), axis=1).sum(); q = ((q - q.mean(0)) / L).astype(np.float32).ravel().copy()
    if B._K is None: B._I = np.argsort(D[:, 0]).astype(np.int32); B._K = np.ascontiguousarray(np.c_[D[:, :2], D[:, 30:32], D[:, -2:]][B._I])
    idx, fd = B._buf(len(P)); lim = T
    while True:
        m = f(B._K, B._I, D, len(P), B.NB, q, lim, idx, fd)
        if m >= B.N: break
        if not force: return None
        lim *= 1.5
    c = np.argpartition(fd[:m], B.N - 1)[:B.N]; c = c[np.argsort(fd[c])]; return idx[c].copy(), L
def frechet(a):
    import common as C, baseline2023 as B, fresh_curves as F, numpy as np
    st, i = a; Q, G, K, true = F.curve(st, i); C.load_db(); q = json.load(open('settings.json'))['2023']; rows = []; keep = B._candidates
    for metric, f in (('equal index', keep), ('Frechet', candidates)):
        B._candidates = f
        for name, T, j, u in [('2023 published T', .2, 'chain', None), ('2023 coarse', q['coarse']['T'], 'ends', q['coarse']['unit'])]:
            t = time.time(); X, kt, M, J = B.reconstruct2023(Q, T=T, join=j, unit=u, details=True); r = C.score(X, kt, G, K, Q)
            rows.append(dict(variant=metric, method=name, set=st, i=i, e3d=r['e3d'], shape=r['shape'], fit2d=r['fit2d'], segments=M, true_segments=true, time=time.time() - t))
    B._candidates = keep; return rows
if __name__ == '__main__':
    if sys.argv[1] == 'priors': pool.run(priors, [(w, s, i) for i in range(30) for w in W for s in ('one:0.001', 'piecewise:0.001')], 'fresh/priors.csv', 'variant set i e3d shape predicted segments true_segments converged ambiguous time'.split())
    else:
        import common, subprocess; common.load_db(); subprocess.check_call(['gcc', '-O3', '-march=native', '-shared', '-fPIC', 'frechet.c', '-o', 'libfrechet.so', '-lm'])
        pool.run(frechet, [(s, i) for s in ('one', 'piecewise', 'helix', 'spline') for i in range(20)], 'fresh/frechet.csv', 'variant method set i e3d shape fit2d segments true_segments time'.split())
