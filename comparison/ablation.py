"""ablation.py : the new solver on the exact 2-3 segment curves of the fresh evaluation without its segment-by-segment search"""
import pool, sys
def job(i):
    import common as C, euler3d, time, fresh_curves as F
    Q, G, K, m = F.curve('piecewise', i); euler3d._sequential = lambda *a: []; t = time.time(); s = euler3d.reconstruct(Q, tol=1e-7, max_segments=4, points_used=200)[0]; t = time.time() - t; _, X, _, kt = s.sample(1000); r = C.score(X, kt, G, K, Q)
    return [dict(i=i, e3d=r['e3d'], shape=r['shape'], converged=int(s.converged), segments=s.segments, time=t)]
if __name__ == '__main__': pool.run(job, range(100), 'extra/ablation.csv', 'i e3d shape converged segments time'.split())
