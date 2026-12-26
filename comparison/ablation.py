"""ablation.py : the new solver on the piecewise test curves without its segment-by-segment search"""
import pool, sys
def job(i):
    import common as C, euler3d, time; from compare import SEED
    Q, G, K = C.curve(SEED, 'piecewise', i); euler3d._sequential = lambda *a: []; t = time.time(); s = euler3d.reconstruct(Q, tol=1e-7, max_segments=4)[0]; t = time.time() - t; _, X, _, kt = s.sample(1000); r = C.score(X, kt, G, K, Q)
    return [dict(i=i, e3d=r['e3d'], shape=r['shape'], converged=int(s.converged), segments=s.segments, time=t)]
if __name__ == '__main__': pool.run(job, range(100), 'ablation.csv', 'i e3d shape converged segments time'.split())
