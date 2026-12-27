"""known_count.py : the new solver when it is told the true number of segments (noisy curves of the fresh evaluation)"""
import pool, time
def job(a):
    import common as C, euler3d, fresh_curves as F
    st, i = a; Q, G, K, m = F.curve(st, i)
    t = time.time(); s = euler3d.reconstruct(Q, tol=1e-5, noise='auto', segments=m)[0]; t = time.time() - t; _, X, _, kt = s.sample(1000); r = C.score(X, kt, G, K, Q)
    return [dict(set=st, i=i, e3d=r['e3d'], shape=r['shape'], fit2d=r['fit2d'], segments=s.segments, true_segments=m, predicted=s.expected_error * 100, converged=int(s.converged), time=t)]
import os
if __name__ == "__main__":
    os.makedirs("extra", exist_ok=True)
    pool.run(job, [(f, i) for f in ('piecewise:0.001', 'one:0.001') for i in range(100)], 'extra/known_count.csv', 'set i e3d shape fit2d segments true_segments predicted converged time'.split())
