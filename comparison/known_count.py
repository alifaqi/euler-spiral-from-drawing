"""known_count.py : the new solver when it is told the true number of segments (noisy test curves)"""
import pool, time
def job(a):
    import common as C, numpy as np, euler3d; from compare import SEED
    st, i = a; fam = st.split(':')[0]; Q, G, K = C.curve(SEED, st, i); m = 1 if fam != 'piecewise' else int(np.random.default_rng([SEED, 2, i]).integers(2, 4))
    t = time.time(); s = euler3d.reconstruct(Q, tol=1e-5, noise='auto', segments=m)[0]; t = time.time() - t; _, X, _, kt = s.sample(1000); r = C.score(X, kt, G, K, Q)
    return [dict(set=st, i=i, e3d=r['e3d'], shape=r['shape'], fit2d=r['fit2d'], segments=s.segments, true_segments=m, predicted=s.expected_error * 100, converged=int(s.converged), time=t)]
import os
if __name__ == "__main__":
    os.makedirs("extra", exist_ok=True)
    pool.run(job, [('piecewise:0.001', i) for i in range(40)] + [(f'{f}:{n}', i) for n in ('0.0001', '0.001', '0.003', '0.01') for f in ('sign', 'positive') for i in range(30)], 'extra/known_count.csv', 'set i e3d shape fit2d segments true_segments predicted converged time'.split())
