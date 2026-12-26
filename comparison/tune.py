"""tune.py <method> : parameter grids on curves with seed 777 (never used for testing)"""
import pool, sys, itertools, time
def job(a):
    import common as C, numpy as np, experiments as E, euler3d
    from freeform_thesis import reconstruct_freeform; from baseline2023 import reconstruct2023; from helix2016 import reconstruct_helix
    me, st, i = a; Q0, G, K = C.curve(777, st, i); noise = ':' in st; Qs = euler3d._smooth(Q0, 1) if noise else Q0; rows = []
    def add(p, f):
        t = time.time()
        try: z = f()
        except np.linalg.LinAlgError: z = None
        r = C.score(z[0], z[1], G, K, Q0) if z is not None else dict(e3d=np.nan, shape=np.nan, fit2d=np.nan)
        rows.append(dict(method=me, set=st, i=i, params=p, e3d=r['e3d'], shape=r['shape'], fit2d=r['fit2d'], time=time.time() - t))
    if me == '2023':
        C.load_db()
        # first grid (tuning/2023_first_grid.csv) varied T and join at the unit of the test curves; join hardly mattered
        for T, us in ((.2, (30,)), (.1, (10, 30, 100)), (.05, (10, 30, 100, 1000)), (.035, (10, 30, 100, 1000)), (.025, (10, 30, 100, 1000)), (.018, (100, 1000))):
            for u in us: add(f'T={T} unit={u}', lambda: reconstruct2023(Qs, T=T, join='ends', unit=u))
    if me == 'free':
        # the first grid had its best values on the edge rmin .02, rmax .3 (tuning/free_first_grid.csv),
        # the second (free_second_grid.csv) at rmax .15, hence this one
        qs = ((3, 50),) if not noise else ((3, 50), (6, 50))
        for (q, n), d, sp in itertools.product(qs, (.98, .99, .995), ('log',)):
            for lo, hi in itertools.product((.01, .02), (.06, .1, .15)): add(f'fixed {lo} {hi} d={d} {sp} n={n} q={q}', lambda: reconstruct_freeform(Qs, lo, hi, d, n, 30, q, sp))
    if me == 'helix':
        for s, P in (('raw', Q0), ('smooth', Qs)) if noise else (('raw', Q0),):
            for ref in (False, True): add(f'{s} refine={ref}', lambda: reconstruct_helix(P, refine=ref))
    return rows
if __name__ == '__main__':
    me = sys.argv[1]; n = int(sys.argv[2])
    if me == '2023':
        import common; common.load_db()
    sets = ['helix', 'helix:0.001', 'helix:0.01'] if me == 'helix' else ['sign', 'positive', 'piecewise', 'spline', 'sign:0.003', 'positive:0.003', 'piecewise:0.001'] + (['helix', 'helix:0.003'] if me == 'free' else [])
    pool.run(job, [(me, s, i) for i in range(n) for s in sets], f'tuning/{me}.csv', 'method set i params e3d shape fit2d time'.split())
