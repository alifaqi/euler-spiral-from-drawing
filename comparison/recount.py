"""recount.py main|piecewise|smooth|cusp : reruns of the fresh evaluation after its publication, with the parameters of every result.
main: the noisy sets with the corrected count of points matched in the wrong order. piecewise: exact drawings, with the errors of the joint
positions (% of the drawing length). smooth: only the points of the second stage are smoothed; first-stage copy, scale, noise level and
acceptance are those of the raw run. cusp: views exactly along a tangent. The stored results in fresh/ are not touched."""
import pool, sys, time, json, os
COLS = 'set i variant e3d shape fit2d predicted segments true_segments converged ambiguous out_of_order out_of_order_before joint_max joint_mean min_speed params time'.split()
def job(a):
    import numpy as np, common as C, experiments as E, euler3d, fresh_curves as F
    var, st, i = a; true = None; fam = st.split(':')[0]; extra = {}; rec = []; P0 = euler3d._Problem; keep = F.spiral, F.look_along
    def spiral(*q): rec.append(keep[0](*q)); return rec[-1]
    F.spiral = spiral
    if var == 'exact tangent':                            # the tangent from the integration instead of a secant of length 0.002
        def look(v, fr, off, g):
            return keep[1](tangent(sys._getframe(1).f_locals), fr, off, g)
        def tangent(f):
            from scipy.integrate import solve_ivp
            kn, k, t, fr = f['kn'], f['k'], f['t'], f['F']; s0 = position[0]
            def fn(x, y): p, q = np.interp(x, kn, k), np.interp(x, kn, t); T, U, B = y[:3], y[3:6], y[6:]; return np.r_[p * U, -p * T + q * B, -q * U]
            return solve_ivp(fn, (0, s0), np.r_[fr[:, 0], fr[:, 1], fr[:, 2]], 'DOP853', rtol=1e-13, atol=1e-14).y[:3, -1]
        position = [None]; pts = F.points
        def points(kn, k, t, fr, s):
            if len(s) == 4: position[0] = (s[1] + s[2]) / 2
            return pts(kn, k, t, fr, s)
        F.look_along, F.points = look, points
    try: Q, G, K, true = F.curve(st, i)
    finally:
        F.spiral, F.look_along = keep
        if var == 'exact tangent': F.points = pts
    seen = []
    class Problem(P0):
        def __init__(self, Q, sm, *q): super().__init__(sm if var == 'second stage smoothed' else Q, sm, *q)
        def out_of_order(self, p, M):
            r = np.zeros(2 * len(self.Q) + 80); n = len(self.Q); euler3d._c.set_prior(0, 0, 0, 1.0); euler3d._c.residuals(np.ascontiguousarray(p), M, self.Q, self.u, n, 1, r)
            seen.append(int((np.diff(self.u + r[n + 2:2 * n + 2]) < -1e-9).sum())); return super().out_of_order(p, M)
    euler3d._Problem = Problem; t = time.time()
    try: s = euler3d.reconstruct(Q, points_used=200, max_segments=4, **(dict(tol=1e-5, noise='auto') if ':' in st else dict(tol=1e-7)))[0]
    finally: euler3d._Problem = P0
    t = time.time() - t; _, X, T, kt = s.sample(1000); r = C.score(X, kt, G, K, Q); M = s.segments; kn, k, tt, fr = rec[-1]
    def cumulative(X): return np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[:, :2], axis=0), axis=1))]
    if len(kn) > 2 and M == len(kn) - 1:                  # joints, as positions along the drawing
        D, _ = E.truth(kn, k, tt, fr, n=20001); u = cumulative(D); a = np.interp(kn[1:-1], np.linspace(0, 10, 20001), u) / u[-1]
        x = s.sample(20000); v = cumulative(x[1]); w = np.exp(s.params[2 * M + 2:3 * M + 2]); b = np.interp(np.cumsum(w)[:-1] / w.sum() * x[0][-1], x[0], v) / v[-1]
        extra = dict(joint_max=abs(a - b).max() * 100, joint_mean=abs(a - b).mean() * 100)
    if fam == 'fold': D, _ = E.truth(kn, k, tt, fr, n=20001); from_s = np.linalg.norm(np.diff(D[:, :2], axis=0), axis=1) / 5e-4; extra['min_speed'] = from_s.min()
    return [dict(set=st, i=i, variant=var, e3d=r['e3d'], shape=r['shape'], fit2d=r['fit2d'], predicted=s.expected_error * 100, segments=M, true_segments=true, converged=int(s.converged), ambiguous=s.ambiguous,
                 out_of_order=s.out_of_order, out_of_order_before=seen[0] if seen else '', params=json.dumps(s.params.tolist()), time=t, **extra)]
JOBS = dict(
    main=[('as published', s, i) for s, n in (('one:0.001', 100), ('helix:0.001', 40), ('one:0.01', 60), ('helix:0.01', 40), ('piecewise:0.001', 100), ('one:0.0001', 60), ('one:0.003', 60), ('helix:0.003', 40)) for i in range(n)],
    piecewise=[('as published', 'piecewise', i) for i in range(100)],
    smooth=[('second stage smoothed', s, i) for s, n in (('one:0.003', 60), ('helix:0.003', 40), ('piecewise:0.001', 40)) for i in range(n)],
    cusp=[(v, s, i) for v in ('as published', 'exact tangent') for s in ('fold', 'fold:0.001') for i in range(0, 30, 2)])
if __name__ == '__main__': os.makedirs('recount', exist_ok=True); pool.run(job, JOBS[sys.argv[1]], f'recount/{sys.argv[1]}.csv', COLS)
