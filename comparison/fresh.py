"""fresh.py new|2023|free|raw|smooth <out.csv> <set>/<count>... : the frozen evaluation, see PROTOCOL.md. Errors in % of the 3D curve length.
raw: older methods on the raw noisy drawing. smooth: the new solver on the smoothed one."""
import pool, sys, time, json, os
COLS = 'set i method e3d shape tilt fit2d d_p d_c d_t true_segments segments joints jump_T jump_k jump_t rough predicted prob converged ambiguous n_solutions best_e3d best_shape out_of_order max_coefficient time'.split()
P = json.load(open('settings.json'))
def job(a):
    import numpy as np, common as C, experiments as E, euler3d, fresh_curves as F
    from compare import rough
    part, st, i = a; Q0, G, K, true = F.curve(st, i); noise = ':' in st; fam = st.split(':')[0]; rows = []; key = 'noise' if noise else 'clean'
    Qs = euler3d._smooth(Q0, 1) if noise and part != 'raw' else Q0; L = np.linalg.norm(np.diff(Qs, axis=0), axis=1).sum()
    def add(me, X, kt, t, **kw):
        r = {} if X is None else dict(C.score(X, kt, G, K, Q0), rough=rough(X, L))
        rows.append(dict(set=st, i=i, method=me, true_segments=true, time=t, **{k: v for k, v in r.items() if k in COLS}, **kw))
    def helix():
        from helix2016 import reconstruct_helix
        for name, ref in (('2016 helix', False), ('2016 helix, refined', True)):
            t = time.time(); X, kt, _ = reconstruct_helix(Qs, refine=ref); add(name, X, kt, time.time() - t)
    def free():
        from freeform_thesis import reconstruct_freeform
        f = dict(P['free'][key]); lo, hi = f.pop('rmin'), f.pop('rmax'); t = time.time(); z = reconstruct_freeform(Qs, lo, hi, **f); add('thesis free-form', *(z or (None, None)), time.time() - t)
    def old(fine=True):
        from baseline2023 import reconstruct2023
        C.load_db(); q = P['2023']
        for name, T, j, u in [('2023 published T', .2, 'chain', None), ('2023 coarse', q['coarse']['T'], 'ends', q['coarse']['unit']), ('2023 fine', q['fine']['T'], 'ends', q['fine']['unit'])]:
            t = time.time(); X, kt, M, J = reconstruct2023(Qs, T=T, join=j, unit=u, details=True); t = time.time() - t; J = J.max(0) if len(J) else [0, 0, 0]
            add(name, X, kt, t, segments=M, joints=M - 1, jump_T=J[0], jump_k=J[1], jump_t=J[2])
    def new(Q, name='new', **kw):
        t = time.time(); S = euler3d.reconstruct(Q, points_used=200, **kw); t = time.time() - t; s = S[0]; z = [x.sample(1000) for x in S]; sc = [C.score(x[1], x[3], G, K, Q0) for x in z]
        add(name, z[0][1], z[0][3], t, segments=s.segments, joints=s.segments - 1, jump_T=0, jump_k=0, jump_t=0, predicted=s.expected_error * 100, prob=s.probability, converged=int(s.converged), ambiguous=s.ambiguous,
            n_solutions=len(S), best_e3d=min(x['e3d'] for x in sc), best_shape=min(x['shape'] for x in sc), out_of_order=s.out_of_order, max_coefficient=abs(s.params[:2 * s.segments + 2]).max())
    if part == 'free': free()
    if part == '2023': old()
    if part == 'raw': free(); old(); fam == 'helix' and helix()
    if part == 'smooth': new(Qs, 'new, smoothed input', tol=1e-5, noise=float(st.split(':')[1]), max_segments=4)
    if part == 'new':
        new(Q0, **(dict(tol=5e-4) if fam == 'spline' else dict(tol=1e-5, noise='auto', max_segments=4) if noise else dict(tol=1e-7, max_segments=4)))
        r = E.flat(Qs, G, K); add('flat', np.c_[Qs, 0 * Qs[:, 0]], np.zeros((len(Qs), 2)), 0, segments=0)
        if fam == 'helix': helix()
    return rows
if __name__ == '__main__':
    if sys.argv[1] in ('2023', 'raw'): import common; common.load_db()
    os.makedirs('fresh', exist_ok=True)
    pool.run(job, [(sys.argv[1], s.rsplit('/', 1)[0], i) for s in sys.argv[3:] for i in range(int(s.rsplit('/', 1)[1]))], sys.argv[2], COLS)
