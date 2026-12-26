"""compare.py new|2023|free <out.csv> <set>/<count>... : all methods on test curves (seed 20270105, not used for the solver or for tuning).
hand strokes: set name 'hand'. Settings of the older methods come from tuning/ (see README)."""
import pool, sys, time, json
COLS = 'set i method e3d shape tilt fit2d d_p d_c d_t segments joints jump_T jump_k jump_t rough predicted prob converged ambiguous best_e3d best_shape time'.split()
SEED = 20270105
P = json.load(open('settings.json'))

def rough(X, L):
    """largest change of direction (degrees) over 0.5 % of the curve length, minus what the median curvature explains:
    a corner shows up at its full angle, a smooth curve gives a small number"""
    import numpy as np, euler3d
    Y = euler3d.resample(X, 2001)[::10]; d = np.diff(Y, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]
    a = np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(np.diff(d, axis=0), axis=1) / 2, 0, 1))); return a.max() - np.median(a)

def job(a):
    import common as C, numpy as np, experiments as E, euler3d
    from freeform_thesis import reconstruct_freeform; from baseline2023 import reconstruct2023; from helix2016 import reconstruct_helix
    part, st, i = a; rows = []; hand = st == 'hand'; noise = ':' in st; fam = st.split(':')[0]
    if hand: Q0 = E.freeform(np.random.default_rng([SEED, 50, i])); G = K = None
    else: Q0, G, K = C.curve(SEED, st, i)
    Qs = euler3d._smooth(Q0, 1) if noise else Q0; L = np.linalg.norm(np.diff(Qs, axis=0), axis=1).sum(); key = 'noise' if noise else 'clean'
    def add(me, X, kt, t, **kw):
        if X is None: rows.append(dict(set=st, i=i, method=me, time=t)); return
        r = dict(fit2d=E.dist2d(Q0, X)) if hand else C.score(X, kt, G, K, Q0)
        rows.append(dict(set=st, i=i, method=me, time=t, rough=rough(X, L), **{k: v for k, v in r.items() if k in COLS}, **kw))
    def new(name, **kw):
        t = time.time(); S = euler3d.reconstruct(Q0, **kw); t = time.time() - t; s = S[0]
        z = [x.sample(1000) for x in S]; sc = [] if hand else [C.score(x[1], x[3], G, K, Q0) for x in z]
        add(name, z[0][1], z[0][3], t, segments=s.segments, joints=s.segments - 1, jump_T=0, jump_k=0, jump_t=0, predicted=s.expected_error * 100, prob=s.probability,
            converged=int(s.converged), ambiguous=s.ambiguous, **({} if hand else dict(best_e3d=min(x['e3d'] for x in sc), best_shape=min(x['shape'] for x in sc))))
    if part == 'free':
        f = dict(P['free'][key]); lo, hi = f.pop('rmin'), f.pop('rmax'); t = time.time(); z = reconstruct_freeform(Qs, lo, hi, **f); add('thesis free-form', *(z or (None, None)), time.time() - t); return rows
    if part == '2023':
        C.load_db(); q = P['2023']
        for name, T, j, u in [('2023 published T', .2, 'chain', None), ('2023 coarse', q['coarse']['T'], 'ends', q['coarse']['unit']), ('2023 fine', q['fine']['T'], 'ends', q['fine']['unit'])]:
            t = time.time(); X, kt, M, J = reconstruct2023(Qs, T=T, join=j, unit=u, details=True); t = time.time() - t; J = J.max(0) if len(J) else [0, 0, 0]
            add(name, X, kt, t, segments=M, joints=M - 1, jump_T=J[0], jump_k=J[1], jump_t=J[2])
        return rows
    if hand: new('new', tol=2e-3)
    elif noise: new('new', tol=1e-5, noise='auto', max_segments=4)
    elif fam == 'spline': new('new', tol=5e-4)
    else: new('new', tol=1e-7, max_segments=4)
    if not hand: r = E.flat(Qs, G, K); add('flat', np.c_[Qs, 0 * Qs[:, 0]], np.c_[np.full(len(Qs), r['d_c']) * 0, 0 * Qs[:, 0]], 0, segments=0)
    if fam == 'helix':
        for name, ref in (('2016 helix', False), ('2016 helix, refined', True)):
            t = time.time(); X, kt, _ = reconstruct_helix(Q0 if P['helix'][key] == 'raw' else Qs, refine=ref); add(name, X, kt, time.time() - t)
    return rows

if __name__ == '__main__':
    if sys.argv[1] == '2023': import common; common.load_db()
    pool.run(job, [(sys.argv[1], s.split('/')[0], i) for s in sys.argv[3:] for i in range(int(s.split('/')[1]))], sys.argv[2], COLS)
