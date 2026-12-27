"""fresh_summary.py : all numbers of the fresh evaluation from fresh/*.csv, see PROTOCOL.md"""
import csv, glob, os, collections, numpy as np
fl = lambda v: float(v) if v not in ('', None) else np.nan
R = collections.defaultdict(list)
for f in ('clean', 'noise', 'hard', 'ambiguous', 'spline', 'free', 'old', 'raw', 'smooth'):
    if os.path.exists(f'fresh/{f}.csv'):
        for r in csv.DictReader(open(f'fresh/{f}.csv')): R[r['set'], ('raw input: ' if f == 'raw' else '') + r['method']].append(r)
col = lambda q, k: np.array([fl(r[k]) for r in q])
sets = list(dict.fromkeys(s for s, _ in R))
print('position error: median | 90th percentile | worst | above 1 % | above 5 %; shape error: median | 90th percentile; seconds: median | largest')
for s in sets:
    print(f'\n== {s}')
    for (t, m), q in R.items():
        if t != s: continue
        e, h, c = col(q, 'e3d'), col(q, 'shape'), col(q, 'time'); bad = np.isnan(e); e = np.where(bad, np.inf, e); h = np.where(bad, np.inf, h)
        p = lambda x, a: np.percentile(x, a, method='linear' if np.isfinite(x).all() else 'higher')
        print(f'{m:32s} n={len(q):3d} fail {bad.sum()} | {np.median(e):9.3g} {p(e, 90):9.3g} {e.max():9.3g} {(e > 1).sum():4d} {(e > 5).sum():4d} | shape {np.median(h):9.3g} {p(h, 90):9.3g} | {np.median(c):5.1f} {c.max():6.1f}')
        if m.startswith('new'):
            g, w = col(q, 'segments'), col(q, 'true_segments'); a = np.array([r['ambiguous'] != '' for r in q]); v = col(q, 'converged') == 1; z = e / col(q, 'predicted'); o = col(q, 'out_of_order')
            print(f"     joints: missed in {(g < w).sum()}, extra in {((g > w) & (w > 0)).sum()} | flagged {a.sum()} {dict(collections.Counter(r['ambiguous'] for r in q if r['ambiguous']))} | not converged {(~v).sum()} | converged, not flagged and >1 %: {(v & ~a & (e > 1)).sum()}, >5 %: {(v & ~a & (e > 5)).sum()}"
                  f" | actual/predicted med {np.median(z):.2f} p90 {np.percentile(z, 90):.2f} max {z.max():.1f} | predicted med {np.median(col(q, 'predicted')):.3g} | out of order in {(o > 0).sum()} curves, {o.sum():.0f} of {199 * len(q)} pairs | coefficient above 60 in {(col(q, 'max_coefficient') > 60).sum()} | best of list med {np.median(col(q, 'best_e3d')):.3g}")
print('\n== predicted error as a filter: kept = predicted below the threshold; error rate = position error above 5 %')
noisy = {'one spiral, 0.1 %': ['one:0.001'], '2-3 segments, 0.1 %': ['piecewise:0.001'], 'both, 0.1 %': ['one:0.001', 'piecewise:0.001'], 'helix, 0.1 %': ['helix:0.001'], 'one spiral, 0.3 %': ['one:0.003'], 'one spiral, 1 %': ['one:0.01'], 'not a spiral': ['spline'], 'harder sets, 0.1 %': [s for s in sets if s in {r['set'] for r in csv.DictReader(open('fresh/hard.csv'))} and ':' in s]}
for name, S in noisy.items():
    q = [r for s in S for r in R[s, 'new']]; e, p = col(q, 'e3d'), col(q, 'predicted')
    if len(q): print(f'{name:22s} n={len(q)}', ' | '.join(f'<{t} %: kept {(p < t).sum()}, wrong {(e[p < t] > 5).sum()}; rest {(p >= t).sum()}, wrong {(e[p >= t] > 5).sum()}' for t in (1, 2, 5)))
if os.path.exists('fresh/priors.csv'):
    print('\n== prior widths, first 30 curves of each set, 0.1 % noise'); D = collections.defaultdict(dict)
    for r in csv.DictReader(open('fresh/priors.csv')): D[r['set'], r['variant']][int(r['i'])] = r
    for s in ('one:0.001', 'piecewise:0.001'): D[s, 'as published'] = {int(r['i']): r for r in R[s, 'new'] if int(r['i']) < 30}
    for (s, v), q in sorted(D.items()):
        b = D[s, 'as published']; q = [q[i] for i in sorted(q)]; b = [b[i] for i in sorted(b)][:len(q)]; e, z = col(q, 'e3d'), col(q, 'predicted')
        print(f"{s:16s} {v:20s} n={len(q)} position {np.median(e):.3g} p90 {np.percentile(e, 90):.3g} >5 %: {(e > 5).sum()} | predicted {np.median(z):.3g} | actual/predicted med {np.median(e / z):.2f} p90 {np.percentile(e / z, 90):.2f} | segment count changed in {(col(q, 'segments') != col(b, 'segments')).sum()} | error changed by >1 % of length in {(abs(e - col(b, 'e3d')) > 1).sum()}")
if os.path.exists('fresh/frechet.csv'):
    print('\n== 2023 method, matching distance'); D = collections.defaultdict(list)
    for r in csv.DictReader(open('fresh/frechet.csv')): D[r['set'], r['method'], r['variant']].append(r)
    for k, q in sorted(D.items()): e = col(q, 'e3d'); print(f"{' / '.join(k):50s} n={len(q)} position {np.median(e):.3g} p90 {np.percentile(e, 90):.3g} worst {e.max():.3g} | shape {np.median(col(q, 'shape')):.3g} | fit {np.median(col(q, 'fit2d')):.2g} | segments {np.median(col(q, 'segments')):.0f} | {np.median(col(q, 'time')):.1f} s")
