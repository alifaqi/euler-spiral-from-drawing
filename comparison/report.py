"""report.py : tables from results/*.csv. Position error (e3d) and shape error in % of curve length."""
import csv, glob, collections, numpy as np
R = [r for f in sorted(glob.glob('results/*.csv')) for r in csv.DictReader(open(f))]
fl = lambda v: float(v) if v not in ('', None) else np.nan
D = collections.defaultdict(dict)
for r in R: D[r['set'].replace('sign', 'one spiral').replace('positive', 'one spiral'), r['method']][r['set'], int(r['i'])] = r
order = ['one spiral', 'piecewise', 'helix', 'spline', 'one spiral:0.0001', 'one spiral:0.001', 'one spiral:0.003', 'one spiral:0.01', 'piecewise:0.001', 'helix:0.001', 'helix:0.003', 'helix:0.01', 'hand']
for st in order:
    ms = [m for s, m in D if s == st]; new = D.get((st, 'new'), {}); print(f'\n== {st}')
    for m in ms:
        q = D[st, m]; col = lambda k: np.array([fl(r[k]) for r in q.values()]); n = len(q)
        if st == 'hand':
            print(f"{m:22s} n={n} fit rms med {np.nanmedian(col('fit2d')):.3f} max {np.nanmax(col('fit2d')):.3f} | segments med {np.nanmedian(col('segments')):.0f} | tangent jump med {np.nanmedian(col('jump_T')):.1f} | curvature jump {np.nanmedian(col('jump_k')):.1f} | corner med {np.nanmedian(col('rough')):.1f} p90 {np.nanpercentile(col('rough'),90):.1f} | time {np.nanmedian(col('time')):.1f} | conv {np.nansum(col('converged')):.0f}"); continue
        e, s = col('e3d'), col('shape'); both = [k for k in q if k in new and fl(q[k]['e3d']) == fl(q[k]['e3d'])]
        w = np.mean([fl(new[k]['e3d']) < fl(q[k]['e3d']) for k in both]) * 100 if both else np.nan; ws = np.mean([fl(new[k]['shape']) < fl(q[k]['shape']) for k in both]) * 100 if both else np.nan
        o = f"{m:22s} n={n} fail {np.isnan(e).sum()} | position med {np.nanmedian(e):7.2g} mean {np.nanmean(e):6.3g} p90 {np.nanpercentile(e,90):6.3g} <1% {np.mean(e<1)*100:3.0f} <5% {np.mean(e<5)*100:3.0f} | shape med {np.nanmedian(s):7.2g} mean {np.nanmean(s):6.3g} p90 {np.nanpercentile(s,90):6.3g} <1% {np.mean(s<1)*100:3.0f} <5% {np.mean(s<5)*100:3.0f} | new better: pos {w:3.0f}% shape {ws:3.0f}% | fit {np.nanmedian(col('fit2d')):.2g} seg {np.nanmean(col('segments')):.1f} t {np.nanmedian(col('time')):.1f}s corner {np.nanmedian(col('rough')):.0f}"
        if m == 'new':
            z = e / col('predicted'); c = col('converged') == 1
            o += f"\n   {'':19s} predicted: actual/pred med {np.median(z):.2f} p90 {np.percentile(z,90):.2f} within 2x-low {np.mean(z<=2)*100:.0f}% | not converged {(~c).sum()} | converged and >1%: {(e[c]>1).sum()} | extra seg (>1) {(col('segments')>1).sum()} | ambiguous {sum(r['ambiguous']!='' for r in q.values())} | best listed pos med {np.median(col('best_e3d')):.2g} shape {np.median(col('best_shape')):.2g}"
        print(o)
A = list(csv.DictReader(open('ablation.csv'))); e = np.array([fl(r['e3d']) for r in A]); c = np.array([r['converged'] == '1' for r in A]); print('\n== piecewise, new solver without the segment-by-segment search')
print(f"n={len(e)} position median {np.median(e):.2g} mean {e.mean():.3g} max {e.max():.3g}; above 1%: {(e > 1).sum()}; not converged {(~c).sum()}, of which above 1%: {(e[~c] > 1).sum()}; time median {np.median([fl(r['time']) for r in A]):.1f}s")
