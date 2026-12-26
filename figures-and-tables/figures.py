"""Makes every figure of the paper from the stored results. Usage: figures.py <out folder> [figure numbers]"""
import os, sys, glob, csv, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); sys.path.insert(0, B+'/solver')
import euler3d; from euler3d import resample, reconstruct
from scipy.integrate import solve_ivp
INK, BL, OR, GR, LG = '#1a1a1a', '#1f6fd0', '#d9591c', '#7a7a7a', '#c4c4c4'
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.edgecolor': '#999', 'axes.linewidth': .6, 'xtick.color': '#444', 'xtick.major.width': .6, 'text.color': INK, 'pdf.fonttype': 42})
def spiral(k, t, F, S):
    f = lambda s, y: np.r_[y[3:6], (k[0]+k[1]*s)*y[6:9], -(k[0]+k[1]*s)*y[3:6]+(t[0]+t[1]*s)*y[9:12], -(t[0]+t[1]*s)*y[6:9]]
    return solve_ivp(f, (S[0], S[-1]), np.r_[0, 0, 0, F.T.ravel()], 'DOP853', S, rtol=1e-10, atol=1e-10).y[:3].T
def rot(a, b):  # viewing helper: rotate about z by a then tilt by b
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    return np.array([[1, 0, 0], [0, cb, -sb], [0, sb, cb]]) @ np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
def save(f, n): f.savefig(f'{OUT}/{n}.pdf', bbox_inches='tight', pad_inches=.02); plt.close(f)

# ---------- 1: problem and exception
def fig1():
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.75), gridspec_kw=dict(wspace=.08)); V = rot(-.5, -1.15); q = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]; q = q*[1, 1, np.linalg.det(q)]
    X = spiral((.6, .22), (.55, -.06), q, np.linspace(0, 11, 900)); X -= (X.max(0)+X.min(0))/2; X[:, 2] += np.ptp(X[:, 2])/2+1.0
    def plane(a, w, h): a.fill(*(np.array([[-w, -h, 0], [w, -h, 0], [w, h, 0], [-w, h, 0]])@V.T)[:, :2].T, color='#f0f0f0', ec='#cfcfcf', lw=.6, zorder=0)
    def P(a, Y, **k): Z = Y@V.T; a.plot(Z[:, 0], Z[:, 1], solid_capstyle='round', **k); return Z
    w, h = abs(X[:, :2]).max(0)+.6; a = ax[0]; plane(a, w, h); F = X*[1, 1, 0]
    for i in range(0, 900, 75): a.plot(*(np.stack([X[i], X[i]*[1, 1, -1]])@V.T)[:, :2].T, color='#bbb', lw=.5, ls=(0, (2, 2)), zorder=1)
    Z2 = P(a, X*[1, 1, -1], color=OR, lw=1.5, zorder=1); P(a, F, color=INK, lw=1.3, zorder=3); Z1 = P(a, X, color=BL, lw=1.7, zorder=4)
    a.text(Z1[:, 0].max()+.15, Z1[:, 1].mean(), r'$\mathbf{x}$', color=BL, fontsize=12); a.text(Z2[:, 0].max()+.15, Z2[:, 1].mean(), r'$M\mathbf{x}$', color=OR, fontsize=12)
    a.text(*(np.array([w, h, 0])@V.T)[:2]+np.array([.1, 0]), 'drawing', fontsize=9); a.set_title('(a) An ordinary view: two lifts', loc='left', fontsize=9.5)
    a = ax[1]; u = np.linspace(0, 1.75*np.pi, 400); plane(a, 1.5, 1.5); c = np.stack([np.cos(u), np.sin(u), 0*u], 1)
    for i in (0, 399): a.plot(*(np.stack([c[i], c[i]+[0, 0, u[i]*.62]])@V.T)[:, :2].T, color='#bbb', lw=.5, ls=(0, (2, 2)))
    for m, col in zip((.62, .4, .2), (BL, '#5b97e0', '#9cc0ee')): P(a, c+np.c_[0*u, 0*u, m*u], color=col, lw=1.6)
    P(a, c, color=INK, lw=1.4); a.set_title('(b) A view along the axis: infinitely many lifts', loc='left', fontsize=9.5)
    for a in ax: a.set_aspect('equal'); a.axis('off')
    save(fig, 'fig-problem')

# ---------- 2: the distant wave
def fig2():
    k1, t1, d = .32, .5, .9; lam = np.hypot(k1, t1); sb, cb = k1/lam, t1/lam
    q = np.linalg.qr(np.random.default_rng(8).normal(size=(3, 3)))[0]; q = q*[1, 1, np.linalg.det(q)]
    s = np.linspace(0, 40, 16000); X = spiral((d*cb, k1), (-d*sb, t1), q, s); e = (X[-1]-X[len(X)//3]); e[2] = 0; e /= np.linalg.norm(e); n = np.array([-e[1], e[0], 0])
    Y, Z = X@e, X@n; m = np.median(Z[-6000:]); Z = Z-m; fig, ax = plt.subplots(2, 1, figsize=(6.9, 2.7), gridspec_kw=dict(height_ratios=[1.25, 1], hspace=.35))
    a = ax[0]; a.axhline(0, color=LG, lw=.7); a.plot(Y, Z, color=INK, lw=.9); a.plot(Y[:3200], Z[:3200], color=BL, lw=2.4, solid_capstyle='round'); a.set_aspect('equal'); a.axis('off'); a.text(Y[1200]-.4, Z[:3200].max()+.15, 'given drawing', color=BL, fontsize=9, ha='center')
    a.text(Y[-1], -.95, 'asymptotic line', ha='right', color=GR, fontsize=9); a = ax[1]; i = (s > 13) & (s < 20); a.axhline(0, color=LG, lw=.7); a.plot(Y[i], Z[i], color=INK, lw=1.1)
    yi, zi = Y[i], Z[i]; j = np.where(zi[1:]*zi[:-1] < 0)[0]; yc = yi[j]-zi[j]*(yi[j+1]-yi[j])/(zi[j+1]-zi[j]); a.plot(yc, 0*yc, 'o', color=OR, ms=3.2, zorder=4)
    b = len(yc)//2-1; top = abs(zi).max()
    pk = [zi[j[r]:j[r+1]][np.argmax(abs(zi[j[r]:j[r+1]]))] for r in (b,)][0]; pj = j[b]+np.argmax(abs(zi[j[b]:j[b+1]]))
    a.annotate('', (yi[pj], pk), (yi[pj], 0), arrowprops=dict(arrowstyle='<->', lw=.7, color=BL, shrinkA=0, shrinkB=0)); a.text(yi[pj], -np.sign(pk)*top*.35, r'$M_n$', color=BL, fontsize=9, va='center', ha='center')
    for r, l in ((b, r'$\hat Y_n$'), (b+1, r'$\hat Y_{n+1}$')): a.annotate(l, (yc[r], 0), (yc[r]+(-.12 if r == b else .12), -top*1.75), ha='center', color=OR, fontsize=9, arrowprops=dict(arrowstyle='-', lw=.5, color=OR))
    a.set_aspect('auto'); a.set_ylim(-top*2, top*1.3); a.axis('off'); save(fig, 'fig-wave')

# ---------- 3: comparison
def fig3():
    R = [r for f in glob.glob(B+'/comparison/results/*.csv') for r in csv.DictReader(open(f)) if r['set'] != 'hand' and r['e3d']]
    rows = [('One spiral, exact', 'sign positive'), ('One spiral, 0.1% noise', 'sign:0.001 positive:0.001'), ('One spiral, 0.3% noise', 'sign:0.003 positive:0.003'), ('One spiral, 1% noise', 'sign:0.01 positive:0.01'), ('2–3 segments, exact', 'piecewise'), ('2–3 segments, 0.1% noise', 'piecewise:0.001'), ('Helix, exact', 'helix'), ('Helix, 0.3% noise', 'helix:0.003'), ('Helix, 1% noise', 'helix:0.01'), ('Not a spiral, exact', 'spline')]
    M = [('flat', 'No depth', GR, 'o', 4.5, .3), ('2023 coarse', 'Dataset method (2023)', OR, 's', 4.5, .1), ('thesis free-form', 'Free-form method', '#0a9073', '^', 5, -.1), ('2016 helix', 'Helix method (2016)', INK, 'D', 4, -.3), ('new', 'This paper', BL, 'o', 6.5, 0)]
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.5), sharey=True, sharex=True, gridspec_kw=dict(wspace=.06))
    for a, k, t in ((ax[0], 'e3d', '(a) Position error'), (ax[1], 'shape', '(b) Shape error')):
        for i in range(len(rows)): a.axhline(i, color='#eee', lw=.6, zorder=0)
        for m, l, c, mk, s, dy in M:
            P = [(np.median(v), i) for i, (_, st) in enumerate(rows) if (v := [float(r[k]) for r in R if r['set'] in st.split() and r['method'] == m])]
            a.plot([p[0] for p in P], [p[1]+dy for p in P], mk, ms=s, color=c, mfc='white' if m == 'flat' else c, mec=c if m == 'flat' else 'white', mew=1 if m == 'flat' else .5, label=l, zorder=3+(m == 'new'))
        a.set_xscale('log'); a.set_title(t, loc='left', fontsize=9.5); a.set_xlabel('median error, % of curve length'); a.tick_params(axis='y', length=0); a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f'{x:g}')); a.minorticks_off(); a.grid(axis='x', color='#e4e4e4', lw=.5); a.set_axisbelow(True)
        for q in ('top', 'right', 'left'): a.spines[q].set_visible(False)
    ax[0].set_yticks(range(len(rows)), [r[0] for r in rows]); ax[0].set_ylim(len(rows)-.4, -.6); h, l = ax[0].get_legend_handles_labels(); o = [4, 1, 2, 3, 0]
    fig.legend([h[i] for i in o], [l[i] for i in o], loc='lower center', ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(.45, -.09), handletextpad=.2, columnspacing=1.2); save(fig, 'fig-comparison')

def strip(a, D, rows, xl, title):
    g = np.random.default_rng(0); n = len(rows)-1
    for y, (k, _, c) in enumerate(rows):
        v = np.array(list(D[k].values())); o = v > xl[1]; a.scatter(v[~o], n-y+g.uniform(-.14, .14, (~o).sum()), s=9, color=c, alpha=.7, lw=0); m = np.median(v); a.plot([m, m], [n-y-.3, n-y+.3], color=INK, lw=1.3, zorder=5)
        if o.any(): a.annotate(f'+{o.sum()}', (xl[1], n-y), xytext=(2, 0), textcoords='offset points', va='center', fontsize=7.5, color='#555', annotation_clip=False)
    a.set(xscale='log', xlim=xl, ylim=(-.6, n+.6)); a.set_yticks(range(n, -1, -1), [r[1] for r in rows]); tk = [x for x in (.1, .3, 1, 3, 10, 30) if xl[0] <= x <= xl[1]]; a.minorticks_off(); a.set_xticks(tk, [f'{x:g}' for x in tk]); a.set_title(title, loc='left', fontsize=9); a.grid(axis='x', color='#e4e4e4', lw=.5); a.set_axisbelow(True); a.tick_params(axis='y', length=0); a.set_xlabel('position error, % of curve length')
    for q in ('top', 'right', 'left'): a.spines[q].set_visible(False)
ROWS = [('new', 'This paper', BL), ('helix2016', 'Helix method', '#555'), ('freeform', 'Free-form method', '#0a9073'), ('2023_coarse', 'Dataset, coarse', OR), ('2023_fine', 'Dataset, fine', '#eaa07c'), ('flat', 'No depth', GR)]

# ---------- 4: hand drawings
def fig4():
    from hn import D
    fig = plt.figure(figsize=(6.9, 5.3)); gs = fig.add_gridspec(3, 1, height_ratios=[1, .95, 1.25], hspace=.3); g1, g2 = gs[0].subgridspec(1, 5, wspace=.12), gs[1].subgridspec(1, 5, wspace=.12); g3 = gs[2].subgridspec(1, 2, wspace=.42)
    for j, (k, s) in enumerate(zip('loops_row loops_corner loops_column bend flat_spiral'.split(), (4, 6, 1, 3, 4))):
        Q = resample(np.loadtxt(f'{B}/hand-drawn/traced/{k}.txt'), 400); X = np.loadtxt(f'{B}/hand-drawn/new-solver/{k}.txt'); Y = np.loadtxt(f'{B}/hand-drawn/other-methods/{k}__2023_coarse.txt')
        a = fig.add_subplot(g1[j]); a.plot(*Q.T, color=LG, lw=3.6, solid_capstyle='round'); a.plot(X[:, 0], X[:, 1], color=BL, lw=1); a.set_title(f'({"abcde"[j]}) {s} segment{"s"*(s > 1)}', fontsize=9, loc='left')
        b = fig.add_subplot(g2[j]); v = np.linalg.svd(Q-Q.mean(0), full_matrices=False)[2][0]; v = v*np.sign(v[np.argmax(abs(v))]); zc = lambda A: resample(A, 300)[:, 2]-resample(A, 300)[:, 2].mean()
        Y = min((Y*[1, 1, m] for m in (1, -1)), key=lambda A: ((zc(A)-zc(X))**2).sum())
        for A, c in ((Y, OR), (X, BL)): b.plot((A[:, :2]-Q.mean(0))@v, A[:, 2]-resample(A, 300)[:, 2].mean(), color=c, lw=1)
        for x in (a, b): x.set_aspect('equal', 'datalim'); x.axis('off')
    for i, (n, t) in enumerate((('loopy', '(f) Synthetic, 2.5–5 turns (18 curves)'), ('synth', '(g) Synthetic, 0.25–1.5 turns (24 curves)'))): strip(fig.add_subplot(g3[i]), {r[0]: D[n, r[0]] for r in ROWS}, ROWS, (.1, 40), t)
    save(fig, 'fig-hand')

# ---------- 5: spring
def fig5():
    from hn import D
    E = {k: D['spring', dict(freeform='thesis_freeform').get(k, k)] for k, _, _ in ROWS}; new = E['new']; i = min(new, key=lambda j: abs(new[j]-np.median(list(new.values())))); G = np.loadtxt(f'{B}/hand-drawn/spring/views/{i:02d}.txt'); C = np.loadtxt(f'{B}/hand-drawn/spring/centreline_mm.txt'); K = np.loadtxt(f'{B}/hand-drawn/spring/slice_centres_mm.txt')
    Q = resample(G[:, :2], 400); X = reconstruct(Q, tol=.005, points_used=200)[0].sample()[1]
    def al(X):
        T = resample(G, 300); c = []
        for m in (1, -1): A = X*[1, 1, m]; A[:, 2] += (T[:, 2]-resample(A, 300)[:, 2]).mean(); c.append(A)
        return min(c, key=lambda A: ((resample(A, 300)-T)**2).sum())
    X = al(X); e = 100*np.sqrt(((resample(X, 300)-resample(G, 300))**2).sum(1).mean())/np.linalg.norm(np.diff(resample(G, 300), axis=0), axis=1).sum(); print('view', i, 'error now', e, 'stored', new[i])
    Y = al(np.loadtxt(f'{B}/hand-drawn/spring/other-methods/{i:02d}__2023_coarse.txt'))
    U = resample(C, 300); W = resample(G, 300); Rm = np.linalg.lstsq(np.c_[U, np.ones(300)], W, rcond=None)[0]; print('rigid residual', abs(np.c_[U, np.ones(300)]@Rm-W).max()); ax_ = Rm[2]; KK = np.c_[K, np.ones(len(K))]@Rm if K.shape[1] == 3 else None
    u = np.array([ax_[0], ax_[1], 0]); u /= np.linalg.norm(u); c0 = G.mean(0); f = lambda P: ((P-c0)@u, (P-c0)[:, 2])
    fig, a = plt.subplots(1, 3, figsize=(6.9, 2.35), gridspec_kw=dict(width_ratios=[.8, 1.1, 1.25], wspace=.3)); a[0].plot(*Q.T, color=INK, lw=1.2); a[0].set_title('(a) Input view', loc='left', fontsize=9)
    a[1].plot(*f(G), color=LG, lw=4, solid_capstyle='round'); a[1].plot(*f(Y), color=OR, lw=1); a[1].plot(*f(X), color=BL, lw=1.2)
    if KK is not None: a[1].plot(*f(KK), 'o', color=INK, ms=1.8)
    a[1].set_title('(b) Side view, depth upwards', loc='left', fontsize=9)
    for x in a[:2]: x.set_aspect('equal', 'datalim'); x.axis('off')
    strip(a[2], E, ROWS, (.2, 30), '(c) 24 viewing directions'); a[2].yaxis.tick_right(); save(fig, 'fig-spring')
if __name__ == '__main__':
    for n in sys.argv[2:] or '12345': globals()['fig'+n]()
