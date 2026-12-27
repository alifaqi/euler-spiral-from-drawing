"""Writes the two result tables from the stored per-curve results. Usage: tables.py; writes into the current folder"""
import csv,glob,os,numpy as np
B=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R=[r for f in glob.glob(B+'/comparison/results/*.csv') for r in csv.DictReader(open(f)) if r['set']!='hand' and r['e3d']]
rows=[('One spiral','exact','sign positive'),('','0.01\\%','sign:0.0001 positive:0.0001'),('','0.1\\%','sign:0.001 positive:0.001'),('','0.3\\%','sign:0.003 positive:0.003'),('','1\\%','sign:0.01 positive:0.01'),('2--3 segments','exact','piecewise'),('','0.1\\%','piecewise:0.001'),('Helix','exact','helix'),('','0.1\\%','helix:0.001'),('','0.3\\%','helix:0.003'),('','1\\%','helix:0.01'),('Not a spiral','exact','spline')]
M=['new','2023 coarse','2023 fine','thesis free-form','2016 helix','flat']
def f(x): return f'{x:.4f}' if x<.001 else f'{x:.3f}' if x<.1 else f'{x:.2f}' if x<1 else f'{x:.1f}'
for key,name in(('e3d','position'),('shape','shape')):
    o=[]
    for a,n,s in rows:
        s=s.split(); V={m:np.array([float(r[key]) for r in R if r['set'] in s and r['method']==m]) for m in M}; med={m:np.median(v) for m,v in V.items() if len(v)}; best=min(med.values()); c=[]
        for m in M:
            if not len(V[m]): c.append('--'); continue
            t=f(med[m]); t=f'\\textbf{{{t}}}' if f(med[m])==f(best) else t; c.append(f'{t} ({f(np.percentile(V[m],90))})')
        o.append((('\\addlinespace ' if a and o else '')+f'{a} & {n} & {len(V["new"])} & '+' & '.join(c)+' \\\\'))
    open(f'table-{name}.tex','w').write('\n'.join(o)+'\n')
# spread of the errors of this paper's solver: largest error, errors above 5 %, wrong segment counts, actual / predicted error
def segs(r): return int(np.random.default_rng([20270105,2,int(r['i'])]).integers(2,4)) if r['set'].startswith('piecewise') else 1
o=[]
for a,n,s in rows:
    q=[r for r in R if r['set'] in s.split() and r['method']=='new']; e=np.array([float(r['e3d']) for r in q]); z=e/np.array([float(r['predicted']) for r in q]); d=np.array([int(r['segments'])-segs(r) for r in q])
    c='--' if a=='Not a spiral' else f'{(d>0).sum()} / {(d<0).sum()}'; z='--' if n=='exact' and a!='Not a spiral' else f'{np.median(z):.1f} ({np.percentile(z,90):.1f})'
    o.append(('\\addlinespace ' if a and o else '')+f'{a} & {n} & {len(q)} & {f(np.median(e))} & {f(np.percentile(e,90))} & {f(e.max())} & {(e>5).sum()} & {c} & {z} \\\\')
open('table-spread.tex','w').write('\n'.join(o)+'\n')
