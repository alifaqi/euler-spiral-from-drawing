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
