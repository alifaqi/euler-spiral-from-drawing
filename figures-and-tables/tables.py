"""Writes the result tables of the paper from the stored results of the fresh evaluation. Usage: tables.py; writes into the current folder"""
import csv,glob,os,numpy as np
B=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R=[r for f in 'clean noise hard ambiguous spline free old'.split() for r in csv.DictReader(open(f'{B}/comparison/fresh/{f}.csv'))]
rows=[('One spiral','none','one'),('','0.01\\%','one:0.0001'),('','0.1\\%','one:0.001'),('','0.3\\%','one:0.003'),('','1\\%','one:0.01'),('2--3 segments','none','piecewise'),('','0.1\\%','piecewise:0.001'),('Helix','none','helix'),('','0.1\\%','helix:0.001'),('','0.3\\%','helix:0.003'),('','1\\%','helix:0.01'),('Not a spiral','none','spline')]
M=['new','2023 coarse','2023 fine','thesis free-form','2016 helix','2016 helix, refined','flat']
def f(x): return '$<$0.0001' if x<5e-5 else f'{x:.4f}' if x<.001 else f'{x:.3f}' if x<.1 else f'{x:.2f}' if x<1 else f'{x:.1f}' if x<100 else f'{x:.0f}'
def get(s,m,k): return np.array([float(r[k]) for r in R if r['set']==s and r['method']==m])
def write(name,o): open(f'table-{name}.tex','w').write('\n'.join(o)+'\n')
# median and 90th percentile of all methods
for key,name in(('e3d','position'),('shape','shape')):
    o=[]
    for a,n,s in rows:
        V={m:get(s,m,key) for m in M}; med={m:np.median(v) for m,v in V.items() if len(v)}; best=min(med.values()); c=[]
        for m in M:
            if not len(V[m]): c.append('--'); continue
            t=f(med[m]); t=f'\\textbf{{{t}}}' if f(med[m])==f(best) else t; c.append(f'{t} ({f(np.percentile(V[m],90))})')
        o.append((('\\addlinespace ' if a and o else '')+f'{a} & {n} & {len(V["new"])} & '+' & '.join(c)+' \\\\'))
    write(name,o)
# spread of the errors of this paper's solver
o=[]
for a,n,s in rows:
    e=get(s,'new','e3d'); z=e/get(s,'new','predicted'); d=get(s,'new','segments')-get(s,'new','true_segments'); x=a=='Not a spiral'
    c='--' if x else f'{(d>0).sum()} / {(d<0).sum()}'; z='--' if n=='none' and not x else f'{np.median(z):.1f} ({np.percentile(z,90):.1f})'
    o.append(('\\addlinespace ' if a and o else '')+f'{a} & {n} & {len(e)} & {f(np.median(e))} & {f(np.percentile(e,90))} & {f(e.max())} & {(e>1).sum()} & {(e>5).sum()} & {c} & {z} \\\\')
write('spread',o)
# harder curves, noise-free and at 0.1 % noise
o=[]
for a,s in(('Near the axis','near axis'),('Short arc','short'),('Near cusp','fold'),('Self-crossing','crossing'),('$\\tau$ proportional to $\\kappa$','proportional'),('One sign change','one sign change')):
    c=[]
    for q in(s,s+':0.001'): e=get(q,'new','e3d'); c.append(f'{f(np.median(e))} & {f(e.max())} & {(e>(5 if ":" in q else 1)).sum()}')
    o.append(f'{a} & {len(e)} & '+' & '.join(c)+' \\\\')
write('hard',o)
# how large errors split at a threshold on the predicted error, 0.1 % noise
o=[]
for a,s in(('One spiral','one:0.001'),('2--3 segments','piecewise:0.001')):
    p,e=get(s,'new','predicted'),get(s,'new','e3d')
    for k,t in enumerate((1,2,5)):
        lo,hi=e[p<t],e[p>=t]; o.append(f"{(chr(92)+'addlinespace ' if o and not k else '')+('' if k else a)} & {t}\\% & {len(lo)} & {(lo>5).sum()} & {len(hi)} & {(hi>5).sum()} \\\\")
write('risk',o)
