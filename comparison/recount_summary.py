"""recount_summary.py : numbers from recount/*.csv against the stored results in fresh/. Run inside comparison/."""
import csv,numpy as np,os,collections
B=''
S={}
for f in('noise','clean','smooth'):
    for r in csv.DictReader(open(B+f'fresh/{f}.csv')):
        if r['method'].startswith('new'): S[f,r['set'],r['i']]=r
R=list(csv.DictReader(open(B+'recount/main.csv')));D=collections.defaultdict(list)
for r in R: D[r['set']].append(r)
T=collections.Counter()
for s,q in D.items():
    d=[abs(float(S['noise',s,r['i']]['e3d'])-float(r['e3d'])) for r in q];q=[r for r in q if not r['ambiguous']];o=sum(int(r['out_of_order']) for r in q);b=sum(int(r['out_of_order_before']) for r in q);st=sum(int(S['noise',s,r['i']]['out_of_order']) for r in q);n=199*len(q)
    print(f"{s:16s} n={len(q)} largest change of e3d {max(d):.1e} | pairs {n}: corrected {o} ({100*o/n:.2f} %), old way {b} ({100*b/n:.2f} %), stored {st} | curves with any {sum(int(r['out_of_order'])>0 for r in q)}, max per curve {max(int(r['out_of_order']) for r in q)}")
    l=s.split(':')[1]; T[l,'n']+=n;T[l,'o']+=o;T[l,'b']+=b
for l in sorted({k[0] for k in T}): print(l,'corrected %.2f %%, before %.2f %%'%(100*T[l,'o']/T[l,'n'],100*T[l,'b']/T[l,'n']))
if os.path.exists(B+'recount/smooth.csv'):
    Q=collections.defaultdict(list)
    for r in csv.DictReader(open(B+'recount/smooth.csv')): Q[r['set']].append(r)
    for s,q in Q.items():
        f=lambda g:np.array([float(g(r)) for r in q]);show=lambda e:'med %.3g p90 %.3g worst %.3g >5: %d'%(np.median(e),np.percentile(e,90),e.max(),(e>5).sum())
        raw=f(lambda r:S['noise',s,r['i']]['e3d']);new=f(lambda r:r['e3d']);print(s,len(q),'| raw',show(raw),'| only stage 2 smoothed',show(new),'| old test',show(f(lambda r:S['smooth',s,r['i']]['e3d'])),'| worse than raw on',(new>raw).sum(),'| segments raw %s smoothed %s'%(collections.Counter(S['noise',s,r['i']]['segments'] for r in q),collections.Counter(r['segments'] for r in q)),'conv',sum(int(r['converged']) for r in q),'flag',sum(r['ambiguous']!='' for r in q))
if os.path.exists(B+'recount/piecewise.csv'):
    q=list(csv.DictReader(open(B+'recount/piecewise.csv')));d=[abs(float(S['clean','piecewise',r['i']]['e3d'])-float(r['e3d'])) for r in q];j=np.array([float(r['joint_max']) for r in q if r['joint_max']]);print('piecewise exact',len(q),'change',max(d),'joints: n',len(j),'med %.2g p90 %.2g worst %.2g'%(np.median(j),np.percentile(j,90),j.max()),'>0.1:',(j>.1).sum(),np.sort(j)[-5:],'ooo',sum(int(r['out_of_order']) for r in q))
