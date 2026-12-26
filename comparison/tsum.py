import csv,sys,numpy as np,collections
me=sys.argv[1];R=list(csv.DictReader(open(f'tuning/{me}.csv')));
for noise in(0,1):
    D=collections.defaultdict(lambda:collections.defaultdict(list))
    for r in R:
        if (':' in r['set'])==noise:D[r['params']][r['set']].append((float(r['e3d']),float(r['shape']),float(r['time'])))
    o=[]
    for p,S in D.items():
        m=[np.nan_to_num(np.array(v),nan=50) for v in S.values()];o.append((np.mean([x[:,0].mean() for x in m]),np.mean([np.median(x[:,0]) for x in m]),np.mean([x[:,1].mean() for x in m]),np.mean([x[:,2].mean() for x in m]),p,{k:round(float(np.mean([a[0] for a in v])),1) for k,v in S.items()}))
    o.sort(key=lambda x:x[0]); print('noise' if noise else 'clean','| mean-of-means e3d, medians, shape, time')
    for x in o[:int(sys.argv[2])]:print('%.2f %.2f %.2f %.1fs'%x[:4],x[4],x[5])
