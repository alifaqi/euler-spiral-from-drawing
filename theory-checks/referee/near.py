import re,sys
from refine import *
from multiprocessing import Pool
def job(l):
    c,t=[[float(v) for v in re.findall(r'-?\d[\d.e+-]*',g)] for g in re.search(r'c (\[.*?\]) true (\[.*?\])',l).groups()]
    return l.split()[1],c,t
def go(a):
    kind,par,c=a
    Kt=series(*[mpf(v) for v in par],11)
    x,res=refine(c,Kt)
    K=series(*comp(x,Kt),11)
    mis=[abs(a-b) for a,b in zip(K,Kt)]
    return kind,[float(v) for v in x],float(res),[f"{float(v):.1e}" for v in mis[6:]]
if __name__=='__main__':
    import json
    J=json.load(open('near.json'))
    with Pool(1) as p:
        for r in p.imap(go,J): print(*r)
