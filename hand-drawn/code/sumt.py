"""sumt.py: medians of all methods on the synthetic curves with wobble"""
import csv,glob; from strokes import *
D={}
for f in glob.glob(RES+'/tuned_?.csv')+glob.glob(RES+'/noiseset_?.csv'):
    for r in csv.reader(open(f)): D.setdefault((r[0],r[2]),{})[int(r[1])]=float(r[3])
for a in 'synth','loopy':
    D[a,'new']={int(r[0]):float(r[5 if a=='synth' else 4]) for f in glob.glob(f'{RES}/{a}_[012].csv') for r in csv.reader(open(f)) if r[3 if a=='synth' else 2] in('new','new tol=0.005')}
if __name__=='__main__':
    for k,v in sorted(D.items()): n=D[k[0],'new']; print(k,len(v),np.percentile(list(v.values()),[0,25,50,75,100]).round(2),'new better on',sum(n[i]<v[i] for i in v),'better than flat',sum(v[i]<D[k[0],'flat'][i] for i in v))
