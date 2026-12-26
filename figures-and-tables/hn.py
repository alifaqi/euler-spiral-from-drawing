import csv,glob,numpy as np
import os; B=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'hand-drawn','')
D={}
for f in glob.glob(B+'results/tuned_?.csv'):
    for r in csv.reader(open(f)): D.setdefault((r[0],r[2]),{})[int(r[1])]=float(r[3])
for a in('synth','loopy'):
    for f in glob.glob(B+f'results/{a}_[012].csv'):
        for r in csv.reader(open(f)):
            if a=='synth' and r[3]=='new': D.setdefault((a,'new'),{})[int(r[0])]=float(r[5]); D.setdefault((a,'pred'),{})[int(r[0])]=float(r[7])
            if a=='loopy' and r[2]=='new tol=0.005': D.setdefault((a,'new'),{})[int(r[0])]=float(r[4]); D.setdefault((a,'pred'),{})[int(r[0])]=float(r[5])
S={}
for r in csv.DictReader(open(B+'spring/other-methods/summary.csv')): D.setdefault(('spring',r['method']),{})[int(r['view'])]=float(r['position_error_pct'])
for n in('spring','springwob'):
  for f in glob.glob(B+f'results/{n}_3.5_[012].csv'):
    for r in csv.reader(open(f)):
        if r[2]=='new': D.setdefault((n,'new'),{})[int(r[0])]=float(r[4]); D.setdefault((n,'pred'),{})[int(r[0])]=float(r[5])
if __name__=='__main__':
  for k,v in sorted(D.items()): x=np.array(list(v.values())); print(k,len(x),np.percentile(x,[0,25,50,75,90,100]).round(3))
  for a in('synth','loopy','spring','springwob'): q=np.array([D[a,'new'][i]/D[a,'pred'][i] for i in D[a,'new']]); print(a,'ratio',np.median(q),np.percentile(q,90))
