"""Tuned 2023, free-form and helix methods (code: comparison/) on the 42 synthetic wobbly curves."""
import csv; import strokes as M; from strokes import *
import common as C, experiments as E, euler3d
from older_on_drawings import r2d
from baseline2023 import reconstruct2023; from freeform_thesis import reconstruct_freeform; from helix2016 import reconstruct_helix
rs,KS,wobble,d3,fit=M.rs,M.KS,M.wobble,M.d3,M.fit
def turnrot(g): a=g.uniform(0,2*np.pi); return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
def synth(i):
    g=np.random.default_rng([20261226,i]); G,_=E.sample(g,'single' if i%2==0 else 'piecewise'); Q0=rs(rs(G,2000)[:,:2],400); W=wobble(KS[g.integers(5)]); R=turnrot(g)
    if g.random()<.5: W=W[::-1]
    return Q0+np.linalg.norm(np.diff(Q0,axis=0),axis=1).sum()*W@R,G
def loopy(i):
    g=np.random.default_rng([777,i]); kn=np.array([0,10.]); k=g.uniform(.6,1,2); k*=g.uniform(5*np.pi,10*np.pi)/E.turning(kn,k); t=k.mean()*g.uniform(.1,.5)*g.uniform(.5,1.5,2)*g.choice([-1,1])
    G,_=E.truth(kn,k,t,E.rot(g),n=2000); Q0=rs(G[:,:2],400); W=wobble(KS[g.integers(3)]); R=turnrot(g); W=W[::-1] if g.random()<.5 else W
    return Q0+np.linalg.norm(np.diff(Q0,axis=0),axis=1).sum()*W@R,G
if __name__=='__main__':
    part=int(sys.argv[1]); P=json.load(open(ROOT+'/comparison/settings.json')); C.load_db()
    R0=np.median([r2d(C.curve(777,s,i)[0]) for s in('sign','positive','piecewise','spline','helix') for i in range(10)])
    f=open(f'{RES}/tuned_{part}.csv','w'); w=csv.writer(f)
    for n,(name,i) in enumerate([('loopy',i) for i in range(18)]+[('synth',i) for i in range(24)]):
        if n%4!=part: continue
        Q,G=dict(loopy=loopy,synth=synth)[name](i); g=P['free']['clean']; c=r2d(Q)/R0; d=g['delta']/(1-g['delta'])/c**2
        out=dict(flat=np.c_[Q,0*Q[:,0]])
        for k in('coarse','fine'): a=P['2023'][k]; out['2023_'+k]=reconstruct2023(Q,n=400,T=a['T'],join='ends',unit=a['unit'])[0]
        out['freeform']=reconstruct_freeform(Q,g['rmin']*c,g['rmax']*c,d/(1+d),200,30,6,g['spacing'])[0]
        out['helix2016']=reconstruct_helix(Q)[0]
        for k,X in out.items(): w.writerow([name,i,k,d3(X,G),fit(Q,X)[0]])
        f.flush()
