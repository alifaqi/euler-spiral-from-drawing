import sys; sys.path.insert(0,'.')
from jets import *
rng=np.random.default_rng(12345)
def frame():
    v=rng.normal(size=3);v/=np.linalg.norm(v);return v
def inst(kind):
    while True:
        T,N,B=frame();k0,k1,t0,t1=rng.normal(size=4)
        if kind=='kconst':k1=0
        if kind=='tconst':t1=0
        if kind=='helix':k1=t1=0
        if kind=='flat':t0=t1=0
        if kind=='mostlyaxis': # near-exceptional: tau/kappa const, view 5 deg off the axis
            c=rng.normal();t0=c*k0;t1=c*k1;e=np.array([c,0,1])/np.hypot(c,1);v=e+0.09*rng.normal(size=3);v/=np.linalg.norm(v);T,N,B=v
        if kind=='ratio': c=rng.normal();t0=c*k0;t1=c*k1
        if B*k0<0: k0,k1,N,B=-k0,-k1,-N,-B
        if B<0: k0,k1,N,B=-k0,-k1,-N,-B
        if abs(T)<.93 and abs(N)>.1 and B>.1 and abs(k0)>.2: return T,N,B,k0,k1,t0,t1
g=int(sys.argv[2]);NEAR=[]
kinds=sys.argv[3].split(',') if len(sys.argv)>3 else ['generic','kconst','tconst','helix','flat','ratio','mostlyaxis']
P,Q,R=np.meshgrid(np.linspace(-1.5,1.5,g),np.linspace(.04,np.pi-.04,g),np.tan(np.linspace(-1.5,1.5,g+1)),indexing='ij')
X0=np.c_[P.ravel(),Q.ravel(),R.ravel()]
for kind in kinds:
    t=time.time();c6=[];surv=[];miss=0;worst=np.inf
    for i in range(int(sys.argv[1])):
        par=inst(kind);Kt=target(par)
        C=uniq(scan(X0,Kt),Kt)
        T,N,B,k0,k1,t0,t1=par;q=np.sqrt(1-T*T)
        tr=np.array([np.arcsin(T),np.arctan2(B,N),t0])
        if tr[0]<0: tr=np.array([-tr[0],np.pi-tr[1],-tr[2]])
        c6.append(len(C));ns=0;found=False
        for c in C:
            same=np.abs(c-tr).max()<1e-4
            if same: found=True;continue
            try: F(c.astype(complex),Kt,M)
            except ZeroDivisionError: print('zd',kind,par,c,'true',tr); continue
            f=np.abs(F(c.astype(complex),Kt,M)[6:])/ (1e-12+np.abs(Kt[6:]).max()+1)
            worst=min(worst,f.max())
            if f.max()<1e-3: NEAR.append((kind,tuple(map(float,par)),tuple(map(float,c))))
            if f.max()<1e-4: print('   near',kind,'mismatch %.1e'%f.max(),'dist to true %.1e'%np.abs(c-tr).max(),'c',c,'true',tr)
            if f.max()<1e-7: ns+=1;print('   EXTRA',kind,par,c)
        surv.append(ns);miss+=not found
    print(f"{kind:11s} n={len(c6)} true lift found in all but {miss}; lifts agreeing to 5th order (mod mirror): mean {np.mean(c6):.2f} max {max(c6)}; extra lifts surviving orders 6-11: {sum(surv)}; closest impostor mismatch {worst:.1e}; {time.time()-t:.0f}s",flush=True)

import json;json.dump(NEAR,open(sys.argv[4],'w'),default=float)
