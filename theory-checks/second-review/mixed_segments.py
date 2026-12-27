"""Brute-force check of the corollary on mixed segments (batched Levenberg-Marquardt, complex-step Jacobian).
Two segments meet at drawing length u=0. State there: (Tz,Nz,Bz) on the unit sphere, kappa, tau; then one pair of
slopes (kappa1,tau1) per side: 8 unknowns. The drawing is given, up to a rigid motion of the plane, by its curvature
K(u)=kappa Bz/(1-Tz^2)^1.5. From random starts we look for all parameter sets with the same K(u) on both sides and
sort them modulo the sign symmetry. The corollary predicts two (a mirror pair)."""
import numpy as np, sys
np.seterr(all='ignore')
def side(q,k1,t1,ue,n=40):
    h=ue/n; c,N,B,k0,t0=q; s=np.zeros_like(c); out=[]
    def f(c,N,B,s):
        w=(1-c*c)**-.5; k=k0+k1*s; t=t0+t1*s
        return w*k*N, w*(t*B-k*c), -w*t*N, w
    for i in range(n+1):
        if i%4==0: out.append((k0+k1*s)*B*(1-c*c)**-1.5)
        y=(c,N,B,s); a=f(*y); b=f(*(p+h/2*d for p,d in zip(y,a))); e=f(*(p+h/2*d for p,d in zip(y,b))); g=f(*(p+h*d for p,d in zip(y,e)))
        c,N,B,s=(p+h/6*(a_+2*b_+2*e_+g_) for p,a_,b_,e_,g_ in zip(y,a,b,e,g))
    return np.array(out)
def state(v): r=np.sin(v[0]); return (np.cos(v[0]),r*np.sin(v[1]),r*np.cos(v[1]),v[2],v[3])
def K(v,A=1.5,B=1.5):           # v: (8,S) -> (22,S)
    q=state(v); return np.concatenate([side(q,v[4],v[5],-A),side(q,v[6],v[7],B)])
def lm(T,x,it):
    S=x.shape[1]; mu=np.full(S,1e-2)
    def res(x): r=K(x)-T; return np.where(np.isfinite(r),r,1e6)
    r=res(x); c=(r**2).sum(0)
    for _ in range(it):
        J=np.empty((r.shape[0],8,S))
        for j in range(8):
            z=x.astype(complex); z[j]+=1e-30j; d=K(z).imag/1e-30; J[:,j]=np.where(np.isfinite(d),d,0)
        H=np.einsum('ijs,iks->sjk',J,J); g=np.einsum('ijs,is->sj',J,r)
        D=np.einsum('sjj->sj',H); H=H+np.einsum('s,sj,jk->sjk',mu,D+1e-12,np.eye(8))
        try: dx=-np.linalg.solve(H,g[...,None])[...,0].T
        except np.linalg.LinAlgError: H+=1e-9*np.eye(8); dx=-np.linalg.solve(H,g[...,None])[...,0].T
        dx=np.clip(dx,-.5,.5); xn=x+dx; rn=res(xn); cn=(rn**2).sum(0); ok=cn<c
        x=np.where(ok,xn,x); r=np.where(ok,rn,r); c=np.where(ok,cn,c); mu=np.where(ok,np.maximum(mu/4,1e-15),np.minimum(mu*3,1e8))
    return x,np.abs(r).max(0)
def experiment(name,seed,left,right,k,th,S=600,it=250):
    rng=np.random.default_rng(seed)
    v0=np.array([th,0.,k,k/np.tan(th),*left,*right])[:,None]; T=K(v0)
    x=np.concatenate([[rng.uniform(.15,3.,S),rng.uniform(-np.pi,np.pi,S)],rng.normal(0,1.5,(6,S))])
    x,e=lm(T,x,it); good=e<1e-9; sols=[]
    for v in x[:,good].T:
        s=np.array([*state(v),*v[4:]])
        if s[2]<0: s=s*np.array([1,-1,-1,-1,1,-1,1,-1,1])
        if not any(np.abs(s-z).max()<1e-3 for z in sols): sols.append(s)
    print(f'{name}: exact fits {good.sum()}/{S}, distinct {len(sols)}')
    for s in sols[:4]: print('   Tz,Nz,Bz=%.5f %.5f %.5f  k,t=%.5f %.5f  left %.5f %.5f  right %.5f %.5f'%tuple(s))
    if len(sols)>4: print('   ... Tz from %.3f to %.3f, max|Nz| %.1e'%(min(s[0] for s in sols),max(s[0] for s in sols),max(abs(s[1]) for s in sols)))
if __name__=='__main__':
    c=lambda t:1/np.tan(t)
    if sys.argv[1]=='0':
        experiment('helix along axis | general spiral',1,(0,0),(.7,-.5),1.,1.0)
        experiment('helix along axis | general spiral',2,(0,0),(-.4,.6),1.3,2.0)
    if sys.argv[1]=='1':
        experiment('proportional spiral along axis | general',3,(.4,.4*c(.8)),(-.3,.8),.9,.8)
        experiment('proportional spiral along axis | helix-like slopes',4,(-.5,-.5*c(1.2)),(.0,.7),1.1,1.2)
    if sys.argv[1]=='2':
        experiment('CONTROL, both along the axis (a family expected)',5,(0,0),(.5,.5*c(1.)),1.,1.0)
