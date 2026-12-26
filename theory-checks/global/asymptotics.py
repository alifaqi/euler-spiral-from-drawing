# Independent numerics: integrate 3D Euler spirals (normal form omega = lam*s*e + del*f) to large |s| and test every asymptotic claim.
import numpy as np
from scipy.integrate import solve_ivp
rng=np.random.default_rng(1)
def run(lam,beta,dl,F0,S):
    c,sn=np.cos(beta),np.sin(beta)
    k=lambda s:lam*s*sn+dl*c; t=lambda s:lam*s*c-dl*sn      # kappa = omega.B, tau = omega.T
    def rhs(s,y):
        T,N,B=y[:3],y[3:6],y[6:9]; return np.r_[k(s)*N,-k(s)*T+t(s)*B,-t(s)*N,T]
    return solve_ivp(rhs,(0,S),np.r_[F0.T.ravel(),0,0,0],method='DOP853',rtol=1e-12,atol=1e-13,dense_output=True)
def rot(): 
    q,_=np.linalg.qr(rng.normal(size=(3,3))); return q*np.sign(np.linalg.det(q))
def limit_axis(sol,s,lam,beta,dl):
    y=sol.sol(s);T,N,B=y[:3],y[3:6],y[6:9];e=np.cos(beta)*T+np.sin(beta)*B;f=-np.sin(beta)*T+np.cos(beta)*B
    a=e+dl*f/(lam*s)+dl*N/(lam**2*s**3)   # next order
    return a/np.linalg.norm(a)
for i in range(8):
    lam=rng.uniform(.5,2);beta=rng.uniform(-3,3);dl=rng.uniform(-1.2,1.2)
    if i==1: beta=np.pi/2
    if i==2: beta=0.
    F0=rot();p=run(lam,beta,dl,F0,120);m=run(lam,beta,dl,F0,-120)
    ap,am=limit_axis(p,120,lam,beta,dl),limit_axis(m,-120,lam,beta,dl)
    lz=2*np.exp(-np.pi*dl**2/(2*lam))-1
    # drift + amplitude
    s=np.linspace(60,120,200001);Y=p.sol(s);x=Y[9:12].T
    l=x@ap; r=l-np.cos(beta)*s+dl*np.sin(beta)/lam*np.log(s)-np.cos(beta)*dl**2/(2*lam**2*s)
    xp=x-np.outer(l,ap); 
    # centre: fit constant from end average of xp + correction via rotation centre
    A=np.c_[np.ones_like(s)]; cen=xp[-60000:].mean(0); q=np.linalg.norm(xp-cen,axis=1)
    pred=abs(np.sin(beta))/(lam*s) if abs(np.sin(beta))>1e-9 else abs(dl)/(lam**2*s**2)
    print(f'b={beta:.2f} d={dl:.2f} a+.a-={ap@am:.6f} LZ={lz:.6f} | drift residual range {np.ptp(r):.1e} | Q/pred {np.median(q/pred):.4f} [{(q/pred).min():.3f},{(q/pred).max():.3f}]')
