# Independent numerics: integrate 3D Euler spirals (normal form omega = lam*s*e + del*f) to large |s| and test every asymptotic claim.
import numpy as np
from scipy.integrate import solve_ivp
rng=np.random.default_rng(5)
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
