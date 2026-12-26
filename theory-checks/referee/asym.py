# Independent test of Lemma 1, Lemma 2, and the imaginary-axis version, by Taylor-series integration + Richardson-type fits.
import numpy as np
from scipy.integrate import solve_ivp
rng=np.random.default_rng(7)
def cross(p,q): return np.cross(p,q)
def run(lam,beta,delta,S,sgn):
    # integrate frame (e,N,f) rows from identity at s=0, plus x, in direction sgn
    cb,sb=np.cos(beta),np.sin(beta)
    def rhs(r,y):
        s=sgn*r;e,N,f=y[0:3],y[3:6],y[6:9]
        return sgn*np.r_[delta*N,lam*s*f-delta*e,-lam*s*N,cb*e-sb*f]
    return solve_ivp(rhs,[0,S],np.r_[1,0,0,0,1,0,0,0,1,0,0,0].astype(float),method='DOP853',rtol=1e-12,atol=1e-13,dense_output=True)
for lam,beta,delta in [(1.,.7,.8),(1.7,2.2,-1.1),(.8,np.pi/2,.9),(1.3,0.,1.2),(1.,-1.,.5)]:
    S=60.
    A={}
    for sgn in (1,-1):
        sol=run(lam,beta,delta,S,sgn)
        r=np.linspace(25,S,200001);Y=sol.sol(r);e=Y[0:3].T;N=Y[3:6].T;f=Y[6:9].T;x=Y[9:12].T;s=sgn*r
        # limit axis: corrected estimate a = e + delta/(lam s) f + ... , then average
        a=(e+(delta/(lam*s))[:,None]*f)[-60000:].mean(0);a/=np.linalg.norm(a);A[sgn]=a
        cb,sb=np.cos(beta),np.sin(beta)
        l=x@a
        c=np.linalg.lstsq(np.c_[s,np.log(r),np.ones_like(r),1/r,1/r**2],l,rcond=None)[0]
        perp=x-np.outer(l,a)
        h=np.cross(a,[0,0,1.]);h/=np.linalg.norm(h);k=np.cross(a,h)
        w=perp@h+1j*(perp@k)
        # centre: w -> p + Q e^{i Theta}; remove p by using derivative-weighted fit
        th=np.unwrap(np.angle((-sb*f+cb*e-np.outer((cb*e-sb*f)@a,a))@(h+1j*k))) if abs(sb)>1e-9 else np.unwrap(np.angle((cb*e-np.outer(cb*e@a,a))@(h+1j*k)))
        ct=np.linalg.lstsq(np.c_[r**2,np.log(r),np.ones_like(r),1/r,1/r**2],th,rcond=None)[0]
        p=w[-40000:].mean();Q=np.abs(w-p)
        q=np.median((Q*r)[-40000:]) if abs(sb)>1e-9 else np.median((Q*r*r)[-40000:])
        print(f"lam={lam} beta={beta:.2f} delta={delta} s->{'+' if sgn>0 else '-'}inf | drift {c[0]:.6f} vs {cb:.6f} | log-drift {c[1]:.5f} vs {-delta*sb/lam:.5f} | phase s^2 {ct[0]:.6f} vs {sgn*0+lam/2:.6f}, log {ct[1]:.5f} vs {delta**2/2/lam:.5f} | coil {q:.5f} vs {(abs(sb)/lam if abs(sb)>1e-9 else abs(delta)/lam**2):.5f}")
    print("   Lemma 2: a+.a- =",round(A[1]@A[-1],6)," formula",round(2*np.exp(-np.pi*delta**2/2/lam)-1,6))
