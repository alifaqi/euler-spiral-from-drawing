# straight path with folds: how many flat spirals theta(s)=t0+t1 s+t2 s^2/2, 0<=s<=L give the same ordered run lengths?
import numpy as np
from scipy.integrate import quad
from scipy.optimize import least_squares
def turns(t0,t1,t2,L):
    lo=[]; ths=[t0,t0+t1*L+t2*L*L/2]; 
    if t2!=0 and 0<-t1/t2<L: ths.append(t0-t1*t1/(2*t2))
    out=[]
    for m in range(int(np.floor(min(ths)/np.pi-.5)),int(np.ceil(max(ths)/np.pi-.5))+1):
        for r in np.roots([t2/2,t1,t0-(m+.5)*np.pi]) if t2 else [((m+.5)*np.pi-t0)/t1]:
            if abs(np.imag(r))<1e-12 and 1e-9<np.real(r)<L-1e-9: out.append(float(np.real(r)))
    return sorted(out)
gx,gw=np.polynomial.legendre.leggauss(40)
def runs(t0,t1,t2,L):
    c=[0]+turns(t0,t1,t2,L)+[L]
    r=[]
    for a,b in zip(c[:-1],c[1:]):
        s=(a+b)/2+(b-a)/2*gx; r.append((b-a)/2*np.sum(gw*np.cos(t0+t1*s+t2*s*s/2)))
    return np.array(r)
if __name__=='__main__':
    L=np.sqrt(10*np.pi)-1; T=runs(.5,1,1,L); print('referee example, signed runs',T.round(6))
    sj=[np.sqrt((2*j+1)*np.pi)-1 for j in range(5)]; print('turns',np.round(sj,4),np.round(turns(.5,1,1,L),4))
    rng=np.random.default_rng(0)
    def search(T,N=4000):
        sols=[]
        m=len(T)
        for _ in range(N):
            t2=rng.normal()*3; t1=rng.normal()*6; t0=rng.uniform(-np.pi,np.pi); LL=np.sum(abs(T))*rng.uniform(1,2.5)
            if len(turns(t0,t1,t2,LL))+1!=m: continue
            def f(p):
                try: r=runs(*p) if p[3]>0 else np.zeros(1)
                except Exception: r=np.zeros(1)
                return r-T if len(r)==m else np.ones(m)*10
            q=least_squares(f,[t0,t1,t2,LL],xtol=1e-14,ftol=1e-14,gtol=1e-14,max_nfev=60)
            if np.abs(q.fun).max()<1e-10:
                p=q.x.copy(); p[0]=(p[0]+np.pi)%(2*np.pi)-np.pi
                if not any(np.abs(np.array(p)-w).max()<1e-5 for w in sols): sols.append(p)
        return np.array(sols)
    S=search(T); print('5 folds: solutions',len(S)); print(S.round(5))
    for L2 in (1.0,2.3,3.2,4.0):
        T2=runs(.5,1,1,L2); S=search(T2,1500); print('folds',len(T2)-1,'distinct solutions found',len(S)); 
        if len(S)<8: print(S.round(5))
