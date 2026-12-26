# How long can a genuinely different spiral imitate a drawing? (practical ambiguity of short arcs)
import sys,json;sys.path.insert(0,'.')
import numpy as np
from near import go
from refine import comp,series,mpf
from scipy.integrate import solve_ivp
def lift(p,U):
    T,N,B,k0,k1,t0,t1=[float(v) for v in p]
    q=np.sqrt(1-T*T);tx=np.array([q,0.]);  # tangent along x
    # frame from z-components: T=(q,0,T); choose N,B with given z comps
    e1=np.array([-T,0,q]);e2=np.array([0,1.,0])  # both perpendicular to T; e1xe2.. orientation fixed below
    n1=N/q;b1=B/q; # z comps along e1
    Nv=n1*e1+b1*(-1)*(-e2)*1.0
    Bv=np.cross([q,0,T],Nv)
    if abs(Bv[2]-B)>1e-9: Nv=n1*e1-b1*e2;Bv=np.cross([q,0,T],Nv)
    f=lambda u,y:(lambda r,k,t:np.r_[r*k*y[3:6],r*(-k*y[0:3]+t*y[6:9]),-r*t*y[3:6],r*y[0:3],r])(1/np.sqrt(max(1e-12,1-y[2]**2)),k0+k1*y[12],t0+t1*y[12])
    return solve_ivp(f,[0,U],np.r_[q,0,T,Nv,Bv,0,0,0,0],rtol=1e-10,atol=1e-12,dense_output=True)
for fn in ('near.json','nearax.json'):
    for a in json.load(open(fn))[:9]:
        kind,par,c=a
        Kt=series(*[mpf(v) for v in par],11)
        try: r=go(a)
        except ZeroDivisionError: continue
        if r[2]>1e-30 or abs(r[1][0])>1.2: continue
        p2=comp([mpf(v) for v in r[1]],Kt)
        A,B=lift(par,6),lift(p2,6);u=np.linspace(0,6,1201);u=u[u<=min(A.t[-1],B.t[-1])]
        a_,b_=A.sol(u)[9:12],B.sol(u)[9:12]
        dev=np.hypot(*(a_[:2]-b_[:2]));i=np.argmax(dev>1e-3*np.maximum(u,1e-9)) if (dev>1e-3*np.maximum(u,1e-9)).any() else len(u)-1
        turn=np.degrees(np.trapezoid(np.abs(np.gradient(np.unwrap(np.arctan2(*np.gradient(a_[:2],axis=1)[::-1])))[:i+1])))
        dz=min(np.ptp((a_[2]-s*b_[2])[:i+1]) for s in (1,-1))
        print(kind,f"drawings agree to 0.1% of their length up to length {u[i]:.2f} (the drawing turns {turn:.0f} deg); depth differs by {100*dz/u[i]:.0f}% of length; T_z {float(par[0]):.2f} vs {float(p2[0]):.2f}")
