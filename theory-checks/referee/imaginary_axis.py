# Case C, both ends of the unfolded path G(s^2): sizes, tilt and log coefficient, with the asymptotic line located by a formal series.
import numpy as np
from scipy.integrate import solve_ivp
from numpy.polynomial import polynomial as P
from multiprocessing import Pool
K=13
def d(p):  # d/ds of series in x=1/s
    q=np.zeros(K+1,complex)
    for n in range(1,K): q[n+1]=-n*p[n]
    return q
def dv(p,lam): # divide by lam*s
    q=np.zeros(K+1,complex);q[1:]=p[:-1]/lam;return q
def integ(q): # antiderivative of series starting at x^2
    p=np.zeros(K+1,complex)
    for n in range(1,K): p[n]=-q[n+1]/n
    return p
def mul(a,b): return P.polymul(a,b)[:K+1] if len(P.polymul(a,b))>K else np.r_[P.polymul(a,b),np.zeros(K+1-len(P.polymul(a,b)))]
def formal(lam,dl,cb):
    y1=np.zeros(K+1,complex);y1[0]=1;y2=0*y1;y3=0*y1
    for _ in range(2*K):
        y3=dv(d(y2)+dl*y1,lam);y2=-dv(d(y3),lam);y1=integ(dl*y2);y1[0]=1
    lp=cb*y1   # l' (sin beta=0)
    re,rN,rf=-mul(lp,y1),-mul(lp,y2),-mul(lp,y3);re[0]+=cb
    ue=0*y1;uN=0*y1;uf=0*y1
    for _ in range(2*K):
        uf=dv(d(uN)+dl*ue-rN,lam);uN=dv(rf-d(uf),lam);ue=integ(re+dl*uN)
    return (y1,y2,y3),(ue,uN,uf),integ(lp-np.r_[cb,np.zeros(K)])
def one(a):
    k,t1,name=a
    im=name=='imag';S=45.
    if im: rhs=lambda r,y:np.r_[k*y[2:4],k*y[0:2]-t1*r*y[4:6],t1*r*y[2:4],y[0:2]];y0=np.r_[0,0,-1,0,0,-1,0,0.]
    else: rhs=lambda s,y:np.r_[k*y[2:4],-k*y[0:2]+t1*s*y[4:6],-t1*s*y[2:4],y[0:2]];y0=np.r_[0,0,1,0,0,1,0,0.]
    sol=solve_ivp(rhs,[0,S],y0,method='DOP853',rtol=3e-14,atol=1e-15,dense_output=True)
    r=np.linspace(12,S,1500001);Y=sol.sol(r)
    s=1j*r if im else r
    T,N,B=((-1j*Y[0:2],-Y[2:4],-Y[4:6]) if im else (Y[0:2],Y[2:4],Y[4:6]));G=Y[6:8]
    lam=abs(t1);cb=np.sign(t1);dl=k*cb;e=cb*T;f=cb*B
    y,u,li=formal(lam,dl,cb);ev=lambda c:P.polyval(1/s,c)
    ax=ev(y[0])*e+ev(y[1])*N+ev(y[2])*f
    aX=ax[:,-1];spread=np.abs(ax-aX[:,None]).max()
    V=ev(u[0])*e+ev(u[1])*N+ev(u[2])*f
    p=G-V-(cb*s+ev(li))*aX[:,None];p0=p.mean(1);spread2=np.abs(p-p0[:,None]).max()
    D=(1j*aX*cb if im else aX*cb).real;C=np.linalg.norm(D);dd=D/C;h=np.array([-dd[1],dd[0]])
    Z=h@(G-p0.real[:,None]);Yy=dd@(G-p0.real[:,None])
    j=np.where(np.sign(Z[1:])!=np.sign(Z[:-1]))[0];fr=Z[j]/(Z[j]-Z[j+1]);Yn=Yy[j]+fr*(Yy[j+1]-Yy[j])
    M=np.array([np.abs(Z[j[m]:j[m+1]]).max() for m in range(len(j)-1)])
    sd=np.abs(Yn[2:]-2*Yn[1:-1]+Yn[:-2])/(2*(M[1:]+M[:-1]))
    m=np.arange(len(sd));tilt=np.linalg.lstsq(np.c_[np.ones(len(sd)),(-1.)**m/np.sqrt(m+30),1/(m+30.)],sd,rcond=None)[0][0]
    al=(-1.)**np.arange(len(Yn));c=np.linalg.lstsq(np.c_[Yn**2,al/Yn,np.log(Yn),np.ones_like(Yn),al/Yn**3,Yn**-2,al/Yn**2],np.pi*np.arange(len(Yn)),rcond=None)[0]
    sg=-1 if im else 1;pr=np.exp(-sg*np.pi*k*k/2/lam)
    return f"kappa={k} tau1={t1} {name}: axis const to {spread:.0e}, centre to {spread2:.0e} | advance {C:.7f} formula {np.sqrt(abs(1-pr)):.7f} | tilt read from drawing {tilt:.4f} formula {np.sqrt(pr):.4f} | log coeff {c[2]:+.4f} doc {sg*k*k/2/lam:+.4f}"
if __name__=='__main__':
    J=[(k,t,n) for k,t in [(1.,1.),(.7,1.3),(1.4,.9),(1.2,2.),(.5,-.8)] for n in ('real','imag')]
    with Pool(3) as p:
        for l in p.imap(one,J): print(l,flush=True)
