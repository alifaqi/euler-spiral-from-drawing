# kappa = k const, tau = t1*s, T(0)=z (folding case). (1) Pi x(s) even; (2) on s=i*rho the drawing is real, and its phase has the OPPOSITE log sign.
import numpy as np
from scipy.integrate import solve_ivp
k,t1=0.9,1.1; lam=t1; dl=k
S=140.
# real s: horizontal rows of T,N,B : start (0,1,0),(0,0,1)
def rhsR(s,y):
    T,N,B=y[0:2],y[2:4],y[4:6]; return np.r_[k*N,-k*T+t1*s*B,-t1*s*N,T]
def rhsI(r,y):     # T=i*..., real system: T'=kN~, N~'=kT-t1 r B~, B~'=t1 r N~ ; drawing' = real T-part
    T,N,B=y[0:2],y[2:4],y[4:6]; return np.r_[k*N,k*T-t1*r*B,t1*r*N,T]
y0=np.r_[0,0,1,0,0,1,0,0.]
kw=dict(method='DOP853',rtol=1e-12,atol=1e-14,dense_output=True)
p,m,q=[solve_ivp(f,(0,e),y0,**kw) for f,e in((rhsR,S),(rhsR,-S),(rhsI,S))]
s=np.linspace(0,30,500);print('evenness of drawing in s',np.abs(p.sol(s)[6:]-m.sol(-s)[6:]).max())
# analytic check that rhsI is the continuation: Pi x(s)=G(s^2): compare Taylor via polynomial fit in y=s^2
y=np.linspace(0,.25,40);c=np.polyfit(y,p.sol(np.sqrt(y))[6:].T,8)
r=np.linspace(0,.3,7);pred=np.array([np.polyval(c[:,j],-r**2) for j in(0,1)]);got=q.sol(r)[6:]
print('continuation: G(-r^2) vs -ode',np.abs(pred+got).max(),'(sign convention: d/d rho of Pi x(i rho) = i T_xy)')
row=q.sol(np.linspace(1,S,50));print('row invariant T^2-N^2-B^2',[(row[j]**2-row[2+j]**2-row[4+j]**2).round(8).min() for j in(0,1)])
for name,sol in(('real s',p),('imaginary s',q)):
    s=np.linspace(15,S,600001);Y=sol.sol(s);v=Y[6:8].T;A=Y[:2].T[-200000:].mean(0)
    d=A/np.linalg.norm(A);xh=np.array([d[1],-d[0]])
    X=v@xh
    for _ in range(5):
        j=np.nonzero((X[1:-1]-X[:-2])*(X[2:]-X[1:-1])<0)[0]+1;mid=(X[j[2:]]+2*X[j[1:-1]]+X[j[:-2]])/4;yy=(v@d)[j[1:-1]]
        c=np.polyfit(yy,mid,1,w=yy**2);d=d+c[0]*xh;d/=np.linalg.norm(d);xh=np.array([d[1],-d[0]]);X=v@xh
    X=X-np.average((X[j[2:]]+2*X[j[1:-1]]+X[j[:-2]])/4,weights=yy**2)
    i=np.nonzero(np.sign(X[:-1])!=np.sign(X[1:]))[0];w=X[i]/(X[i]-X[i+1]);yz=(v@d)[i]+w*((v@d)[i+1]-(v@d)[i])
    yz=np.abs((yz[1:]+yz[:-1])/2);n=np.pi*(np.arange(len(yz))+.5)
    M=np.c_[yz**2,yz,np.log(yz),np.ones_like(yz)];co=np.linalg.lstsq(M,n,rcond=None)[0]
    print(name,'log coefficient of the turn count vs distance: %.4f'%co[2],' predicted %.4f'%((1 if name[0]=='r' else -1)*dl**2/(2*lam)))
