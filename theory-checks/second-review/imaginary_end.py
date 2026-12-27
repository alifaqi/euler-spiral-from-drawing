"""Check of the new lemma (imaginary end, used in Case C of Theorem 2).
Integrates t'=k n, n'=k t - lam rho b, b'=lam rho n (rho real) from t=0, (n,b) orthonormal, together with the
path p'=t, finds the crossings with the asymptotic line directly on the path, and compares
|Y(n+1)-2Y(n)+Y(n-1)|/(4 M_n) with sqrt(1+|alpha|^2). Also counts crossings against zeros of the phase."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
def run(k, lam, R):
    f=lambda r,y:np.concatenate([k*y[2:4], k*y[:2]-lam*r*y[4:6], lam*r*y[2:4], y[:2]])
    y0=np.array([0,0, 1,0, 0,1, 0,0],float)
    return solve_ivp(f,(0,R),y0,method='DOP853',rtol=1e-13,atol=1e-15,dense_output=True,max_step=.05)
for k,lam in ((1,1),(-.6,1.5),(1.4,.8),(.3,2)):
    R=60 if lam<=1 else 45
    s=run(k,lam,R); r=R; y=s.y[:,-1]; Om=np.sqrt(lam**2*r**2-k**2); mu=-lam*k/Om**2
    m=(lam*r*y[:2]-k*y[4:6])/Om; al=m-mu/Om*y[2:4]            # Lemma A(a), error O(rho^-5)
    a=np.hypot(*al); yh=al/a; xh=np.array([yh[1],-yh[0]])
    p=lambda q:s.sol(q)[6:8]
    # line: add back the oscillating term, error O(rho^-4)
    x0=np.mean([xh@(p(q)+k/(lam**2*q*q-k*k)*s.sol(q)[2:4]) for q in np.linspace(R-2,R,200)])
    X=lambda q:xh@p(q)-x0
    lo=R*.15; g=np.linspace(lo,R*.97,60000); v=xh@s.sol(g)[6:8]-x0
    i=np.nonzero(v[:-1]*v[1:]<0)[0]; c=np.array([brentq(X,g[j],g[j+1],xtol=1e-14) for j in i])
    Y=np.array([yh@p(q) for q in c]); M=np.array([np.abs(v[(g>c[j])&(g<c[j+1])]).max() for j in range(len(c)-1)])
    rat=np.abs(Y[2:]-2*Y[1:-1]+Y[:-2])/(4*M[1:])
    Phi=lambda q:.5*(q*np.sqrt(lam**2*q*q-k*k)-k*k/lam*np.log(lam*q+np.sqrt(lam**2*q*q-k*k)))
    adv=np.diff(Phi(c))/np.pi
    inv=[np.abs(np.outer(z[2:4],z[2:4])+np.outer(z[4:6],z[4:6])-np.outer(z[:2],z[:2])-np.eye(2)).max() for z in s.y.T[::50]]
    print(f'k={k} lam={lam} |alpha|={a:.4f} sqrt(1+a^2)={np.sqrt(1+a*a):.5f} ratio first/last {rat[:4].mean():.5f} {rat[-4:].mean():.5f} max error, crossings 1-50: {np.abs(rat[:50]-np.sqrt(1+a*a)).max():.3f}, last 50: {np.abs(rat[-50:]-np.sqrt(1+a*a)).max():.3f}; crossings {len(c)}, phase advance/pi in [{adv.min():.6f},{adv.max():.6f}]; invariant err {max(inv):.1e}')
