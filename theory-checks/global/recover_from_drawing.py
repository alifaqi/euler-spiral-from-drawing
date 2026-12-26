# Recover (a_z, lambda, |sin b|, log-drift) from the bare 2D path only, via the invariants used in the proof.
import numpy as np, sys
import asym_lib; from asym_lib import run,limit_axis,rot
typ,seed,S=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); asym_lib.rng=rng=np.random.default_rng(seed)
beta={'G':rng.uniform(.4,1.2)*rng.choice([1,-1]),'P':np.pi/2,'Q':0.}[typ]; lam,dl=rng.uniform(.8,1.5),rng.uniform(.4,1.)*rng.choice([1,-1])
while 1:
    F0=rot(); sol=run(lam,beta,dl,F0,S);a=limit_axis(sol,S,lam,beta,dl)
    if .2<abs(a[2])<.9: break
s=np.linspace(S/6,S,500001);P=sol.sol(s)[9:11].T
d=P[-1]-P[len(P)//2];d/=np.linalg.norm(d); W=2 if typ!='P' else 1
for _ in range(8):
    xh=np.array([-d[1],d[0]]);X=P@xh;Y=P@d                 # x-hat = z x d-hat
    i=np.nonzero((X[1:-1]-X[:-2])*(X[2:]-X[1:-1])<0)[0]+1
    mid=(X[i[2:]]+2*X[i[1:-1]]+X[i[:-2]])/4;ym=Y[i[1:-1]];w=1/np.abs(X[i[2:]]-X[i[1:-1]]);c=np.polyfit(ym,mid,1,w=w);d=d+c[0]*xh;d/=np.linalg.norm(d)
X=X-np.polyval(c,0) if abs(c[0])<1e-9 else X-np.average(mid,weights=w**2)
i=np.nonzero(np.sign(X[:-1])!=np.sign(X[1:]))[0];q=X[i]/(X[i]-X[i+1]);y=Y[i]+q*(Y[i+1]-Y[i]);down=X[i]>0
M=np.array([np.abs(X[p:r+1]).max() for p,r in zip(i[:-1],i[1:])]);N=len(y);n=np.arange(N)+20.
D=y[2:]-2*y[1:-1]+y[:-2];alt=(D[1:-1]-(D[:-2]+D[2:])/2)/2; sg=np.where(down[2:-2],1,-1)
az=np.mean((alt*sg/(2*(M[2:-1]+M[1:-2])))[-200:]);C=np.sqrt(1-az**2)
yb=(y[1:]+y[:-1])/2;nb=n[:-1]+.5
def drift_fit():
    # n = (lam/2pi) s^2 + (del^2/4 pi lam) log s + c with s = s(yb): fit yb = A s - J log s + c, s from the zero count, for the best index shift
    best=None
    for sh in np.linspace(-60,60,4801):
        m=nb+sh
        if m[0]<=1: continue
        r=np.sqrt(m);B=np.c_[r,np.log(m),m**0,1/m];w=np.linalg.lstsq(B,yb,rcond=None);e=w[1][0] if len(w[1]) else np.inf
        if best is None or e<best[0]: best=(e,w[0],sh)
    return best[1]
fit=lambda b,v:np.linalg.lstsq(np.c_[tuple(b)],v,rcond=None)[0]
cy=fit([np.sqrt(nb),np.log(nb),nb**0,np.log(nb)/np.sqrt(nb),1/np.sqrt(nb)],yb)
if typ=='Q': J=1/fit([nb,np.log(nb),nb**0],1/M)[0]; L=2*np.pi*C**2/cy[0]**2; out=[('|delta|',abs(dl),2*np.pi*L*J)]
else:
    J=1/fit([nb,np.sqrt(nb),np.log(nb),nb**0],1/M**2)[0]    # S^2/(2 pi lam)
    if typ=='P': L=1/(2*np.pi*J); cy=fit([np.log(nb),nb**0,np.log(nb)/nb,1/nb],yb); out=[('C|delta|/lam*lam/C',abs(dl),abs(cy[0])*2*L/C)]
    else:
        g=drift_fit();cy[0]=g[0];drift=2*g[1];cot=cy[0]/np.sqrt(J)/(2*np.pi*C); sb=1/np.hypot(1,cot);L=sb**2/(2*np.pi*J); out=[('|sin b|',abs(np.sin(beta)),sb),('C*delta*sin b/lam (log drift)',C*dl*np.sin(beta)/lam*np.sign(np.cos(beta))*-1,drift)]
print(typ,'a_z %.4f -> %.4f'%(a[2],az),'| lambda %.4f -> %.4f'%(lam,L),*['| %s %.4f -> %.4f'%o for o in out])
