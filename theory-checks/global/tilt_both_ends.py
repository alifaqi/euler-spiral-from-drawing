# tilt a_z = second difference /(4M) at the real and the imaginary end, folding case (kappa=k, tau=t1*s, T(0)=z)
import numpy as np
from scipy.integrate import solve_ivp
def run(k,t1,imag,S=90.):
    def f(s,y):
        T,N,B=y[0:2],y[2:4],y[4:6]
        return np.r_[k*N,(k if imag else -k)*T+(-1 if imag else 1)*t1*s*B,(1 if imag else -1)*t1*s*N,T]
    sol=solve_ivp(f,(0,S),np.r_[0,0,1,0,0,1,0,0.],method='DOP853',rtol=1e-12,atol=1e-14,dense_output=True)
    s=np.linspace(S/6,S,400001);P=sol.sol(s)[6:].T
    d=P[-1]-P[len(P)//2];d/=np.linalg.norm(d)
    for _ in range(8):
        xh=np.array([-d[1],d[0]]);X=P@xh;Y=P@d;i=np.nonzero((X[1:-1]-X[:-2])*(X[2:]-X[1:-1])<0)[0]+1
        mid=(X[i[2:]]+2*X[i[1:-1]]+X[i[:-2]])/4;ym=Y[i[1:-1]];w=1/np.abs(X[i[2:]]-X[i[1:-1]]);c=np.polyfit(ym,mid,1,w=w);d=d+c[0]*xh;d/=np.linalg.norm(d)
    X=X-np.average(mid,weights=w**2);i=np.nonzero(np.sign(X[:-1])!=np.sign(X[1:]))[0];q=X[i]/(X[i]-X[i+1]);y=Y[i]+q*(Y[i+1]-Y[i])
    M=np.array([np.abs(X[a:b+1]).max() for a,b in zip(i[:-1],i[1:])]);D=y[2:]-2*y[1:-1]+y[:-2];alt=(D[1:-1]-(D[:-2]+D[2:])/2)/2
    return np.median((np.abs(alt)/(2*(M[2:-1]+M[1:-2])))[-200:])
for k,t in((1,1),(.9,1.1),(.6,1.4)):
    r,im=run(k,t,0),run(k,t,1);e=np.exp(np.pi*k*k/(4*t));print(k,t,'real %.4f (pred %.4f)  imaginary %.4f (pred %.4f)'%(r,1/e,im,e))
