# errors of the new Lemma 1 (exact primitives L, Phi), both real and imaginary ends
import numpy as np
from scipy.integrate import solve_ivp
from numpy.linalg import norm
rng=np.random.default_rng(3)
def run(lam,b,c,d,S=(10,20,40)):
    # integrate from 0; states e,N,f,x,L,Phi
    Q,_=np.linalg.qr(rng.normal(size=(3,3))); 
    if np.linalg.det(Q)<0: Q[:,0]*=-1
    def f(s,y):
        e,N,F=y[:3],y[3:6],y[6:9]; W=np.sqrt(lam**2*s*s+d*d); tau=c*lam*s-b*d
        return np.concatenate([d*N,lam*s*F-d*e,-lam*s*N,c*e-b*F,[(tau/W if W>0 else 0)],[W]])
    y0=np.concatenate([Q[:,0],Q[:,1],Q[:,2],np.zeros(5)])
    sol=solve_ivp(f,(0,100),y0,method='DOP853',rtol=1e-13,atol=1e-14,t_eval=sorted(list(S)+[100.0]))
    Y=dict(zip(np.round(sol.t,9),sol.y.T))
    def AR(s,y):
        W=np.sqrt(lam**2*s*s+d*d); e,N,F=y[:3],y[3:6],y[6:9]
        return (lam*s*e+d*F)/W, N,(lam*s*F-d*e)/W,W
    y=Y[100.0]; A,N,R,W=AR(100.0,y); a=A+lam*d/W**3*N; a=a/norm(a); E=np.exp(1j*y[13-0])*(N+1j*R)
    k=lambda s:(b*lam*s+c*d)
    # p fitted at s=400
    V0=lambda ph:(np.exp(-1j*ph)*E).real; R0=lambda ph:(np.exp(-1j*ph)*E).imag
    p=y[9:12]-a*y[12]+k(100.)/W**2*V0(y[13])
    out=[]
    for s in S:
        y=Y[s]; W=np.sqrt(lam**2*s*s+d*d)
        ex=norm(y[9:12]-(p+a*y[12]-k(s)/W**2*V0(y[13])))
        T=c*y[:3]-b*y[6:9]; eT=norm(T-((c*lam*s-b*d)/W*a-k(s)/W*R0(y[13])))
        out.append((ex*s**(3 if b else 4),eT*s**3))
    return out
for name,(lam,be,d) in {'G':(1.1,.7,.8),'G2':(.6,2.2,-1.1),'P':(1.,np.pi/2,.9),'Q':(1.3,0,1.),'Q-':(.8,np.pi,-.7)}.items():
    b,c=np.sin(be),np.cos(be)
    if abs(b)<1e-12:b=0.
    if abs(c)<1e-12:c=0.
    o=run(lam,b,c,d); print(name,'scaled position error',['%.3f'%q[0] for q in o],'scaled tangent error',['%.3f'%q[1] for q in o])
# imaginary end
def imag(K,t1):
    def f(r,y):
        t,n,b=y[:2],y[2:4],y[4:6]; W=np.sqrt(max(t1*t1*r*r-K*K,0)); 
        return np.concatenate([K*n,K*t-t1*r*b,t1*r*n,t,[W],[(t1*r/W if r>r0 else 0)]])
    r0=2*abs(K)/t1
    y0=np.concatenate([[0,0],[-1,0],[0,-1],[0,0],[0,0]]).astype(float)
    s0=solve_ivp(f,(0,r0),y0,method='DOP853',rtol=1e-13,atol=1e-14).y[:,-1]; s0[8:]=0
    S=[10,20,40,100.]
    so=solve_ivp(f,(r0*(1+1e-12),100),s0,method='DOP853',rtol=1e-13,atol=1e-14,t_eval=S)
    g=lambda y,r:(np.sqrt(t1*t1*r*r-K*K))
    y=so.y[:,-1]; r=100.; W=g(y,r); t,n,b=y[:2],y[2:4],y[4:6]
    A=(t1*r*t-K*b)/W; R=(K*t-t1*r*b)/W; A=A+t1*K/W**3*n; E=np.exp(1j*y[8])*(n+1j*R); H,J=E.real,E.imag
    print('imag K=%.2f t1=%.2f |alpha|^2=%.6f  exp(pi K^2/2t1)-1=%.6f'%(K,t1,A@A,np.exp(np.pi*K*K/2/t1)-1),' identity error %.1e'%abs(np.outer(H,H)+np.outer(J,J)-np.eye(2)-np.outer(A,A)).max(), 'full identity %.1e'%abs(np.outer(n,n)+np.outer(b,b)-np.outer(t,t)-np.eye(2)).max())
    pp=y[6:8]-A*y[9]+K/W**2*(np.exp(-1j*y[8])*E).real
    print('   scaled position error', ['%.3f'%(norm(so.y[6:8,i]-(pp+A*so.y[9,i]-K/(t1*t1*S[i]**2-K*K)*(np.exp(-1j*so.y[8,i])*E).real))*S[i]**4) for i in range(3)])
imag(.7,1.); imag(1.,1.3)
