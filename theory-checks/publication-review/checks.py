# Checks of the mathematical points in the pre-submission review (26 Dec 2026)
import numpy as np, sympy as sp, itertools
from scipy.integrate import solve_ivp, quad
from scipy.optimize import fsolve, least_squares
np.set_printoptions(precision=6,suppress=True)
M=np.diag([1.,1.,-1.])
def frenet(ks,ts,ls,F0,x0=np.zeros(3),n=400):
    """piecewise affine kappa,tau with node values ks,ts and segment lengths ls; returns s,x,T,N,B,kappa,tau"""
    y=np.r_[F0.T.ravel(),x0]; S=[0.];out=[]
    for i,l in enumerate(ls):
        k=lambda s:ks[i]+(ks[i+1]-ks[i])*s/l; t=lambda s:ts[i]+(ts[i+1]-ts[i])*s/l
        f=lambda s,y:np.r_[k(s)*y[3:6],-k(s)*y[:3]+t(s)*y[6:9],-t(s)*y[3:6],y[:3]]
        g=np.linspace(0,l,n+1); o=solve_ivp(f,(0,l),y,method='DOP853',rtol=1e-12,atol=1e-13,t_eval=g)
        a=np.c_[S[-1]+g,o.y.T,k(g),t(g)]; out.append(a if i==0 else a[1:]); S.append(S[-1]+l); y=o.y[:,-1]
    return np.vstack(out),np.array(S)
print('--- 1. redundant joint: helix cut at an interior point')
F=np.linalg.qr(np.random.default_rng(1).normal(size=(3,3)))[0]; F*=np.sign(np.linalg.det(F))
a,_=frenet([1.,1.],[.6,.6],[4.],F,n=800); b,_=frenet([1.,1.,1.],[.6,.6,.6],[1.5,2.5],F,n=800)
print('same end point and frame:',abs(a[-1,1:13]-b[-1,1:13]).max())

print('--- A. curve with two interior degenerate points: 8 lifts')
F0=np.eye(3)   # columns T=e_x, N=e_y, B=z : degenerate at s=0 when tau=0
def mid(p):
    t2,k2=p; a,S=frenet([1.,1.3,k2,.8],[0.,1.,t2,0.],[1.2,1.5,1.3],F0,n=50); return a[-1][[3,6]]   # T_z, N_z at the end
for g in [(-1.,1.),(-2.,.5),(-1.5,2.),(-.5,-1.),(-3,1.5)]:
    p,info,ok,_=fsolve(mid,g,full_output=True,xtol=1e-13)
    if ok==1 and abs(p).max()<8 and abs(p[1]-0)>.05: break
print('solution tau2,kappa2',p,'residual',mid(p))
m,S=frenet([1.,1.3,p[1],.8],[0.,1.,p[0],0.],[1.2,1.5,1.3],F0)
R=np.c_[m[-1,1:4],m[-1,4:7],m[-1,7:10]]
r,_=frenet([.8,1.4],[0.,.9],[1.5],R,m[-1,10:13])               # right end
l,_=frenet([1.,.7],[0.,.8],[1.5],np.c_[-F0[:,0],F0[:,1],-F0[:,2]])   # left end, run backwards from s=0
# left part as a forward curve: reverse, T->-T, B->-B, tau stays
L=l[::-1].copy(); L[:,1:4]*=-1; L[:,7:10]*=-1; L[:,0]=-L[:,0]
C=[L,m,r]; r[:,0]+=m[-1,0]
def joinjump(A,Bb): # jumps in T, kappa N, tau
    e,f=A[-1],Bb[0]; return max(abs(e[1:4]-f[1:4]).max(),abs(e[13]*e[4:7]-f[13]*f[4:7]).max(),abs(e[14]-f[14]))
print('jumps of the original at the two points',joinjump(L,m),joinjump(m,r))
def mirror(a): b=a.copy(); b[:,[3,6,12]]*=-1; b[:,7:10]=-(a[:,7:10]@M); b[:,14]*=-1; return b  # T,N,x mirrored, B->-MB
lifts={}
for sg in itertools.product([1,-1],repeat=3):
    P=[c if q>0 else mirror(c) for c,q in zip(C,sg)]
    P=[q.copy() for q in P]
    for i in (1,2): P[i][:,12]+=P[i-1][-1,12]-P[i][0,12]
    lifts[sg]=(np.vstack([q[:,10:13] for q in P]),max(joinjump(P[0],P[1]),joinjump(P[1],P[2])))
X=[v[0] for v in lifts.values()]
print('largest jump in T, kappa N, tau over the 8 lifts',max(v[1] for v in lifts.values()))
print('drawings equal:',max(abs(x[:,:2]-X[0][:,:2]).max() for x in X))
D=[np.std((x-y)[:,2]) for x,y in itertools.combinations(X,2)]
print('smallest rms depth difference between two of the 8, after depth translation: %.4f'%min(D))
print('T_z range on the three intervals',[np.ptp(c[:,3]).round(4) for c in C])

print('--- B. instability example')
al=np.radians(.1); t=np.linspace(-np.pi,np.pi,200001)
def h(q,al): return np.c_[np.cos(t),np.cos(al)*np.sin(t)+q*np.sin(al)*t,-np.sin(al)*np.sin(t)+q*np.cos(al)*t]
def rms(v): return np.sqrt(np.trapezoid((v**2).sum(1),t)/(2*np.pi))
for d in (4.,1.,.1,.01):
    a_=np.radians(d);x1,x2=h(1,a_),h(2,a_); im=np.linalg.norm((x2-x1)[:,:2],axis=1).max()
    e=x2-x1; e[:,2]-=np.trapezoid(e[:,2],t)/(2*np.pi); f=x2-x1@M; f[:,2]-=np.trapezoid(f[:,2],t)/(2*np.pi)
    len1=2*np.pi*np.sqrt(2)
    print('tilt %5.2f deg: image gap %.6f (pi sin a %.6f) = %.4f%% of 2pi; rms 3D %.6f (pi/sqrt3 %.6f) = %.3f%% of length; mirror rms %.3f'%(d,im,np.pi*np.sin(a_),im/2/np.pi*100,rms(e),np.pi/3**.5,rms(e)/len1*100,rms(f)))
# best rotation too (shape error)
x1,x2=h(1,al),h(2,al); A=x1-x1.mean(0);Bq=x2-x2.mean(0); s_=np.linalg.svd(A.T@Bq,compute_uv=False)
print('shape error after best rotation/reflection: %.2f%% of length'%(np.sqrt(((A**2).sum()+(Bq**2).sum()-2*s_.sum())/len(t))/len1*100))
def curv(q,a_): 
    x=-np.sin(t);y=np.cos(a_)*np.cos(t)+q*np.sin(a_);xx=-np.cos(t);yy=-np.cos(a_)*np.sin(t);return (x*yy-y*xx)/(x*x+y*y)**1.5
print('drawing curvature range at 0.1 deg: q=1',curv(1,al).min(),curv(1,al).max(),' q=2',curv(2,al).min(),curv(2,al).max())

print('--- 2. approximation of a C2 drawing by piecewise planar Euler spirals, and all its tilted lifts')
f=lambda x:np.sin(3*x)+.3*x**2; Ln=quad(lambda x:np.sqrt(1+(3*np.cos(3*x)+.6*x)**2),0,3)[0]
sl=solve_ivp(lambda s,x:1/np.sqrt(1+(3*np.cos(3*x)+.6*x)**2),(0,Ln),[0.],method='DOP853',rtol=1e-12,atol=1e-13,dense_output=True)
Kf=lambda s:(lambda x:(-9*np.sin(3*x)+.6)/(1+(3*np.cos(3*x)+.6*x)**2)**1.5)(sl.sol(s)[0])
th0=np.arctan(3.)
g=np.linspace(0,Ln,40001)
for n in (10,20,40,80,160):
    nd=np.linspace(0,Ln,n+1);Kh=np.interp(g,nd,Kf(nd));eps=abs(Kh-Kf(g)).max()
    ct=lambda y:np.r_[0,np.cumsum((y[1:]+y[:-1])/2*np.diff(g))]
    th=th0+ct(Kh);xy=np.c_[ct(np.cos(th)),ct(np.sin(th))];x=sl.sol(g)[0]
    err=np.linalg.norm(xy-np.c_[x,f(x)],axis=1).max(); print('%4d segments: curvature error %.4f, position error %.5f, bound L^2/2*eps %.4f'%(n,eps,err,Ln**2/2*eps))
# the tilted lift of the 20-segment spiral obeys Frenet with kappa=sin^2 K, tau=cot kappa
n=20;nd=np.linspace(0,Ln,n+1);thv=.7; ks=np.sin(thv)**2*Kf(nd); ts=ks/np.tan(thv)
F1=np.c_[[np.sin(thv)*np.cos(th0),np.sin(thv)*np.sin(th0),np.cos(thv)],[-np.sin(th0),np.cos(th0),0.],[0,0,0]];F1[:,2]=np.cross(F1[:,0],F1[:,1])
a,_=frenet(ks,ts,np.diff(nd)/np.sin(thv),F1,n=200)
Kh=np.interp(g,nd,Kf(nd));th=th0+ct(Kh);xy=np.c_[ct(np.cos(th)),ct(np.sin(th))]
u=a[:,0]*np.sin(thv); e=np.c_[np.interp(u,g,xy[:,0]),np.interp(u,g,xy[:,1])]-a[:,10:12]
print('tilted lift: drawing differs from the planar one by %.1e, depth/length slope error %.1e'%(abs(e).max(),abs(a[:,12]-a[:,0]*np.cos(thv)).max()))

print('--- 3. identity behind (17)')
rho,l_,K=sp.symbols('rho lambda kappa',positive=True); Om=sp.sqrt(l_**2*rho**2-K**2);mu=-l_*K/Om**2
m_,n_,v_,al_=sp.symbols('m n v alpha')
tt=(l_*rho*m_-K*v_)/Om
lhs=tt-l_*rho/Om*al_+sp.diff(K/Om**2,rho)*n_+K/Om**2*Om*v_
print('G-L a+k n/O^2 derivative minus claimed:',sp.simplify(lhs-(l_*rho/Om*(m_-al_)+sp.diff(K/Om**2,rho)*n_)),'; bracket + 3 k l^2 rho/O^4 =',sp.simplify(l_*rho*mu/Om**2+sp.diff(K/Om**2,rho)+3*K*l_**2*rho/Om**4))
