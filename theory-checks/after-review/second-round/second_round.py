# Checks for the second Astra report. Independent of the paper's proofs.
import numpy as np, sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
pi=np.pi
# 1. five-turn straight path: run lengths, and uniqueness of (p,q) from two consecutive runs
R=lambda j:quad(lambda v:np.sin(v)/np.sqrt(2*((j-.5)*pi+v)),0,pi)[0]
print('run lengths',[round(R(j),6) for j in (1,2,3,4)])
I=lambda p,q,j:quad(lambda v:np.sin(v)/np.sqrt(p+q*(j*pi+v)),0,pi)[0]
# for each q solve p from the first run, look at the second: must be strictly monotone in q
p0,q0=5*pi,2.
rows=[]
for q in np.linspace(-1.5,12,28):
    f=lambda p:I(p,q,0)-I(p0,q0,0)
    lo=max(0,-2*pi*q)+1e-9
    try: p=brentq(f,lo,400)
    except ValueError: continue
    rows.append((q,I(p,q,1)-I(p0,q0,1)))
rows=np.array(rows); print('second run minus target strictly monotone in q:',bool((np.diff(rows[:,1])<0).all() or (np.diff(rows[:,1])>0).all()),'range of q',rows[0,0],rows[-1,0])
# report's identity (log F)''
F=lambda x,k:quad(lambda v:np.sin(v)*(x+v)**(-.5-k),0,pi)[0]
for x in (.1,1,5):
    f0,f1,f2=F(x,0),-.5*F(x,1),.75*F(x,2); E1=F(x,1)/f0;E2=F(x,2)/f0
    print('logF\'\'',round(f2/f0-(f1/f0)**2,8),round(.75*E2-.25*E1**2,8))
# 2. L and Phi contain logarithms
s,l,d,b,c=sp.symbols('s lambda delta b c',positive=True); W=sp.sqrt(l**2*s**2+d**2);H=sp.asinh(l*s/d)
print('L',sp.simplify(sp.diff(c*W/l-d*b/l*H,s)-(l*s*c-d*b)/W),' Phi',sp.simplify(sp.diff(s*W/2+d**2/(2*l)*H,s)-W))
# 3. Case A: rescaled tail of an obliquely seen flat spiral (ii) and of an axis view (i)
def tail(lam,beta,az,S=60.):
    # delta=0, e constant; e = axis with e_z=az
    e=np.array([0,np.sqrt(1-az*az),az]); h=np.array([1.,0,0]); k=np.cross(e,h)
    sb,cb=np.sin(beta),np.cos(beta)
    # e'=0, N'=lam s f, f'=-lam s N : N=cos(P)h+sin(P)k, f=-sin(P)h+cos(P)k, P=lam s^2/2 ; T=cb e - sb f
    f=lambda s,y:(lambda P:(cb*e-sb*(-np.sin(P)*h+np.cos(P)*k))[:2])(lam*s*s/2)
    sol=solve_ivp(f,(0,S*6),[0,0],method='DOP853',rtol=1e-11,atol=1e-13,dense_output=True,max_step=.05/lam if S<50 else .02)
    s=np.linspace(S*5,S*6,400001); g=sol.sol(s).T
    P=lam*s*s/2; N=np.outer(np.cos(P),h)+np.outer(np.sin(P),k); 
    inf=(g+ (sb/(lam*s))[:,None]*N[:,:2]).mean(0)   # Lemma 1: x -> p + L a - kappa/Omega^2 N
    s=np.linspace(2,S,600001); r=sol.sol(s).T-inf
    th=np.unwrap(np.arctan2(r[:,1],r[:,0])); n=np.abs(th-th[0])/pi
    z=np.sqrt(n)[:,None]*r; m=s>S*.8
    q=np.linalg.norm(z[m],axis=1); u=1/np.sqrt(2*pi*lam)
    print('lam=%.2f beta=%.2f az=%.2f: n-lam s^2/2pi in [%.2f,%.2f]; scaled tail radii %.4f..%.4f, predicted %.4f..%.4f'%(lam,beta,az,(n-lam*s*s/2/pi).min(),(n-lam*s*s/2/pi).max(),q.min(),q.max(),abs(sb*az)*u,abs(sb)*u))
tail(1.,pi/2,.4,20.); tail(1.4,pi/2,-.75,20.); tail(1.,.8,1.,20.)
# half-turn endpoints alone would give two points only: r(theta0+pi j) lies on one line by definition.
# 4. ratio formula of Step 2, type G: |cot beta| = V/(2 pi C0 U), lambda = sin^2 beta/(2 pi U^2)
C0,B,lm=sp.symbols('C0 B lam',positive=True); U=sp.sin(B)/sp.sqrt(2*sp.pi*lm);V=C0*sp.cos(B)*sp.sqrt(2*sp.pi/lm)
print('ratio',sp.simplify(V/(2*sp.pi*C0*U)-sp.cot(B)),sp.simplify(sp.sin(B)**2/(2*sp.pi*U**2)-lm))
# 5. fold symmetry: frame (-MT(-r),MN(-r),MB(-r)) solves the same system when kappa const, tau odd
r=sp.symbols('r');K,q=sp.symbols('K q');T,N,Bn=[sp.Function(x) for x in 'TNB']
rep=lambda ex:ex.doit()
dT=lambda x:K*N(x);dN=lambda x:-K*T(x)+q*x*Bn(x);dB=lambda x:-q*x*N(x)
# derivative of X(-r) is -X'(-r); M is a constant linear map and is left out
a,bn,cn=-T(-r),N(-r),Bn(-r)
print('fold symmetry',sp.expand(dT(-r)-K*bn),sp.expand(-dN(-r)-(-K*a+q*r*cn)),sp.expand(-dB(-r)+q*r*bn))
