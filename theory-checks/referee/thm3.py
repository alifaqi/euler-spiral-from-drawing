import numpy as np, sympy as sp
from scipy.integrate import solve_ivp
def curve(F0,segs,x0=np.zeros(3)):
    # segs: list of (length,k0,k1,t0,t1) local arc length; returns samples of x and frame
    y=np.r_[F0.ravel(),x0];X=[];FR=[]
    for L,k0,k1,t0,t1 in segs:
        f=lambda s,y:np.r_[(k0+k1*s)*y[3:6],-(k0+k1*s)*y[0:3]+(t0+t1*s)*y[6:9],-(t0+t1*s)*y[3:6],y[0:3]]
        so=solve_ivp(f,[0,L],y,rtol=1e-12,atol=1e-13,dense_output=True);S=np.linspace(0,L,401);Y=so.sol(S);X.append(Y[9:].T);FR.append(Y[:9].T.reshape(-1,3,3));y=Y[:,-1]
    return X,FR
M=np.diag([1,1,-1.])
def frame(T,N): return np.array([T,N,np.cross(T,N)])
# (a) degenerate joint, kappa != 0: osculating plane horizontal and tau=0
F=frame(np.array([1.,0,0]),np.array([0,1.,0]))
Xf,Ff=curve(F,[(2,.9,.3,0,.8)])            # forward from the joint
Xg,Fg=curve(F*np.array([[1],[-1],[1]])*1.0,[(0.001,1,0,0,0)])
def glue(F0,k0,k1a,k1b,t1a,t1b):
    # backward half: x(-s); frame of x(-r): integrate with s->-s
    def seg(k1,t1,sgn):
        f=lambda r,y:sgn*np.r_[(k0+k1*sgn*r)*y[3:6],-(k0+k1*sgn*r)*y[0:3]+(t1*sgn*r)*y[6:9],-(t1*sgn*r)*y[3:6],y[0:3]]
        so=solve_ivp(f,[0,2],np.r_[F0.ravel(),np.zeros(3)],rtol=1e-12,atol=1e-13,dense_output=True);return so.sol(np.linspace(0,2,401))
    return seg(k1a,t1a,-1),seg(k1b,t1b,1)
L,R=glue(F,.9,.3,.5,.8,-.4)
xR=R[9:].T;MR=xR@M
print("(a) kappa!=0 degenerate joint: x and glued curve share the drawing:",np.abs(xR[:,:2]-MR[:,:2]).max()==0,"; differ in depth by up to",round(np.abs(xR[:,2]-MR[:,2]).max(),3))
FM=np.array([M@F[0],M@F[1],-M@F[2]]);print("    frame jump at the joint:",np.abs(FM-F).max())
# (b) degenerate joint with kappa=0 and N oblique
ph=.7;F=frame(np.array([1.,0,0]),np.array([0,np.cos(ph),np.sin(ph)]))
c=[np.abs(sg*np.array([M@F[0]*sg,M@F[1],-M@F[2]])-F).max() for sg in (1,-1)]
print("(b) kappa=0, T_z=0, tau=0, oblique N: smallest frame jump of the glued curve over both sign choices:",round(min(c),3),"(T, kappa N, tau are continuous; T,N,B are not)")
# (c) symmetric fold arc: x(-s)=Mx(s) => as a curve, Mx is x traversed backwards
F=frame(np.array([0,0,1.]),np.array([1.,0,0]))
def seg(sgn,k,t1):
    f=lambda r,y:sgn*np.r_[k*y[3:6],-k*y[0:3]+t1*sgn*r*y[6:9],-t1*sgn*r*y[3:6],y[0:3]]
    return solve_ivp(f,[0,3],np.r_[F.ravel(),np.zeros(3)],rtol=1e-12,atol=1e-13,dense_output=True).sol(np.linspace(0,3,301))
a,b=seg(1,1.1,.8),seg(-1,1.1,.8)
print("(c) fold: max |x(-s)-Mx(s)| =",np.abs(b[9:].T-a[9:].T@M).max())
# (d) Lemma 3 series
r,k0,k1,t1,t0=sp.symbols('r k0 k1 t1 t0')
def ser(t0,n=7):
    T=sp.Matrix([0,0,1]);N=sp.Matrix([1,0,0]);B=sp.Matrix([0,1,0]);
    k=k0+k1*r;t=t0+t1*r
    Tn,Nn,Bn=T,N,B
    for i in range(n):
        tr=lambda v:v.applyfunc(lambda e:sum(sp.expand(e).coeff(r,j)*r**j for j in range(i+2)))
        I=lambda v:v.applyfunc(lambda e:sp.integrate(sp.expand(e),(r,0,r)))
        Tn,Nn,Bn=tr(T+I(k*Nn)),tr(N+I(-k*Tn+t*Bn)),tr(B+I(-t*Nn))
    return [sp.integrate(sp.expand(Tn[i]),(r,0,r)) for i in (0,1)]
n,b=ser(0);n=sp.expand(n);b=sp.expand(b)
c=sp.symbols('c');e=sp.expand(b-c*n**2);cs=sp.solve(e.coeff(r,4),c)[0]
print("(d) c =",sp.simplify(cs)," r^5 obstruction:",sp.simplify(e.coeff(r,5).subs(c,cs)),"; general r^3 coeff of b:",sp.simplify(sp.expand(ser(t0)[1]).coeff(r,3)))
# (e) exceptional family formula
K=lambda u:.6+.5*u
for th in (.6,1.2,2.3):
    st=np.sin(th);F=frame(np.array([st,0,np.cos(th)]),np.array([0,1.,0]))
    k=lambda s:st**2*K(s*st);t=lambda s:k(s)/np.tan(th)
    f=lambda s,y:np.r_[k(s)*y[3:6],-k(s)*y[0:3]+t(s)*y[6:9],-t(s)*y[3:6],y[0:3]]
    so=solve_ivp(f,[0,4/st],np.r_[F.ravel(),np.zeros(3)],rtol=1e-12,atol=1e-13).y[:,-1]
    if th==.6: ref=so[9:11]
    print("(e) theta",th,"end of drawing",so[9:11],"diff",np.abs(so[9:11]-ref).max())
