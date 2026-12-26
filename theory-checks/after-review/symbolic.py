import sympy as sp
s,l,b0,k0,k1,t0,t1=sp.symbols('s lambda beta k0 k1 t0 t1',real=True)
T,N,B=[sp.Matrix([1,0,0]),sp.Matrix([0,1,0]),sp.Matrix([0,0,1])]
k=k0+k1*s; t=t0+t1*s
# derivative of vector with frame components v(s)
def D(v): 
    x,y,z=v; return sp.Matrix([sp.diff(x,s)-k*y, sp.diff(y,s)+k*x-t*z, sp.diff(z,s)+t*y])
W=sp.sqrt(k**2+t**2)
A=(t*T+k*B)/W; R=(t*B-k*T)/W; mu=(k1*t0-k0*t1)/W**2
z=lambda v: sp.simplify(v)==sp.zeros(3,1)
print('A=mu R',z(D(A)-mu*R),' N=W R',z(D(N)-W*R),' R=-W N-mu A',z(D(R)+W*N+mu*A),' T',z(T-(t*A-k*R)/W),' right-handed',sp.simplify(A.cross(N)-R)==sp.zeros(3,1))
om=t*T+k*B
print('omega second derivative',sp.simplify(D(D(om))).T,'(nonzero -> not affine in space)')
# hyperbolic version for s=i rho : t'=kn, n'=kt-t1 r b, b'=t1 r n
r,K,tau=sp.symbols('r K tau',positive=True)
def H(v): x,y,z=v; return sp.Matrix([sp.diff(x,r)+K*y, sp.diff(y,r)+K*x+tau*r*z, sp.diff(z,r)-tau*r*y])  # comps along (t,n,b)
# t'=K n ; n'=K t - tau r b ; b' = tau r n
W=sp.sqrt(tau**2*r**2-K**2)
A=sp.Matrix([tau*r,0,-K])/W; R=sp.Matrix([K,0,-tau*r])/W; n=sp.Matrix([0,1,0]); tt=sp.Matrix([1,0,0]); m=-tau*K/W**2
def Dh(v):
    x,y,z=v; return sp.Matrix([sp.diff(x,r)+K*y, sp.diff(y,r)+K*x+tau*r*z, sp.diff(z,r)-tau*r*y])
print('hyperbolic', [sp.simplify(e)==sp.zeros(3,1) for e in (Dh(A)-m*R, Dh(n)-W*R, Dh(R)+W*n-m*A, tt-(tau*r*A-K*R)/W)])
# referee's helix example
u=sp.symbols('t',real=True)
x=sp.Matrix([sp.cos(u),u,sp.sin(u)]); x1,x2,x3=[x.diff(u,i) for i in (1,2,3)]
c=x1.cross(x2); print('kappa^2',sp.simplify(c.dot(c)/x1.dot(x1)**3),'tau',sp.simplify(c.dot(x3)/c.dot(c)))
Kp=sp.cos(u)/(1+sp.sin(u)**2)**sp.Rational(3,2); print('K',sp.series(Kp,u,0,5))
# spinor
S=sp.symbols('S',real=True); lam,dl=sp.symbols('lam dl',positive=True)
ur,ui,vr,vi=[sp.Function(q)(S) for q in ('ur','ui','vr','vi')]
U=ur+sp.I*ui; V=vr+sp.I*vi
dU=(lam*S*U+dl*V)/(2*sp.I); dV=(dl*U-lam*S*V)/(2*sp.I)
rep={}
for f,e in ((ur,dU),(vr,dV)): pass
du_r,du_i=sp.expand(dU).as_real_imag(); 
def re(e): e=sp.expand(e); return e.subs(sp.I,0)
def im(e): e=sp.expand(e); return sp.expand((e-re(e))/sp.I)
sub={ur.diff(S):re(dU),ui.diff(S):im(dU),vr.diff(S):re(dV),vi.diff(S):im(dV)}
y1=ur**2+ui**2-vr**2-vi**2; uv=sp.expand((ur-sp.I*ui)*V); y2=2*im(uv); y3=2*re(uv)
d=lambda y: sp.expand(y.diff(S).subs(sub))
print('spinor', sp.simplify(d(y1)-dl*y2), sp.simplify(d(y2)-(lam*S*y3-dl*y1)), sp.simplify(d(y3)+lam*S*y2))
