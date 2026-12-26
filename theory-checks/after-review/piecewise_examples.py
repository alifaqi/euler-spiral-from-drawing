# power-series tests of the examples used in section 6 (piecewise) and of the cusp objection
import sympy as sp
s,z=sp.symbols('s z')
def fr(k,t,T0,N0,n=7):
    T0,N0=sp.Matrix(T0),sp.Matrix(N0); B0=T0.cross(N0); T,N,B=T0,N0,B0
    for _ in range(n):
        T,N,B=[ (c0+ (sp.expand(e)).applyfunc(lambda q: sp.integrate(q,(s,0,s)))).applyfunc(lambda q: sum(sp.expand(q).coeff(s,i)*s**i for i in range(n))) for c0,e in ((T0,k*N),(N0,-k*T+t*B),(B0,-t*N))]
    return T,N,B
def K(k,t,T0,N0):
    T,N,B=fr(k,t,T0,N0); v2=T[0]**2+T[1]**2; cr=T[0]*k*N[1]-T[1]*k*N[0]
    return T[2].expand(), sp.series(sp.simplify(cr)/v2**sp.Rational(3,2),s,0,5)
print('vertical tangent, kappa=tau=1:'); 
T,N,B=fr(1,1,[0,0,1],[1,0,0]); print(' |PiT|^2 =',sp.expand(T[0]**2+T[1]**2).series(s,0,4),' B_z =',B[2].series(s,0,4))
print('interior degeneracy k=1,t=s:',K(1,s,[1,0,0],[0,1,0]))
print('torsion only k=t=1:',K(1,1,[1,0,0],[0,1,0]))
r=1/sp.sqrt(2); print('curvature vector only k=1,t=0:',K(1,0,[1,0,0],[0,r,r]))
