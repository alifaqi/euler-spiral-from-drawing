import sympy as sp, numpy as np
from scipy.integrate import solve_ivp
r,k,k1,t1=sp.symbols('r k k1 t1')
# Lemma fold: series with tau(s*)=0
K=k+k1*r; T=t1*r; Tn,Nn,Bn=sp.Integer(0),sp.Integer(1),sp.Integer(0); Tb,Nb,Bb=0,0,1
def series(T0,N0,B0,n=6):
    t,N,B=sp.Integer(T0),sp.Integer(N0),sp.Integer(B0)
    for _ in range(n+1):
        tr=lambda e: sum(sp.expand(e).coeff(r,i)*r**i for i in range(n))
        t,N,B=T0+sp.integrate(tr(K*N),r),N0+sp.integrate(tr(-K*t+T*B),r),B0+sp.integrate(tr(-T*N),r)
    return sp.expand(sp.integrate(t,r))
n=series(0,1,0); b=series(0,0,1); c=b.coeff(r,4)/sp.expand(n**2).coeff(r,4)
print('r3',b.coeff(r,3),'r5',sp.simplify(sp.expand(b-c*n**2).coeff(r,5)))
