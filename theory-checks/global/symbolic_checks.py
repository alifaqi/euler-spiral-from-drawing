import sympy as sp
# ---- Helix: identity (A2^2-P^2)Q'^2 = P'^2 (C2+B2 P/A2)^2 for P=A2 cos psi, Q=B2 sin psi + C2 psi
psi,A,B,C=sp.symbols('psi A B C'); P=A*sp.cos(psi);Q=B*sp.sin(psi)+C*psi
print('helix identity',sp.simplify((A**2-P**2)*sp.diff(Q,psi)**2-sp.diff(P,psi)**2*(C+B*P/A)**2))
# lift: u=(A,0,0) v=(0,B,D) w=(0,C,E): circular helix iff |v|=|u|, v.w=0
# ---- Fold lemma at T=+z, kappa=k!=0: expand projected curve, need reparam-even
r,k,k1,t,t1=sp.symbols('r k k1 t t1')
# columns: horizontal coordinates along N0,B0 of T,N,B  as power series
def series(O=9):
    K=k+k1*r; L=t+t1*r
    T=sp.Matrix([0,0]);N=sp.Matrix([1,0]);B=sp.Matrix([0,1]); T0,N0,B0=T,N,B
    for _ in range(O):
        f=lambda e:e.applyfunc(lambda q:sp.expand(sp.integrate(sp.expand(q),r)))
        tr=lambda e:e.applyfunc(lambda q:sum(sp.expand(q).coeff(r,i)*r**i for i in range(O)))
        T,N,B=tr(T0+f(K*N)),tr(N0+f(-K*T+L*B)),tr(B0+f(-L*N))
    return f(T)
g=series(); n,b=g
c=lambda e,i:sp.factor(sp.expand(e).coeff(r,i))
print('B coeff r^3',c(b,3))
n0,b0=[sp.expand(e.subs(t,0)) for e in(n,b)]
# b must be a power series in n:  b = c2 n^2 + c3 n^3 + ...
c2=sp.simplify(c(b0,4)/c(sp.expand(n0**2),4)); res=sp.expand(b0-c2*n0**2)
print('r^5 obstruction after tau(s*)=0:',c(res,5))
