# Re-solve the flagged near-impostors to 40 digits and compare all jets, so that "not equal" is not a rounding artefact
import re,sys
from mpmath import mp,mpf,matrix,lu_solve,sin,cos,sqrt
mp.dps=40
def series(T0,N0,B0,k0,k1,t0,t1,m):
    T=[T0];N=[N0];B=[B0];s=[mpf(0)];r=[];w=[];K=[];ka=[];ta=[];rk=[];rt=[];r2=[];r3=[];kB=[]
    cv=lambda a,b,n:sum(a[i]*b[n-i] for i in range(n+1))
    for n in range(m+1):
        ka.append(k1*s[n]+(k0 if n==0 else 0));ta.append(t1*s[n]+(t0 if n==0 else 0))
        w.append(-cv(T,T,n)+(1 if n==0 else 0))
        r.append(1/sqrt(w[0]) if n==0 else sum((-mpf(i)/2-(n-i))*w[i]*r[n-i] for i in range(1,n+1))/(n*w[0]))
        rk.append(cv(r,ka,n));rt.append(cv(r,ta,n));r2.append(cv(r,r,n));kB.append(cv(ka,B,n));r3.append(cv(r2,r,n));K.append(cv(r3,kB,n))
        a=cv(rk,N,n);b=-cv(rk,T,n)+cv(rt,B,n);c=-cv(rt,N,n)
        T.append(a/(n+1));N.append(b/(n+1));B.append(c/(n+1));s.append(r[n]/(n+1))
    return K
def comp(x,Kt):
    psi,phi,t0=x;T=sin(psi);q=cos(psi);N=q*cos(phi);B=q*sin(phi);k0=Kt[0]*q**3/B
    k1=(Kt[1]*q-(-k0*t0*N/q**3+3*k0*k0*T*N*B/q**5))*q**3/B
    t1=(Kt[2]-series(T,N,B,k0,k1,t0,mpf(0),2)[2])/(-k0*N/q**5/2)
    return T,N,B,k0,k1,t0,t1
def refine(x,Kt):
    x=[mpf(v) for v in x]
    f=lambda x:[a-b for a,b in zip(series(*comp(x,Kt),5)[3:],Kt[3:6])]
    for it in range(12):
        f0=f(x);J=matrix(3,3);h=mpf(10)**-18
        for j in range(3):
            y=list(x);y[j]+=h;g=f(y);z=list(x);z[j]-=h;g2=f(z)
            for i in range(3):J[i,j]=(g[i]-g2[i])/(2*h)
        dx=lu_solve(J,-matrix(f0));x=[a+b for a,b in zip(x,dx)]
        if max(abs(v) for v in dx)<mpf(10)**-30:break
    return x,max(abs(v) for v in f(x))
