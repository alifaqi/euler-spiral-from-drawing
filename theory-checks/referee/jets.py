# Independent search for extra lifts: all real solutions of the first six jets of the drawing, then test higher jets.
import numpy as np, numba as nb, sys, time
M=11
@nb.njit(cache=True,error_model='numpy')
def inv(z):
    m=z.real*z.real+z.imag*z.imag
    if m==0: return complex(1e300,0.)
    return complex(z.real/m,-z.imag/m)
@nb.njit(cache=True,error_model='numpy')
def series(T0,N0,B0,k0,k1,t0,t1,m):
    iw=0j
    T=np.zeros(m+1,nb.complex128);N=T.copy();B=T.copy();s=T.copy();r=T.copy();w=T.copy();ka=T.copy();ta=T.copy()
    T[0]=T0;N[0]=N0;B[0]=B0
    # w=1-T^2, r=w^(-1/2)
    rk=T.copy();rt=T.copy();K=T.copy();r3=T.copy();kB=T.copy();r2=T.copy()
    for n in range(m+1):
        ka[n]=k1*s[n]; ta[n]=t1*s[n]
        if n==0: ka[0]+=k0; ta[0]+=t0
        a=0j
        for i in range(n+1): a+=T[i]*T[n-i]
        w[n]=-a+(1 if n==0 else 0)
        if n==0: iw=inv(w[0]); r[0]=inv(np.sqrt(w[0]))
        else:
            a=0j
            for i in range(1,n+1): a+=(-0.5*i-(n-i))*w[i]*r[n-i]
            r[n]=a*iw/n
        a=0j;b=0j;c=0j;d=0j
        for i in range(n+1):
            a+=r[i]*ka[n-i]; b+=r[i]*ta[n-i]; c+=r[i]*r[n-i]; d+=ka[i]*B[n-i]
        rk[n]=a;rt[n]=b;r2[n]=c;kB[n]=d
        a=0j
        for i in range(n+1): a+=r2[i]*r[n-i]
        r3[n]=a
        a=0j
        for i in range(n+1): a+=r3[i]*kB[n-i]
        K[n]=a
        if n<m:
            a=0j;b=0j;c=0j
            for i in range(n+1):
                a+=rk[i]*N[n-i]; b+=-rk[i]*T[n-i]+rt[i]*B[n-i]; c-=rt[i]*N[n-i]
            T[n+1]=a/(n+1);N[n+1]=b/(n+1);B[n+1]=c/(n+1);s[n+1]=r[n]/(n+1)
    return K
@nb.njit(cache=True,error_model='numpy')
def complete(psi,phi,t0,K0,K1,K2):
    T=np.sin(psi);q=np.cos(psi);N=q*0+np.cos(psi)*np.cos(phi);B=np.cos(psi)*np.sin(phi)
    iB=inv(B);iq=inv(q)
    k0=K0*q**3*iB
    k1=(K1*q-(-k0*t0*N*iq**3+3*k0*k0*T*N*B*iq**5))*q**3*iB
    K=series(T,N,B,k0,k1,t0,0j,2)
    t1=(K2-K[2])*inv(-k0*N*iq**5*0.5)
    return T,N,B,k0,k1,t0,t1
@nb.njit(cache=True,error_model='numpy')
def F(x,Kt,m):
    T,N,B,k0,k1,t0,t1=complete(x[0],x[1],x[2],Kt[0],Kt[1],Kt[2])
    K=series(T,N,B,k0,k1,t0,t1,m)
    return K-Kt[:m+1]
@nb.njit(cache=True,error_model='numpy')
def solve(x0,Kt,its=60):
    x=x0.copy();f=F(x.astype(np.complex128),Kt,5)[3:6].real;nf=np.sqrt((f*f).sum())
    J=np.zeros((3,3));h=1e-20
    for it in range(its):
        if not np.isfinite(nf): return x,1e9
        for j in range(3):
            xc=x.astype(np.complex128);xc[j]+=1j*h
            J[:,j]=F(xc,Kt,5)[3:6].imag/h
        if not np.isfinite(J).all(): return x,1e9
        det=np.linalg.det(J)
        if det==0 or not np.isfinite(det): return x,1e9
        d=np.linalg.solve(J,-f);a=1.0;ok=False
        nd=np.sqrt((d*d).sum())
        if nd>0.7: a=0.7/nd
        for ls in range(25):
            y=x+a*d
            if abs(y[0])<np.pi/2 and 0<y[1]<np.pi:
                g=F(y.astype(np.complex128),Kt,5)[3:6].real;ng=np.sqrt((g*g).sum())
                if ng<nf: ok=True;break
            a*=0.5
        if not ok: return x,nf
        x=y;f=g;nf=ng
        if nf<1e-15: break
    return x,nf
@nb.njit(parallel=True,cache=True,error_model='numpy')
def scan(X0,Kt):
    n=len(X0);out=np.zeros((n,4))
    for i in nb.prange(n):
        x,nf=solve(X0[i],Kt);out[i,:3]=x;out[i,3]=nf
    return out
def target(par,m=M):
    return series(*[complex(v) for v in par],m)
def uniq(R,Kt,tol=1e-9):
    S=R[R[:,3]<tol*max(1,np.abs(Kt[3:6]).max())]
    C=[]
    for x in S[:,:3]:
        psi,phi,t0=x
        if psi<0: psi,phi,t0=-psi,np.pi-phi,-t0   # mirror
        c=np.array([psi,phi,t0])
        for d in C:
            if np.abs(c-d).max()<1e-5: break
        else: C.append(c)
    return C
