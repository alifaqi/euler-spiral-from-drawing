import numpy as np
from scipy.integrate import solve_ivp
g=np.random.default_rng(4)
for typ in 'GPQGPQ':
    be={'G':g.uniform(.4,1.2)*g.choice([1,-1]),'P':np.pi/2,'Q':0}[typ]; d=g.uniform(.4,1)*g.choice([1,-1]); q=np.linalg.qr(g.normal(size=(3,3)))[0]; q=q*[1,1,np.linalg.det(q)]
    f=lambda s,y:np.r_[np.cos(be)*y[3:6]-np.sin(be)*y[9:12],d*y[6:9],s*y[9:12]-d*y[3:6],-s*y[6:9]]
    S=np.linspace(25,40,300001); r=solve_ivp(f,(0,40),np.r_[0,0,0,q[:,0],q[:,1],q[:,2]],'DOP853',S,rtol=1e-12,atol=1e-13).y
    # exact local axis from the non-oscillating solution: e + (d/s) f + O(1/s^2)
    e,n,ff=r[3:6],r[6:9],r[9:12]; a=(e*(1-d*d/(2*S**2))+ff*d/S+n*d/S**3).mean(1); a/=np.linalg.norm(a)
    D=np.r_[a[:2],0]/np.hypot(*a[:2]); y0=r[:2].T@D[:2]; sg=np.sign(y0[-1]-y0[0]); dh=sg*D; h=-np.cross([0,0,1],dh)
    x=r[:2].T@h[:2]; y=r[:2].T@dh[:2]; c=np.polyfit(y,x,1); x=x-np.polyval(c,y)
    for _ in range(3):
        k=np.where((x[1:-1]-x[:-2])*(x[2:]-x[1:-1])<=0)[0]+1; X_=x[k]; mid=(X_[:-2]+2*X_[1:-1]+X_[2:])/4; Ym=y[k][1:-1]; x=x-np.polyval(np.polyfit(Ym,mid,1),y)
    j=np.where(x[1:]*x[:-1]<0)[0]; yc=y[j]-x[j]*(y[j+1]-y[j])/(x[j+1]-x[j]); up=x[j+1]>x[j]; M=np.array([abs(x[p:q_]).max() for p,q_ in zip(j[:-1],j[1:])])
    D2=np.array([(yc[i+1]-2*yc[i]+yc[i-1]) for i in range(1,len(j)-1)]); A=(D2[1:-1]-(D2[:-2]+D2[2:])/2)/2
    v=np.array([A[i-2]/4/((M[i]+M[i-1])/2) for i in range(2,len(j)-2) if up[i]]); print(typ,'a_z %.4f'%a[2],'smooth part removed: %.4f'%np.median(v))
