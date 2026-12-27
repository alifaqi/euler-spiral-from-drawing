import numpy as np
from scipy.integrate import solve_ivp
for lam,d in ((1,.3),(1,-.8),(1.6,1.1),(.8,1.25)):
    f=lambda s,y:np.r_[d*y[3:6],lam*s*y[6:9]-d*y[:3],-lam*s*y[3:6]]
    a=[]
    for S in (48.,-48.):
        y=solve_ivp(f,(0,S),np.eye(3).ravel(),method='DOP853',rtol=1e-12,atol=1e-13).y[:,-1]
        W=np.hypot(lam*S,d); m=np.sign(S)*(lam*S*y[:3]+d*y[6:9])/W; mu=-lam*d/W**2; a.append(m-np.sign(S)*mu/W*y[3:6] if S>0 else m-mu/W*y[3:6]*np.sign(S))
    print(lam,d,'%.1e'%(a[0]@a[1]/np.linalg.norm(a[0])/np.linalg.norm(a[1])-(2*np.exp(-np.pi*d*d/2/lam)-1)))
