"""The reviewer's three examples for Lemma 2, axes estimated at s=+-60 with the leading correction of Lemma A(a)."""
import numpy as np
from scipy.integrate import solve_ivp
def axis(l,d,S):
    f=lambda s,y:np.concatenate([d*y[3:6], l*s*y[6:9]-d*y[:3], -l*s*y[3:6]])   # e'=dN, N'=ls f-de, f'=-ls N
    y=solve_ivp(f,(0,S),np.eye(3).ravel(),method='DOP853',rtol=1e-13,atol=1e-14).y[:,-1]
    O=np.sqrt(l*l*S*S+d*d); e,N,g=y[:3],y[3:6],y[6:9]; m=(l*S*e+d*g)/O; sg=np.sign(S)
    return sg*(m+l*d/O**3*N)
for l,d in ((1,.7),(.8,-.4),(1.4,1.1)):
    print(l,d,'%.12f difference %.1e'%(axis(l,d,60)@axis(l,d,-60), axis(l,d,60)@axis(l,d,-60)-(2*np.exp(-np.pi*d*d/2/l)-1)))
