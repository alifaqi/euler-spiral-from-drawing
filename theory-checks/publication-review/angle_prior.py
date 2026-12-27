# Angle prior: distribution of c=|cos theta| given that the drawing LOOKS like a circular arc, for isotropic views.
# One drawn turn of a unit-radius helix, axis tilted by alpha; accept if rms distance to the best circle < tol*2pi.
import numpy as np
from scipy.optimize import least_squares, brentq
t=np.linspace(-np.pi,np.pi,721)
def dev(q,a):
    P=np.c_[np.cos(t),np.cos(a)*np.sin(t)+q*np.sin(a)*t]
    r=least_squares(lambda p:np.hypot(P[:,0]-p[0],P[:,1]-p[1])-p[2],[0,0,1.],method='lm').fun
    return np.sqrt((r**2).mean())/(2*np.pi)
c=np.linspace(.02,.98,25); q=c/np.sqrt(1-c*c)          # cot theta = tau/kappa = q for unit radius
for tol in (1e-3,1e-2):
    amax=np.array([brentq(lambda a:dev(Q,a)-tol,1e-7,1.2) for Q in q]); w=1-np.cos(amax)   # isotropic measure of the accepted cap
    # prior 1: |cos theta| uniform.  prior 2: tau/kappa uniform on [0,2]
    p1=w/w.sum(); d=(1-c*c)**-1.5*(q<2); p2=w*d/(w*d).sum()
    qu=lambda p:[round(float(np.interp(z,np.cumsum(p),c)),2) for z in (.25,.5,.75)]
    print('tolerance %g: accepted tilt %.3f..%.3f rad; quartiles of |cos theta|: prior uniform in |cos| ->'%(tol,amax.min(),amax.max()),qu(p1),'; prior uniform in tau/kappa ->',qu(p2),'; uniform prior used for the examples [0.25, 0.5, 0.75]')
