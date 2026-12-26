from mpmath import *
mp.dps=25
for a,z in ((mpc(-.5,.3),mpc(1.1,.4)),(mpc(-.5,.9),mpc(-.7,-1.3))):
    print(nstr(abs(pcfu(a,z)-(1j*exp(1j*pi*a)*pcfu(a,-z)+sqrt(2*pi)/gamma(.5+a)*exp(1j*pi*(a/2-.25))*pcfu(-a,1j*z))),3))
# Lemma 2 with the explicit solution u = C0 U(a,-w): |u| at s=-30 and +30, first component y1 = 2|u|^2-1
for lam,d in ((1,.8),(1.3,1.5)):
    g=mpf(d)**2/(4*lam); a=mpc(-.5,g); C=exp(-pi*g/4); w=lambda s: sqrt(mpf(lam))*exp(1j*pi/4)*s
    print(nstr(abs(C*pcfu(a,-w(-25))),8), nstr(2*abs(C*pcfu(a,-w(25)))**2-1,8), nstr(2*exp(-pi*d*d/(2*lam))-1,8))
