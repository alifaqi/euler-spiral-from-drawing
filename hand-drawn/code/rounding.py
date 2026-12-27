"""rounding.py: do tiny changes of the input change the result? The `loopy` curves with the input changed by about one part in 10^12,
five random changes each, tolerance 0.5 %. Prints segments and 3D error (%) for the unchanged input and the five changes."""
from strokes import *; import experiments as E
for i in map(int,sys.argv[1:] or range(18)):
    g=np.random.default_rng([777,i]); kn=np.array([0,10.]); k=g.uniform(.6,1,2); k*=g.uniform(5*np.pi,10*np.pi)/E.turning(kn,k); t=k.mean()*g.uniform(.1,.5)*g.uniform(.5,1.5,2)*g.choice([-1,1])
    G,_=E.truth(kn,k,t,E.rot(g),n=2000); Q0=rs(G[:,:2],400); L=np.linalg.norm(np.diff(Q0,axis=0),axis=1).sum()
    s=KS[g.integers(3)]; W=wobble(s); a=g.uniform(0,2*np.pi); R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]); W=W[::-1] if g.random()<.5 else W
    Q=Q0+L*W@R; h=np.random.default_rng(i); o=[]
    for j in range(6):
        S=euler3d.reconstruct(Q+(j>0)*1e-12*L*h.normal(size=Q.shape),tol=.005,points_used=200)[0]; o.append((S.segments,round(float(d3(S.sample()[1],G)),3)))
    print(i,o,flush=True)
