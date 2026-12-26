"""Synthetic: one 3D Euler spiral with 2.5-5 turns (helix-like, as in the looped strokes), random view, plus the wobble measured on the strokes.
Usage: loopy.py <0|1|2>. Columns: curve, stroke of the wobble, method, segments, 3D error, predicted error, converged or type of ambiguity, misfit (in %)."""
import csv,time; from strokes import *; import experiments as E
part=int(sys.argv[1])
f=open(f'{RES}/loopy_{part}.csv','w'); w=csv.writer(f)
for i in range(18):
    if i%3!=part: continue
    g=np.random.default_rng([777,i]); kn=np.array([0,10.]); k=g.uniform(.6,1,2); k*=g.uniform(5*np.pi,10*np.pi)/E.turning(kn,k); t=k.mean()*g.uniform(.1,.5)*g.uniform(.5,1.5,2)*g.choice([-1,1])
    G,_=E.truth(kn,k,t,E.rot(g),n=2000); Q0=rs(G[:,:2],400); L=np.linalg.norm(np.diff(Q0,axis=0),axis=1).sum()
    s=KS[g.integers(3)]; W=wobble(s); a=g.uniform(0,2*np.pi); R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]); W=W[::-1] if g.random()<.5 else W
    Q=Q0+L*W@R
    for tol in(.005,.01):
        c=time.time(); S=euler3d.reconstruct(Q,tol=tol,points_used=200); X=S[0].sample()[1]
        w.writerow([i,s,f'new tol={tol}',S[0].segments,d3(X,G),S[0].expected_error*100,S[0].ambiguous or int(S[0].converged),fit(Q,X)[0]]); f.flush(); print(i,tol,f'{time.time()-c:.0f}s',flush=True)
