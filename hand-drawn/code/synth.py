"""synth.py <0|1|2>: 24 synthetic spirals of 0.25-1.5 turns (one or 2-3 segments) plus the wobble measured on the strokes. Columns: curve, kind, stroke of the wobble,
method, segments, 3D error of the best solution, smallest 3D error among the solutions, predicted error, converged or type of ambiguity, misfit (all in %)."""
import csv,time; from strokes import *; import experiments as E
part=int(sys.argv[1])
w=csv.writer(open(f'{RES}/synth_{part}.csv','w'))
for i in range(24):
    kind='single' if i%2==0 else 'piecewise'
    if i%3!=part: continue
    g=np.random.default_rng([20261226,i]); G,Gk=E.sample(g,kind); Q0=rs(G,2000)[:,:2]; Q0=rs(Q0,400); L=np.linalg.norm(np.diff(Q0,axis=0),axis=1).sum()
    k=KS[g.integers(5)]; W=wobble(k); a=g.uniform(0,2*np.pi); R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    if g.random()<.5: W=W[::-1]
    Q=Q0+L*W@R
    t=time.time(); S=euler3d.reconstruct(Q,tol=.005,points_used=200); X=S[0].sample()[1]
    w.writerow([i,kind,k,'new',S[0].segments,d3(X,G),min(d3(s.sample()[1],G) for s in S),S[0].expected_error*100,S[0].ambiguous or int(S[0].converged),fit(Q,X)[0]]); print(i,f'{time.time()-t:.0f}s',flush=True)
