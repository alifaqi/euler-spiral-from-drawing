"""run1.py <drawing> <tolerance> <most segments> [file]: the new solver on one traced drawing"""
import time; from strokes import *
k,tol,ms=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); Q=np.loadtxt(sys.argv[4] if len(sys.argv)>4 else f'{DATA}/traced/{k}.txt')
t=time.time(); S=euler3d.reconstruct(euler3d.resample(Q,400),tol=tol,max_segments=ms,points_used=200)
json.dump([dict(s.__dict__,params=s.params.tolist()) for s in S],open(f'{RES}/r_{k}_{tol}.json','w'),indent=1,default=lambda v:v.item())
print(k,tol,f'{time.time()-t:.0f}s',[(s.segments,round(s.rms*100,3),s.converged,round(s.probability,2),round(s.expected_error,3),s.ambiguous) for s in S],flush=True)
