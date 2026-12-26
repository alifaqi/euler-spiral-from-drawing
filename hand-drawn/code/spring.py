"""Real pen spring (Juurakko, Purisha, Sarkka 2019, doi 10.5281/zenodo.3266936, CC BY 4.0): centreline from 33 X-ray slices
0.25 mm apart, seen orthographically from random directions. Image scale from the stated 4 mm diameter and 0.5 mm wire (centreline 3.5 mm).
Usage: spring.py <0|1|2> <centreline diameter, mm> [wobble]. Columns: view, angle of the axis, method, segments, 3D error, predicted error, converged or type of ambiguity, misfit (in %)."""
import csv,time; from strokes import *
from scipy.interpolate import make_smoothing_spline,CubicSpline; from scipy.ndimage import label
def centres(x):
    o=[]
    for a in x:
        g=np.where(a>.4*a.max(),a,0); l,c=label(g>0,np.ones((3,3))); j=1+np.argmax([g[l==i].sum() for i in range(1,c+1)]); m=(l==j)*g; Y,X=np.mgrid[:64,:64]; o.append([(m*X).sum()/m.sum(),(m*Y).sum()/m.sum()])
    return np.array(o)
def spring(diam=3.5):
    P=centres(np.load(f'{RES}/pen.npz')['b']); c=np.linalg.lstsq(np.c_[2*P,np.ones(33)],(P**2).sum(1),rcond=None)[0]; R=np.sqrt(c[2]+c[0]**2+c[1]**2)
    P=(P-c[:2])*diam/2/R; h=np.arange(33)*.25; z=np.linspace(0,8,1500)
    return np.c_[P,h],np.c_[CubicSpline(h,P)(z),z],R
if __name__=='__main__':
    part=int(sys.argv[1]); K,G,R=spring(float(sys.argv[2])); tag=sys.argv[2]; wob=len(sys.argv)>3
    if part==0:
        # leave-one-out: how well do neighbours predict each slice centre? upper bound on noise + interpolation error
        e=[np.linalg.norm(CubicSpline(np.delete(K[:,2],i),np.delete(K[:,:2],i,0))(K[i,2])-K[i,:2]) for i in range(1,32)]
        L=np.linalg.norm(np.diff(G,axis=0),axis=1).sum(); print('R px',R,'length mm',L,'leave-one-out mm med/max',np.median(e),max(e),'% of L',100*np.median(e)/L)
    f=open(f"{RES}/spring{'wob' if wob else ''}_{tag}_{part}.csv",'w'); w=csv.writer(f); g=np.random.default_rng(5)
    for i in range(24):
        q,_=np.linalg.qr(g.normal(size=(3,3))); q=q*[1,1,np.linalg.det(q)]; X0=G@q; ang=np.degrees(np.arccos(abs(q[2,2])))
        if i%3!=part: continue
        Q=rs(X0[:,:2],400)
        if wob: gg=np.random.default_rng([9,i]); W=wobble(KS[gg.integers(3)]); a=gg.uniform(0,6.283); Q=Q+np.linalg.norm(np.diff(Q,axis=0),axis=1).sum()*W@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        S=euler3d.reconstruct(Q,tol=.005,points_used=200); X=S[0].sample()[1]; w.writerow([i,round(ang),'new',S[0].segments,d3(X,X0),S[0].expected_error*100,S[0].ambiguous or int(S[0].converged),fit(Q,X)[0]]); f.flush()
