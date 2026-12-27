"""Shared paths, data and measures. Every script here imports this first."""
import sys,json,os,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(os.path.dirname(HERE)); DATA=os.path.join(ROOT,'hand-drawn'); RES=os.path.join(DATA,'results')
sys.path[:0]=[os.path.join(ROOT,'solver'),os.path.join(ROOT,'comparison')]
import euler3d; from scipy.spatial import cKDTree
KS='loops_row loops_corner loops_column bend flat_spiral'.split()
rs=euler3d.resample
stroke=lambda k: rs(np.loadtxt(f'{DATA}/traced/{k}.txt'),400)
def sols(k,tol): return [euler3d.Solution(**dict(d,params=np.array(d['params']))) for d in json.load(open(f'{RES}/r_{k}_{tol}.json'))]
def fit(Q,X):
    """RMS and largest distance stroke<->projection, both directions, % of stroke length"""
    L=np.linalg.norm(np.diff(Q,axis=0),axis=1).sum(); A=rs(Q,5000);B=rs(X[:,:2],5000)
    a=cKDTree(B).query(A)[0];b=cKDTree(A).query(B)[0]; return 100/L*np.sqrt((a**2).mean()),100/L*max(a.max(),b.max())
def d3(X,Y):
    """RMS 3D distance after centring depth, up to the mirror image, % of the 3D length of Y"""
    X,Y=rs(X,300),rs(Y,300); L=np.linalg.norm(np.diff(Y,axis=0),axis=1).sum(); r=[]
    for m in(1,-1):
        D=X*[1,1,m]-Y; D[:,2]-=D[:,2].mean(); r.append(np.sqrt((D**2).sum(1).mean()))
    return 100*min(r)/L
def wobble(k):
    """offset of the stroke from a smooth curve fitted to it, per unit length, at 400 even positions. Stored, so that the
    test curves stay the same when the solver changes; it was measured with the first version of the solver."""
    return np.loadtxt(f'{DATA}/wobble/{k}.txt')
