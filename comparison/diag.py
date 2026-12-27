"""which solver on which piecewise curves: diag.py <out> fresh|dev"""
import pool,sys
def job(a):
    import common as C, experiments as E, euler3d, fresh_curves as F
    F.SEED=2905088835; w,i=a
    Q,G,K,m=F.curve('piecewise:0.001',i) if w=='fresh' else (*C.curve(20270105,'piecewise:0.001',i),0)
    s=euler3d.reconstruct(Q,tol=1e-5,noise='auto',max_segments=4,**({} if w=='dev' else dict(points_used=200)))[0]; _,X,_,kt=s.sample(1000)
    return [dict(set=w,i=i,e3d=C.score(X,kt,G,K,Q)['e3d'],predicted=s.expected_error*100,segments=s.segments,true_segments=m)]
if __name__=='__main__': pool.run(job,[(sys.argv[2],i) for i in range(100 if sys.argv[2]=='fresh' else 40)],sys.argv[1],'set i e3d predicted segments true_segments'.split())
