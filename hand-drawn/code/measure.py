"""measure.py: fit, segments, change of the 3D result with the tolerance, and size of the wobble, for the five drawings"""
from strokes import *
for k in KS:
    Q=stroke(k); ref=sols(k,0.005)[0].sample()[1]
    for t in (.01,.005,.003,.002):
        if os.path.exists(f'{RES}/r_{k}_{t}.json'):
            S=sols(k,t); X=S[0].sample()[1]; print(k,'new',t,'seg',S[0].segments,'fit rms/max %.2f %.2f'%fit(Q,X),'depth range/len2d %.2f'%(np.ptp(X[:,2])/np.linalg.norm(np.diff(Q,axis=0),axis=1).sum()),'3D diff to tol.005: %.1f'%d3(X,ref),'alts:',[round(float(d3(s.sample()[1],X)),1) for s in S[1:]],S[0].ambiguous)
    w=wobble(k)*100; c=np.array([(w[:400-j]*w[j:]).sum()/(400-j) for j in range(80)]); print('  wobble rms %.3f corr length %% %.2f'%(np.sqrt((w**2).sum(1).mean()),np.argmax(c<c[0]/2)/4))
