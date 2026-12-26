"""Same 42 curves with the settings that were tuned for noisy input: smoothed input for the helix, 'noise' bounds for free-form."""
from tuned import *
P=json.load(open(ROOT+'/comparison/settings.json')); part=int(sys.argv[1]); f=open(f'{RES}/noiseset_{part}.csv','w'); w=csv.writer(f)
R0=np.median([r2d(C.curve(777,s,i)[0]) for s in('sign','positive','piecewise','spline','helix') for i in range(10)])
for n,(name,i) in enumerate([('loopy',i) for i in range(18)]+[('synth',i) for i in range(24)]):
    if n%3!=part: continue
    Q,G=dict(loopy=loopy,synth=synth)[name](i); S=euler3d._smooth(Q,1); g=P['free']['noise']; c=r2d(S)/R0; d=g['delta']/(1-g['delta'])/c**2
    for k,X in(('freeform_n',reconstruct_freeform(S,g['rmin']*c,g['rmax']*c,d/(1+d),200,30,6,g['spacing'])[0]),('helix_n',reconstruct_helix(S)[0])): w.writerow([name,i,k,d3(X,G),fit(Q,X)[0]])
