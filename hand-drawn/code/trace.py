"""Ordered centrelines of the five drawings. Skeleton of the stroke; the order through each crossing
comes from the waypoints below, read off the image by eye. Output in each figure's own axis units."""
import numpy as np
from look import mask,F
from skimage import morphology, measure
from skimage.graph import route_through_array
from scipy.ndimage import gaussian_filter1d, distance_transform_edt
W=dict(
 loops_row=[(784,833),(779,770),(715,713),(688,780),(690,840),(735,910),(810,932),(850,912),(875,882),(905,800),(916,740),(885,708),(836,755),(840,828),(858,884),(880,905),(955,929),(1010,913),(1034,880),(1043,760),(1015,714),(985,699),(961,730),(972,790),(985,850),(1012,892),(1045,915),(1110,920),(1160,880),(1167,836)],
 loops_corner=[(800,299),(760,312),(743,345),(765,382),(815,390),(850,388),(875,368),(886,330),(862,302),(818,305),(822,345),(845,374),(880,383),(920,380),(950,374),(972,352),(978,320),(962,296),(920,300),(909,340),(925,368),(948,387),(1000,405),(1040,404),(1056,370),(1030,339),(1000,343),(975,378),(968,400),(972,445),(976,470),(987,482),(1030,486),(1060,478),(1073,450),(1060,432),(1030,434),(990,456),(972,490),(967,540),(980,565),(1025,584),(1070,582),(1084,555),(1080,530),(1045,517),(1005,520),(977,545),(973,580),(993,626),(1055,641),(1076,628)],
 loops_column=[(814,300),(795,276),(725,276),(690,305),(691,350),(702,383),(725,401),(765,411),(805,410),(830,380),(820,359),(778,360),(730,383),(703,410),(700,455),(720,482),(770,494),(825,480),(838,457),(825,438),(785,432),(735,456),(697,485),(700,530),(770,566),(815,566),(831,556)],
 bend=[(339,31),(338,228)], flat_spiral=[(48,31),(202,100)])
def ax(k,P):
    x,y=P.T
    if k=='bend': return np.c_[(x-343)/((343-50)/5),(230-y)/((230-26)/6)]
    if k=='flat_spiral': return np.c_[50+(x-35)*80/(336-35),80+(236-y)*100/(236-30)]
    return np.c_[x,-y]*1.0
def trace(k):
    m=mask(k); l=measure.label(m,connectivity=2); m=l==1+np.argmax(np.bincount(l.ravel())[1:])
    # stay near the middle of the stroke
    d=distance_transform_edt(m); c=np.where(m,1+20*(d.max()-np.minimum(d,d.max()))**2,1e6)
    yy,xx=np.where(morphology.skeletonize(m)); out=[]
    snap=[(lambda i:(yy[i],xx[i]))(np.argmin((xx-x)**2+(yy-y)**2)) for x,y in W[k]]
    off=max(np.hypot(a[1]-x,a[0]-y) for a,(x,y) in zip(snap,W[k]))
    for a,b in zip(snap[:-1],snap[1:]): out+=route_through_array(c,a,b,fully_connected=True,geometric=True)[0][bool(out):]
    P=np.array(out,float)[:,::-1]
    Q=P
    # pixel staircase only: 2 px Gaussian, reflected about the end points so ends stay in place
    E=np.r_[2*Q[0]-Q[12:0:-1],Q,2*Q[-1]-Q[-2:-14:-1]]; S=gaussian_filter1d(E,2.0,axis=0)[12:-12]
    miss=distance_transform_edt(~np.isin(np.arange(m.size).reshape(m.shape),(np.array(out)@[m.shape[1],1])))
    return S,off,(miss*m).max()
if __name__=='__main__':
    import os,sys,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    o=sys.argv[1]; os.makedirs(o,exist_ok=True); fig,A=plt.subplots(1,5,figsize=(24,6))
    for a,k in zip(A,F):
        P,off,miss=trace(k); np.savetxt(f'{o}/{k}.txt',ax(k,P),fmt='%.4f')
        a.imshow(~mask(k),cmap='gray',alpha=.4); a.scatter(*P.T,c=np.arange(len(P)),s=2,cmap='turbo'); n=len(P)
        for i in range(0,n,max(1,n//25)): a.annotate(str(i*25//n),P[i],fontsize=8)
        a.set(xlim=(P[:,0].min()-9,P[:,0].max()+9),ylim=(P[:,1].max()+9,P[:,1].min()-9),title=k)
        print(k,n,'waypoint snap max',round(off,1),'ink farthest from path',round(miss,1),'length px',round(np.linalg.norm(np.diff(P,axis=0),axis=1).sum()))
    fig.savefig('trace.png',dpi=75,bbox_inches='tight')
