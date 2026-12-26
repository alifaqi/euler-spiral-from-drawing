import numpy as np
from skimage import io, morphology, measure
from scipy.ndimage import convolve
# The scanned images are not part of this repository. Put them in this folder to repeat the tracing.
U='images/'
F=dict(loops_row='ex.png',loops_corner='ex3.png',loops_column='ex1.png',bend='drawn2D.png',flat_spiral='HAND_DRAWN.png')
def mask(k):
    a=io.imread(U+F[k])[...,:3].astype(int)
    if k in('bend','flat_spiral'): return (a[...,2]-a[...,0]>60)
    m=(a.max(2)<60); m[:136]=0; m[995:]=0; m[:,:124]=0; m[:,1508:]=0
    return m
if __name__=='__main__':
  for k in F:
    m=mask(k); l=measure.label(m,connectivity=2)
    m=l==1+np.argmax(np.bincount(l.ravel())[1:])
    s=morphology.skeletonize(m); d=convolve(s.astype(int),np.ones((3,3)),mode='constant')*s
    y,x=np.where(d==2); y3,x3=np.where(d>=4)
    print(k,l.max(),m.sum(),s.sum(),'ends',list(zip(x,y)),'junc',list(zip(x3,y3)))
  for k in('bend','flat_spiral'):   # axes ticks: dark pixels just outside frame
    a=io.imread(U+F[k])[...,:3].astype(int).max(2); H,W=a.shape
    r=[i for i in range(H) if (a[i]<120).sum()>200]; c=[j for j in range(W) if (a[:,j]<120).sum()>150]
    print(k,'frame rows',r,'cols',c)
    print(' xticks',[(j,a[r[-1]+3,j]) for j in range(W) if a[r[-1]+3,j]<230],' yticks',[(i,a[i,c[0]-3]) for i in range(H) if a[i,c[0]-3]<230])
