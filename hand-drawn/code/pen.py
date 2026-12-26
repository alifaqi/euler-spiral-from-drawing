"""pen.py <unpacked Zenodo folder>: reconstructs the slices of the pen spring (doi 10.5281/zenodo.3266936) and writes pen.npz"""
import sys,scipy.io as si,numpy as np,scipy.sparse as sp,glob,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D=sys.argv[1].rstrip('/')+'/' if len(sys.argv)>1 else ''
def rec(folder,mat,n,var=None,iters=200):
    m=si.loadmat(D+folder+'/'+mat); A=sp.csr_matrix(m[[k for k in m if k[0]!='_'][0]]); out=[]
    r=np.asarray(A.sum(1)).ravel(); c=np.asarray(A.sum(0)).ravel(); r=1/np.maximum(r,1e-9); c=1/np.maximum(c,1e-9)
    for i in range(1,n+1):
        b=si.loadmat(D+folder+f'/measurement{i}.mat')['finalSino']; b=b.ravel('F'); x=np.zeros(A.shape[1])
        for _ in range(iters): x=np.maximum(0,x+c*(A.T@(r*(b-A@x))))
        N=int(np.sqrt(len(x))); out.append((x.reshape(N,N,order='F'),np.linalg.norm(A@x-b)/np.linalg.norm(b)))
    return out
if __name__=='__main__':
    a=rec('Data_64x100','matrix_64.mat',11); b=rec('Data_64x10','matrixA_64.mat',33)
    np.savez('pen.npz',a=[x for x,_ in a],b=[x for x,_ in b]); print([round(e,2) for _,e in a],[round(e,2) for _,e in b])
    f,ax=plt.subplots(4,11,figsize=(22,8.5))
    for q,(x,e) in zip(ax.ravel(),a+b): q.imshow(x,cmap='gray_r'); q.axis('off')
    f.tight_layout(); f.savefig('pen.png',dpi=55)
