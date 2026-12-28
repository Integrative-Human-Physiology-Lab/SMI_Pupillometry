# same as wp_fit.py with 40 height profiles (mass_cast.py); (no GPU import, so it can run on many cores)
import numpy as np
from scipy.optimize import nnls
nh=40
def solve(A,b):   # min |y-Gx|^2 = 1-2bx+xAx
    n_=len(b);C_=np.linalg.cholesky(A+1e-6*max(np.trace(A)/n_,1e-9)*np.eye(n_));x,_=nnls(C_.T,np.linalg.solve(C_,b),maxiter=200);return x,-2*b@x+x@A@x
def fit(A,b):
    nk=len(b)//nh
    H=np.full(nk,8);best=1e9
    for sweep in range(3):
        old=H.copy()
        for q in range(nk):
            ix=np.arange(nk)*nh+H;e=[]
            for h in range(nh):ix[q]=q*nh+h;e.append(solve(A[np.ix_(ix,ix)],b[ix])[1])
            H[q]=int(np.argmin(e));best=min(e)
        if (old==H).all():break
    ix=np.arange(nk)*nh+H;return ix,solve(A[np.ix_(ix,ix)],b[ix])[0],best
def job(o):   # one rule value: train loss and held-out share explained for every left-out lid height
    GG,BB=o;out=[]
    for i in range(8):
        j=[q for q in range(8) if q!=i];ix,x,tr=fit(GG[j].sum(0),BB[j].sum(0));out.append((tr,2*BB[i][ix]@x-x@GG[i][np.ix_(ix,ix)]@x,ix%nh))
    return out
