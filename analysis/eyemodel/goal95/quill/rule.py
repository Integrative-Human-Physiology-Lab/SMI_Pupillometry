# feather: learn which mix of features tells two kinds of points apart, and score it on groups it has not seen (0.5 = guessing, 1 = perfect). used for lash against beside; meant for lash against shadow, skin, one or two ...
import numpy as np
def auc(p,n):
    a=np.r_[p,n];u,i,c=np.unique(a,return_inverse=True,return_counts=True);r=(np.cumsum(c)-(c-1)/2)[i];return (r[:len(p)].sum()-len(p)*(len(p)+1)/2)/len(p)/len(n)
def learn(A,y,ridge=.05):
    y=np.asarray(y).astype(bool);A=np.c_[A,A**2/255.];m,s=A.mean(0),A.std(0)+1e-6;Z=(A-m)/s;w=np.linalg.solve(np.cov(Z[y].T)+np.cov(Z[~y].T)+ridge*np.eye(Z.shape[1]),Z[y].mean(0)-Z[~y].mean(0));return lambda q:((np.c_[q,q**2/255.]-m)/s)@w
def score(A,y,group,folds=2):
    """group = lash, person or recording: whole groups are left out"""
    y=np.asarray(y).astype(bool);g=np.unique(group,return_inverse=True)[1]%folds;o=[auc(z[y[t]],z[~y[t]]) for k in range(folds) for t in [g==k] for z in [learn(A[~t],y[~t])(A[t])]];return float(np.mean(o))
