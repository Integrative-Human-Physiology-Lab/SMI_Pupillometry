# does the shared leftover pattern follow the MEASURED lid height (nothing free over time)? per lash only a size along it (a+b*u) x lid height; fitted on half of the frames (blocks), scored on the other half. then: do the sizes from one stretch of video predict the other stretch, across the blink?
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import numpy as np
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/height_motion.py").read().split("for nm in RES:")[0])
def pred(O,N,P,U,l,vert=False):
    T,L=O.shape[:2];o=np.zeros_like(O);q=np.zeros_like(O);l=l-l.mean();B=np.stack([np.ones_like(U),U],-1);C=np.zeros((L,2));f=(np.arange(T)>=T//2).astype(int)
    for h in range(L):
        w=[k for k in range(L) if k!=h];y=deaff(O,N,P,w)[:,h];o[:,h]=y;X=l[:,None,None]/10*B[h][None]*(N[:,h,:,1:2] if vert else 1);X=np.broadcast_to(X,(T,6,2));X=X-X.mean(0)
        for k in(0,1):tr=f!=k;A=X[tr]-X[tr].mean(0);b=y[tr]-y[tr].mean(0);c=np.linalg.solve(A.reshape(-1,2).T@A.reshape(-1,2)+.5*np.eye(2),A.reshape(-1,2).T@b.ravel());q[~tr,h]=X[~tr]@c
        C[h]=np.linalg.solve(X.reshape(-1,2).T@X.reshape(-1,2)+.5*np.eye(2),X.reshape(-1,2).T@y.ravel())
    # score within each half: the level of the half is free, only the CHANGE with the lid counts
    r=0;s=0
    for k in(0,1):m=f==k;a=o[m]-o[m].mean(0);b=q[m]-q[m].mean(0);r+=((a-b)**2).sum((0,2));s+=(a**2).sum((0,2))
    return 1-r.sum()/s.sum(),1-r/s,C,o
import pickle as _p;_LD=_p.load(open("detect/layer_data.pkl","rb"))
def lidh(nm):
    F=RES[nm]["G"]["F"];v=np.array([np.median(np.asarray(_LD[f]["lid"],float)[250:650]) if _LD.get(f) is not None else np.nan for f in F]);i=np.arange(len(v));g=np.isfinite(v);print("   frames without a lid edge (filled in):",int((~g).sum()));return np.interp(i,i[g],v[g])
CC={};rn=np.random.default_rng(1)
for nm in RES:
    O,N,U,P=setup(nm);l=lidh(nm);print(nm,"lid height, px:",l.round(0).astype(int).tolist())
    a,pl,C,o=pred(O,N,P,U,l);CC[nm]=(C,o,l,U);sv=np.linalg.svd(o.reshape(len(o),-1),full_matrices=False);p=sv[0][:,0];print("   biggest shared pattern against lid height: r %.2f (against time: r %.2f; lid against time %.2f)"%(np.corrcoef(p,l)[0,1],np.corrcoef(p,np.arange(len(l)))[0,1],np.corrcoef(l,np.arange(len(l)))[0,1]))
    nul=[pred(O,N,P,U,np.roll(l,s))[0] for s in range(2,len(l)-1)]+[pred(O,N,P,U,np.cumsum(rn.normal(size=len(l)))*l.std())[0] for _ in range(20)]
    print("   change with the lid predicted on unseen frames: %.2f (median lash %.2f) | shifted lid or random slow curve: median %.2f best %.2f, as good %d of %d"%(a,np.median(pl),np.median(nul),max(nul),sum(v>=a for v in nul),len(nul)),flush=True)
a,b=CC["mt4a"],CC["mt4"];print("SIZES per 10 px of lid, before against after the blink: r %.2f (middle of lash), %.2f (change along it), n %d"%(np.corrcoef(a[0][:,0],b[0][:,0])[0,1],np.corrcoef(a[0][:,1],b[0][:,1])[0,1],len(a[0])))
for x,y,t in((a,b,"after -> before"),(b,a,"before -> after")):
    B=np.stack([np.ones_like(x[3]),x[3]],-1);l=y[2]-y[2].mean();q=lambda C:(l[:,None,None]/10*np.einsum("hpk,hk->hp",B,C)[None]);e=lambda C:1-((y[1]-q(C))**2).sum()/(y[1]**2).sum();r=np.random.default_rng(0);n=[e(y_) for y_ in(x[0][r.permutation(len(x[0]))] for _ in range(200))] if 0 else [e(a[0][r.permutation(len(a[0]))] if x is a else b[0][r.permutation(len(b[0]))]) for _ in range(200)]
    print("   sizes from %s: explains %.2f | sizes swapped between lashes: median %.2f best %.2f, as good %d of 200"%("before, used after" if x is a else "after, used before",e(x[0]),np.median(n),max(n),sum(v>=e(x[0]) for v in n)))
