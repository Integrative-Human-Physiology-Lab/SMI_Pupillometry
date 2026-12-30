# dark pattern on the clear white = layer fixed on the eye + layer that moves with the lid (fraction gx, gy of the lid's movement). Learnt on some frames, tested on a left-out block of frames. No lashes used
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from layer import *
import layer,lash_all as L
def lidmove(a):
    f0,f=a
    if f==f0:return f,(0.,0.)
    m=L.fld(f0,f)
    if m is None:return f,None
    d=layer.Dt[f0];x,y=np.clip(d["xy"].astype(int),0,[786,1079]).T;return f,(float(np.nanmedian(m[0][y,x]-L.x_[y,x])),float(np.nanmedian(m[1][y,x]-L.y_[y,x])))
def sh(a,dx,dy):return cv2.warpAffine(a,np.float32([[1,0,dx/2],[0,1,dy/2]]),(394,540),flags=1)
def solve(D,K,E,M,it=8,use=(1,1),lam=1.5):
    B=np.zeros((540,394),np.float32);S=B.copy()
    for _ in range(it if all(use) else 1):
        if use[0]:n=sum(sh((D[i]-sh(S,*M[i]))*K[i],-E[i][0],-E[i][1]) for i in range(len(D)));w=sum(sh(K[i],-E[i][0],-E[i][1]) for i in range(len(D)));B=n/(w+lam)
        if use[1]:n=sum(sh((D[i]-sh(B,*E[i]))*K[i],-M[i][0],-M[i][1]) for i in range(len(D)));w=sum(sh(K[i],-M[i][0],-M[i][1]) for i in range(len(D)));S=n/(w+lam)
    return B,S
def r2(D,K,P):e=sum((((d-p)**2)*k).sum() for d,k,p in zip(D,K,P));return 1-e/sum(((d**2)*k).sum() for d,k in zip(D,K))
def clip(c):
    ini();fr=[f for f in layer.Dt if CL[f]==c];f0=fr[len(fr)//2];U=dict(lidmove((f0,f)) for f in fr);fr=[f for f in fr if U[f] is not None];p=np.array([ZP[f] for f in fr],float);p0=np.nanmedian(p,0) if np.isfinite(p).any() else np.zeros(2);E=np.where(np.isfinite(p),p-p0,0);U=np.array([U[f] for f in fr]);U=U-np.median(U,0);D=[layer.Dt[f]["D"].astype(np.float32) for f in fr];K=[cv2.erode(layer.Dt[f]["ok"].astype(np.uint8),np.ones((5,5))).astype(np.float32) for f in fr];n=len(fr);bl=np.arange(n)*4//n;out=dict(c=c,n=n,U=U,E=E,fr=fr,p0=p0);T=lambda X,i:[X[j] for j in i]
    def test(M,use,k):
        a,b=np.flatnonzero(bl!=k),np.flatnonzero(bl==k);B,S=solve(T(D,a),T(K,a),E[a],M[a],use=use);return r2(T(D,b),T(K,b),[sh(B,*E[i])+sh(S,*M[i]) for i in b])
    GX,GY=(-.5,0,.5,1,1.5),(-.5,0,.5,1,1.5,2);R={};R["eye only"]=[test(U,(1,0),k) for k in range(4)]
    for gx in GX:
        for gy in GY:M=U*[gx,gy];R[gx,gy]=[test(M,(1,1),k) for k in range(4)];R["lid only",gx,gy]=[test(M,(0,1),k) for k in range(4)]
    rng=np.random.default_rng(0);R["nulls"]=[[test(U[rng.permutation(n)]*[g[0],g[1]],(1,1),k) for k in range(4)] for g in ((1,1),(1,1),(1,.5),(.5,1),(.5,.5))];out["R"]=R;return out
if __name__=="__main__":
    t=time.time()
    with Pool(3) as P:O=P.map(clip,range(5),chunksize=1)
    pickle.dump(O,open("detect/twolayer.pkl","wb"));print("%.0f s; numbers = share of the dark pattern explained on left-out blocks"%(time.time()-t))
    for o in O:
        R=o["R"];g=[k for k in R if isinstance(k,tuple) and len(k)==2];m={k:np.mean(R[k]) for k in g};b=max(m,key=m.get);l=[k for k in R if k[0]=="lid only"];lm={k:np.mean(R[k]) for k in l};lb=max(lm,key=lm.get)
        # choose the fraction on 3 blocks' own tests, report the 4th
        hon=[R[max(g,key=lambda k:np.mean(np.delete(R[k],q)))][q] for q in range(4)]
        print("clip",o["c"]+1,"n",o["n"],"lid moves x %.0f y %.0f px (5-95%%), eye x %.0f y %.0f"%(*np.ptp(np.percentile(o["U"],[5,95],0),0),*np.ptp(np.percentile(o["E"],[5,95],0),0)),"| eye only %.3f"%np.mean(R["eye only"]),"| both, best (gx,gy)",b,"%.3f"%m[b],"(fraction chosen on other blocks %.3f)"%np.mean(hon),"| lid only",lb[1:],"%.3f"%lm[lb],"| wrong lid moves",np.round(np.mean(R["nulls"],1),3).tolist(),"| per block eye",np.round(R["eye only"],2).tolist(),"both",np.round(R[b],2).tolist())
