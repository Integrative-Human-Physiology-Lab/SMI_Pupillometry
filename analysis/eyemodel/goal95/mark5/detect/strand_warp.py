# Xu 2014 sec. 4.2 for one camera: every strand is carried through EVERY frame with its own movement. start = the shared lash motion (affine); unknown = sideways offset o(s,t) of each strand; pulled to the dark-line centre points of the single frame (ICP, radius shrinks), smooth along the strand and over time. movement ALONG a hair cannot be seen (their "barberpole" remark), so only the sideways part is solved
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import numpy as np,cv2,pickle,scipy.sparse as sp,scipy.sparse.linalg as sl
import strand_trace as S
from scipy.spatial import cKDTree
def rid3(I):
    J=S.clean(I);P,d,s=S.ridges(J,1.6,.2)
    for w in(2.6,4.):
        P2,d2,s2=S.ridges(J,w,.2);q,j=cKDTree(P).query(P2);k=(q>4)|(np.abs((d2*d[j]).sum(1))<.85);P,d,s=np.r_[P,P2[k]],np.r_[d,d2[k]],np.r_[s,s2[k]]
    return P,d,s
def warp(C,G,RD,ls=6.,lt=.6,rad=(5,4,3,2.5,2,2),pick=None):
    """C strands in reference coordinates (2 px steps). RD ridges per frame. -> per strand: base (T,n,2), normal (T,n,2), offset (T,n), weight (T,n)"""
    out=[];T=len(RD);TR=[cKDTree(r[0]) for r in RD]
    for c in C:
        n=len(c);B=np.stack([S.fwd(G,t,c) for t in range(T)]);tg=np.gradient(B,axis=1);tg/=np.maximum(np.hypot(tg[...,0],tg[...,1]),1e-6)[...,None];N=np.stack([-tg[...,1],tg[...,0]],-1);o=np.zeros((T,n));W=np.zeros((T,n))
        D2=sp.diags([1,-2,1],[0,1,2],shape=(max(n-2,0),n));Ls=sp.kron(sp.eye(T),D2.T@D2);D1=sp.diags([-1,1],[0,1],shape=(T-1,T));Lt=sp.kron(D1.T@D1,sp.eye(n))
        for r in rad:
            d=np.zeros((T,n));W[:]=0
            for t in range(T):
                X=B[t]+o[t][:,None]*N[t];P,dr,st=RD[t];q,j=TR[t].query(X,k=6,distance_upper_bound=r+.8);j=np.minimum(j,len(P)-1);v=P[j]-X[:,None];al=np.abs((v*tg[t][:,None]).sum(-1));sd=(v*N[t][:,None]).sum(-1);ok=np.isfinite(q)&(al<1.2)&(np.abs(sd)<r)&(np.abs((dr[j]*tg[t][:,None]).sum(-1))>.9);z=np.where(ok,np.abs(sd),99);k=z.argmin(1);i=np.arange(n);g=ok[i,k];W[t]=g*np.minimum(st[j[i,k]]/6,1.);d[t]=np.where(g,o[t]+sd[i,k],0)
            if pick is not None:W=W*pick[None,:n]
            A=sp.diags(W.ravel())+ls*Ls+lt*Lt+1e-4*sp.eye(T*n);o=sl.spsolve(A.tocsc(),(W*d).ravel()).reshape(T,n)
        out.append((B,N,o,W))
    return out
if __name__=="__main__":
    import strand_set as SS
    A=SS.strands();RES={}
    for nm,fr in(("mt4a",50006),("mt4",50040)):
        G=S.motion(nm,fr);I=[cv2.imread(f"f/{f}.png",0) for f in G["F"]];E={};
        for lt in(.1,.6,3.):
            e0=[];e1=[];co=[]
            for sd in(20,21):
                J,Tr=S.plant(I,G,sd);TT={t:list(v) for t,v in S.TRUE.items()};RD=[rid3(j) for j in J];r=np.random.default_rng(0);C=[S.res(c)+r.normal(0,.5,2) for c in Tr]
                for h,(B,N,o,W) in enumerate(warp(C,G,RD,lt=lt)):
                    a=[];b=[]
                    for t in range(len(J)):
                        tr=S.res(TT[t][h],.25);X=B[t]+o[t][:,None]*N[t];k=slice(3,-3);q=cKDTree(tr);a.append(q.query(B[t][k])[0]);b.append(q.query(X[k])[0])
                    e0.append(np.concatenate(a));e1.append(np.concatenate(b))
            E[lt]=(np.mean(np.concatenate(e0)),np.mean(np.concatenate(e1)),np.median(np.concatenate(e1)),np.mean([v.mean()<.5 for v in e1]))
        print(nm,"PLANT, distance to the true hair in single frames, px: shared motion only -> own motion (mean, median, share of hairs under .5):",{k:"%.2f -> %.2f, %.2f, %.2f"%v for k,v in E.items()},flush=True)
        RD=[rid3(i) for i in I];C=[(S.fwd(G,G["t0"],SS.toA(c)) if nm=="mt4a" else c) for _,c,_ in A];C=[S.res(c) for c in C];R=warp(C,G,RD);od=warp(C,G,RD,pick=np.arange(400)%10<5);ev=warp(C,G,RD,pick=np.arange(400)%10>=5);RES[nm]=dict(G=G,C=C,R=R);u=[]
        for i,((B,N,o,W),a,b) in enumerate(zip(R,od,ev)):
            f=lambda z:(lambda m:m-m.mean())(z[2].mean(1));x,y=f(a),f(b);u.append((np.corrcoef(x,y)[0,1],f((0,0,o)).std(),W.mean()))
        print(nm,"REAL: own movement of each lash, half of its points against the other half: correlation, size px, share of points with a line:");[print("  lash %d %s length %d: %.2f, %.2f px, %.2f"%(i,A[i][0],2*len(C[i]),*u[i])) for i in range(len(C))]
        print("  median correlation %.2f"%np.nanmedian([v[0] for v in u]),flush=True)
    pickle.dump(RES,open("detect/strand_warp.pkl","wb"))
