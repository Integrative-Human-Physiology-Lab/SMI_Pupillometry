# are the own moves of the lashes one common pattern (depth: move = lash's depth x frame's turn) or each its own? loadings learnt on half of the openings; on the other half the frame's factors come from HALF of the lashes and must predict the moves of the OTHER lashes. controls: loadings shuffled between lashes; nothing predicted (= 0)
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from real_fix import *
def moves(P,ST,lam=1.):   # shift per lash (whole lash) with a weight
    o=[]
    for k,S in enumerate(P):
        m=np.clip(S,0,None).mean(0);z=m-lam*OO**2*.3;j=int(np.where(np.abs(OO)<=6,z,-1e9).argmax());o.append((OO[j],m[j]-np.median(m)))
    return o
if __name__=="__main__":
    fs=good;ep=np.cumsum(np.r_[0,np.diff(fs)>60]);h=ep%2;D=pickle.load(open(T+"real_fix.pkl","rb"));K=22;rng=np.random.default_rng(0)
    with ProcessPoolExecutor(12) as ex:
        for tr in(0,1):
            Ps=list(ex.map(jobp,[(f,D[tr][f]) for f in fs],chunksize=6));A=np.array([moves(p,None) for p in Ps]);M=A[...,0].copy();W=(A[...,1]>30).astype(float);ti=h==tr;te=~ti
            mu=np.array([np.average(M[ti,k],weights=W[ti,k]+1e-6) for k in range(K)]);X=(M-mu)*W;print("learn on half %d: own move size (median |move|) %.2f px, usable %.2f"%(tr+1,np.median(abs(X[te][W[te]>0])),W.mean()))
            # frames of one opening averaged too: noise against steady state of that opening
            for lvl in("single frames","opening means"):
                if lvl=="opening means":
                    e=np.unique(ep);X2=np.array([(X[ep==q]).sum(0)/np.maximum(W[ep==q].sum(0),1) for q in e]);W2=np.array([(W[ep==q].sum(0)>0) for q in e]).astype(float);t2=e%2==tr
                else:X2,W2,t2=X,W,ti
                for r in(1,2,3):
                    # alternating least squares with missing values
                    U=rng.normal(size=(t2.sum(),r));Xa,Wa=X2[t2],W2[t2]
                    for _ in range(60):
                        L=np.stack([np.linalg.solve((U*Wa[:,k:k+1]).T@U+2.*np.eye(r),(U*Wa[:,k:k+1]).T@Xa[:,k]) for k in range(K)]);U=np.stack([np.linalg.solve((L*w[:,None]).T@L+.5*np.eye(r),(L*w[:,None]).T@x) for x,w in zip(Xa,Wa)])
                    def pred(L_):
                        a=b=0.
                        for s in range(20):
                            q=np.random.default_rng(s).permutation(K);i,j=q[:K//2],q[K//2:]
                            for x,w in zip(X2[~t2],W2[~t2]):
                                u=np.linalg.solve((L_[i]*w[i,None]).T@L_[i]+.5*np.eye(r),(L_[i]*w[i,None]).T@x[i]);d=(x[j]-L_[j]@u)*w[j];a+=(d**2).sum();b+=(x[j]**2*w[j]).sum()
                        return 1-a/b
                    c=[pred(L[np.random.default_rng(100+s).permutation(K)]) for s in range(20)];print("   %-14s %d common pattern(s): explains %.2f of the moves of lashes not used | shuffled lashes %.2f (best of 20: %.2f)"%(lvl,r,pred(L),np.mean(c),max(c)),flush=True)
    print("DEPTHDONE")
