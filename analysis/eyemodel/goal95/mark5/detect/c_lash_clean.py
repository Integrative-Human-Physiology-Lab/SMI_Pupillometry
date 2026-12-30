# the held-out test without self-prediction: lashes that run on top of each other never predict each other. then the list repaired by rule: S-bends cut, doubled stretches dropped
import sys
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/c_lash_roots.py").read().split('\nif __name__=="__main__":')[0])
from scipy.spatial import cKDTree
def overlap(C,tol=6.):   # share of lash a lying on lash b
    M=np.zeros((len(C),len(C)))
    for a in range(len(C)):
        ta=np.gradient(C[a],axis=0);ta/=np.hypot(*ta.T)[:,None]
        for b in range(len(C)):
            if a!=b:tb=np.gradient(C[b],axis=0);tb/=np.hypot(*tb.T)[:,None];q,j=cKDTree(C[b]).query(C[a]);M[a,b]=((q<tol)&(np.abs((ta*tb[j]).sum(1))>.9)).mean()
    return M
def cv(XF,Bz,EX,swap=0,seed=3,z_zero=False):
    ue=np.unique(ep);p=np.random.default_rng(0).permutation(len(ue));F=[np.isin(ep,ue[p[i::7]]) for i in range(7)];r=np.random.default_rng(seed);E=np.zeros_like(O)
    for te in F:
        tr,te=np.nonzero(~te)[0],np.nonzero(te)[0];b=fitr(tr,XF,Bz,seeds=2);z,s=b[1],b[2]
        if swap:z=z[r.permutation(L)]
        if z_zero:
            z=z*0;s=s*0;X=XF(tr);na=X.shape[-1]
            for _ in range(8):A=lstw(X.reshape(len(tr),-1,na),(O[tr]-np.einsum("hpk,hk->hp",BZ,s)).reshape(len(tr),-1),.3*np.eye(na));q=O[tr]-np.einsum("thpk,tk->thp",X,A);s=np.stack([lstw(np.broadcast_to(BZ[h],(len(tr),6,3)).reshape(-1,3),q[:,h].ravel(),.5*np.eye(3)) for h in range(L)])
        X=np.concatenate([XF(te),N[te]*np.einsum("hpk,hk->hp",Bz,z)[None,...,None]],-1);na=X.shape[-1]-2;y=O[te]-np.einsum("hpk,hk->hp",BZ,s)
        for h in range(L):w=~EX[h];q=lstw(X[:,w].reshape(len(te),-1,na+2),y[:,w].reshape(len(te),-1),np.diag([.3]*na+[1.5]*2));E[te,h]=y[:,h]-np.einsum("tpk,tk->tp",X[:,h],q)
    return np.abs(E)
def show(nm,EX):
    XF,Bz=MODELS["plate (affine), depth"];a,b=cv(XF,Bz,EX,z_zero=True),cv(XF,Bz,EX);w=[cv(XF,Bz,EX,swap=1,seed=k) for k in range(8)];pa,pb=a.mean((0,2)),b.mean((0,2));print("%s: lashes %d | flat %.2f/%.2f | with depth %.2f/%.2f | swapped best of 8 %.2f/%.2f | better with depth %d of %d"%(nm,L,a.mean(),np.median(a),b.mean(),np.median(b),min(v.mean() for v in w),min(np.median(v) for v in w),(pb<pa).sum(),L),flush=True);return b
if __name__=="__main__":
    M=overlap(C);EX=(np.maximum(M,M.T)>=.15)|np.eye(L,dtype=bool);print("pairs that overlap:",[(a,b,round(float(max(M[a,b],M[b,a])),2)) for a in range(L) for b in range(a) if EX[a,b]])
    show("as before (only the lash itself left out)",np.eye(L,dtype=bool));b=show("overlapping lashes left out too",EX)
    # repair: cut at S-bends (direction change > 20 deg within 24 px and back), then longest first, stretches lying on a kept lash dropped
    P=[]
    for i,c in enumerate(C):
        g=cv_=np.gradient(np.stack([np.convolve(np.pad(c[:,k],3,mode="edge"),np.ones(7)/7,"valid") for k in(0,1)],1),axis=0);an=np.degrees(np.unwrap(np.arctan2(g[:,1],g[:,0])));w=6;d=np.array([an[min(j+w,len(an)-1)]-an[max(j-w,0)] for j in range(len(an))]);cut=[]
        up=np.nonzero(d>14)[0];dn=np.nonzero(d<-14)[0]
        if len(up) and len(dn):j=int(round((np.median(up)+np.median(dn))/2));cut=[j] if 8<=j<=len(c)-8 else []
        for s_,e_ in zip([0]+cut,cut+[len(c)]):P.append((i,s_,e_))
    print("cut:",[(i,s_,e_) for i,s_,e_ in P if e_-s_<len(C[i])]);P.sort(key=lambda q:-(q[2]-q[1])*(1.5 if q[1:]==(0,len(C[q[0]])) else 1));K=[]
    for i,s_,e_ in P:
        c=C[i][s_:e_];k=np.ones(len(c),bool)
        for a,b_,d_ in K:q=cKDTree(C[a][b_:d_]).query(c)[0];k&=q>=6
        j=np.nonzero(k)[0]
        if len(j)<9:continue
        r=np.split(j,np.nonzero(np.diff(j)>1)[0]+1);r=max(r,key=len)
        if len(r)>=9:K.append((i,s_+int(r[0]),s_+int(r[-1])+1))
    print("kept pieces",K);C2=[C[i][a:b_] for i,a,b_ in K];OUT2={h:dict(OUT[h],o=[OUT[h]["o"][i][a:b_] for i,a,b_ in K],agree=OUT[h]["agree"][[i for i,_,_ in K]]) for h in OUT};pickle.dump(dict(D,C=C2,OUT=OUT2,K=K),open("detect/strand_clean.pkl","wb"))
