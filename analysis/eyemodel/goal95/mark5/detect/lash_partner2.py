import pickle,numpy as np
Z=pickle.load(open("detect/lash_partner.pkl","rb"));R,PC,TAG=Z["R"],Z["PC"],Z["TAG"];H=sorted(R);n=len(PC);T=len(H);k6=[np.linspace(1,len(c)-2,5).round().astype(int) for c in PC]
O=np.array([[((R[h]["X"][i]-R[h]["B"][i])*R[h]["N"][i]).sum(-1)[k6[i]] for i in range(n)] for h in H]);N=np.array([[R[h]["N"][i][k6[i]] for i in range(n)] for h in H]);P=np.stack([c[k] for c,k in zip(PC,k6)]);Q=(P-P.mean((0,1)))/100
XA=np.stack([N[...,0],N[...,1],*(N[...,a]*Q[None,...,b] for a in(0,1) for b in(0,1))],-1);M=np.zeros_like(O)
def aff(w,O):
    X=XA[:,w].reshape(T,-1,6);y=O[:,w].reshape(T,-1);W=np.ones_like(y)
    for _ in range(6):a=np.linalg.solve(np.einsum("tnk,tn,tnj->tkj",X,W,X)+.3*np.eye(6),np.einsum("tnk,tn->tk",X,W*y)[...,None])[...,0];W=1/np.maximum(1,np.abs(y-np.einsum("tnk,tk->tn",X,a))/.7)
    return a
O=O-np.median(O,0)
up=[i for i in range(n) if TAG[i][1]==0];lo=[i for i in range(n) if TAG[i][1]==1];S1=np.zeros((len(up),len(lo)));S2=S1.copy();D=S1.copy()
for a,i in enumerate(up):
    for b,j in enumerate(lo):
        w=[k for k in range(n) if TAG[k][0] not in(TAG[i][0],TAG[j][0])];q=aff(w,O);ri=O[:,i]-np.einsum("tpk,tk->tp",XA[:,i],q);rj=O[:,j]-np.einsum("tpk,tk->tp",XA[:,j],q);x,y=ri[:,-2:].mean(1),rj[:,:2].mean(1);s=np.sign((N[:,i,-1]*N[:,j,0]).sum(-1).mean());x,y=(np.clip(v-np.median(v),-4,4) for v in(x,y*s));S1[a,b]=np.corrcoef(x,y)[0,1];S2[a,b]=np.median(np.abs(x-y-np.median(x-y)));D[a,b]=np.hypot(*(PC[i][-1]-PC[j][0]))
same=np.eye(len(up),dtype=bool);near=(D<60)&~same;print("lashes cut in two:",len(up),"| frames",T)
for nm,S in(("moves together, r",S1),("differs in movement, px",S2)):print("%-24s true partner median %.2f | near wrong partner (<60 px) %.2f (%d pairs) | all wrong %.2f"%(nm,np.median(S[same]),np.median(S[near]) if near.any() else np.nan,near.sum(),np.median(S[~same])))
auc=lambda p,q:np.mean([(x>q).mean()+.5*(x==q).mean() for x in p]);print("true beats near wrong: by r %.2f, by px %.2f"%(auc(S1[same],S1[near]),auc(-S2[same],-S2[near])))
c=[(int(np.argmax(np.where(D[a]<60,S1[a],-9)))==a,int((D[a]<60).sum())) for a in range(len(up))];print("true partner picked by movement among those within 60 px:",sum(k for k,_ in c),"of",len(c),"| by chance %.1f"%sum(1/max(m,1) for _,m in c),"| choices",[m for _,m in c]);print("per lash r",dict((TAG[i][0],round(float(S1[a,a]),2)) for a,i in enumerate(up)))
h=np.arange(T)<T//2
w=S1[~same];print("against ALL wrong pairs (%d): true beats wrong %.2f by r, %.2f by px | wrong r 95 %% %.2f | true pairs above it: %d of %d"%(len(w),auc(S1[same],w),auc(-S2[same],-S2[~same]),np.quantile(w,.95),(S1[same]>np.quantile(w,.95)).sum(),len(up)))
r2=np.array([[int(np.argmax(S1[a])==a) for a in range(len(up))]]);print("true partner best among ALL %d lower pieces: %d of %d (chance 1)"%(len(lo),r2.sum(),len(up)));print("lashes: clean-list number -> original list entry",{TAG[i][0]:PC[i][0].round().tolist() for i in up})
