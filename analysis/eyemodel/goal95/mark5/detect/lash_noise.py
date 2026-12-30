# what is the last ~1 px? split of the held-out error (rigid fan with depth) into: between moments (a lash sits differently after each blink) and within a moment (frame to frame). then: does knowing a lash's place in OTHER frames of the same moment remove it?
import sys,pickle,numpy as np
g={"__name__":"x"};sys.argv=["x",".7"];exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/a_lash_clean.py").read().split('\nif __name__=="__main__":')[0],g)
L,O,N,H,ep=g["L"],g["O"],g["N"],np.array(g["H"]),g["ep"];M=g["overlap"](g["C"]);EX=(np.maximum(M,M.T)>=.15)|np.eye(L,dtype=bool);XF,Bz=g["MODELS"]["plate (affine), depth"];BZ=g["BZ"];lstw=g["lstw"];ue=np.unique(ep);p=np.random.default_rng(0).permutation(len(ue));E=np.zeros_like(O)
for i in range(7):
    te=np.isin(ep,ue[p[i::7]]);tr=np.nonzero(~te)[0];te=np.nonzero(te)[0];b=g["fitr"](tr,XF,Bz,seeds=2);X=np.concatenate([XF(te),N[te]*np.einsum("hpk,hk->hp",Bz,b[1])[None,...,None]],-1);y=O[te]-np.einsum("hpk,hk->hp",BZ,b[2])
    for h in range(L):w=~EX[h];q=lstw(X[:,w].reshape(len(te),-1,8),y[:,w].reshape(len(te),-1),np.diag([.3]*6+[1.5]*2));E[te,h]=y[:,h]-np.einsum("tpk,tk->tp",X[:,h],q)
f=lambda e:"%.2f / %.2f"%(np.abs(e).mean(),np.median(np.abs(e)));n=np.bincount(ep);print("frames",len(H),"moments",len(ue),"with >= 3 frames",(n>=3).sum(),"| all",f(E))
big=[k for k in ue if n[k]>=3];ix=np.nonzero(np.isin(ep,big))[0];A=np.zeros_like(E);B=np.zeros_like(E);Bn=[]
for t in ix:
    o=[j for j in np.nonzero(ep==ep[t])[0] if j!=t];A[t]=np.median(E[o],0);far=[j for j in o if abs(H[j]-H[t])>=2];B[t]=np.median(E[far],0) if far else np.nan
r=np.random.default_rng(0);C=np.zeros_like(E)
for t in ix:k=r.choice([q for q in big if q!=ep[t]]);C[t]=np.median(E[ep==k],0)
print("same frames only:",f(E[ix]),"| minus the lash's place in the other frames of the SAME moment:",f(E[ix]-A[ix]),"| only frames >= 2 away:",f((E[ix]-B[ix])[np.isfinite(B[ix])]),"| minus another moment's place (control):",f(E[ix]-C[ix]))
mm=np.stack([E[ep==k].mean(0) for k in big]);wi=np.concatenate([E[ep==k]-E[ep==k].mean(0) for k in big]);print("share of the squared error: between moments %.2f, within %.2f"%((mm**2).mean()/(E[ix]**2).mean(),(wi**2).mean()/(E[ix]**2).mean()))
sh=np.array([k for k in range(L)]);e=np.abs(E[ix]-A[ix]).mean((0,2));print("per lash after that, mean px:",np.sort(e).round(2).tolist(),"| lashes under .5: %d, under .3: %d of %d"%((e<.5).sum(),(e<.3).sum(),L))
# is the change after a blink a shift/turn of the lash as a whole, and does it drift slowly over the recording or jump?
c=mm.mean(2);T=np.array([H[ep==k].mean() for k in big]);d=[];q=[]
for i in range(len(big)):
    for j in range(i):d.append(T[i]-T[j]);q.append(np.abs(c[i]-c[j]).mean())
d,q=np.array(d),np.array(q);print("difference of a lash's place between two moments, px, by time apart:",[("%d-%d s"%(a/30,b/30),round(float(q[(d>=a)&(d<b)].mean()),2),int(((d>=a)&(d<b)).sum())) for a,b in((0,90),(90,300),(300,900),(900,3000),(3000,9000),(9000,30000)) if ((d>=a)&(d<b)).any()])
u,s,_=np.linalg.svd(c-c.mean(0),full_matrices=False);print("shared patterns between moments, share:",(s[:6]**2/(s**2).sum()).round(2).tolist(),"(22 independent lashes would give ~",(np.linalg.svd(np.random.default_rng(1).normal(size=c.shape)*c.std(0),compute_uv=False)**2)[:3].round(0).tolist(),")")
