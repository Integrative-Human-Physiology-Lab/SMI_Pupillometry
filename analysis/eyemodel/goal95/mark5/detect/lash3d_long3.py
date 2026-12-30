# depth per lash from many separate moments; 7 folds over MOMENTS: depth from the others, scored on the held-out ones. frame's affine motion there comes from the other lashes. robust weights (a hair that jumped to its neighbour must not pull)
import sys,pickle,numpy as np;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
D=pickle.load(open("detect/strand_long3.pkl","rb"));C=D["C"];OUT=D["OUT"];MINC=float(sys.argv[1]);H=[h for h in sorted(OUT) if OUT[h]["corr"]>=MINC];L=len(C);U=np.linspace(-1,1,6);BZ=np.stack([np.ones_like(U),U,U**2-.45],-1);BZ=np.repeat(BZ[None],L,0);K=np.deg2rad(4.7)/100
kk=[np.linspace(2,len(c)-3,6).round().astype(int) for c in C];PM=np.stack([c[k] for c,k in zip(C,kk)]);C0=PM.mean((0,1));Q=(PM-C0)/100
def gather(H):
    O=np.stack([[OUT[h]["o"][i][kk[i]] for i in range(L)] for h in H]);N=[]
    for h in H:
        n=[]
        for i,c in enumerate(C):b=np.c_[c-D["G0"]["m"],np.ones(len(c))]@OUT[h]["C"];g=np.gradient(b,axis=0);g/=np.hypot(*g.T)[:,None];n.append(np.c_[-g[:,1],g[:,0]][kk[i]])
        N.append(n)
    return O,np.array(N),np.array([OUT[h]["lid"] for h in H])
O,N,l=gather(H);LM=float(np.median(np.asarray(D["G0"]["lid"])[250:650]));ep=np.r_[0,np.cumsum(np.diff(H)>5)];XA=np.stack([N[...,0],N[...,1],*(N[...,a]*Q[None,...,b] for a in(0,1) for b in(0,1))],-1)
def affine(R,w):   # robust affine per frame from lashes w
    X=XA_[:,w].reshape(len(R),-1,6);y=R[:,w].reshape(len(R),-1);W=np.ones_like(y)
    for _ in range(6):a=np.linalg.solve(np.einsum("tnk,tn,tnj->tkj",X,W,X)+.3*np.eye(6),np.einsum("tnk,tn->tk",X,W*y)[...,None])[...,0];r=y-np.einsum("tnk,tk->tn",X,a);W=1/np.maximum(1,np.abs(r)/.7)
    return a
def turn(l,N,d,ref=None):return (K*(l-LM))[:,None,None]*(N@d)
def learn(ix,d,lam=2e-2,it=25,nz=3,stat=True):
    global XA_;XA_=XA[ix];o=O[ix];T=turn(l[ix],N[ix],d);z=np.zeros((L,nz));s=np.zeros((L,3));al=np.arange(L)
    for _ in range(it):
        a=affine(o-T*np.einsum("hpk,hk->hp",BZ[...,:nz],z)-np.einsum("hpk,hk->hp",BZ,s),al);R=o-np.einsum("thpk,tk->thp",XA_,a)
        for h in range(L):
            M=np.concatenate([T[:,h,:,None]*BZ[h][None,:,:nz],np.broadcast_to(BZ[h],(len(o),6,3))],-1).reshape(-1,nz+3);y=R[:,h].ravel();r=y-M@np.r_[z[h],s[h]];w=1/np.maximum(1,np.abs(r)/.7);c=np.linalg.solve((M*w[:,None]).T@M+np.diag([lam]*nz+[.5]*3),(M*w[:,None]).T@y);z[h],s[h]=c[:nz],c[nz:]
    return z,s
def test(ix,z,s,d):
    global XA_;XA_=XA[ix];R=O[ix]-turn(l[ix],N[ix],d)*np.einsum("hpk,hk->hp",BZ[...,:z.shape[1]],z)-np.einsum("hpk,hk->hp",BZ,s);e=np.zeros_like(R)
    for h in range(L):a=affine(R,np.arange(L)!=h);e[:,h]=R[:,h]-np.einsum("tpk,tk->tp",XA_[:,h],a)
    return np.abs(e)
if __name__=="__main__":
    ue=np.unique(ep);r=np.random.default_rng(0);p=r.permutation(len(ue));F=[np.isin(ep,ue[p[i::7]]) for i in range(7)];V=np.array([0,1.]);f=lambda e:"%.2f / %.2f"%(e.mean(),np.median(e));print("frames",len(H),"moments",len(ue),"lid span",round(np.ptp(l)))
    e0=[];es=[];ed=[];sw=[[] for _ in range(20)];Z=[]
    for te in F:
        tr=np.nonzero(~te)[0];te=np.nonzero(te)[0];z0=np.zeros((L,3));e0.append(test(te,z0,z0,V));global_s=learn(tr,V,lam=1e9)[1];es.append(test(te,z0,global_s,V));z,s=learn(tr,V);Z.append(z);ed.append(test(te,z,s,V))
        for q in sw:q.append(test(te,z[r.permutation(L)],s,V))
    e0,es,ed=map(np.concatenate,(e0,es,ed));sw=[np.concatenate(q) for q in sw]
    print("HELD-OUT MOMENTS, px across the hair, absolute place, mean / median: flat, clip 1 shape",f(e0),"| flat, shape corrected",f(es),"| with depth",f(ed),"| depths swapped, best: %.2f / %.2f (as good by mean %d, by median %d of 20)"%(min(q.mean() for q in sw),min(np.median(q) for q in sw),sum(q.mean()<=ed.mean() for q in sw),sum(np.median(q)<=np.median(ed) for q in sw)))
    a,b=es.mean((0,2)),ed.mean((0,2));print("lashes better with depth: %d of %d | per lash with depth"%((b<a).sum(),L),b.round(2).tolist());hi=np.abs(l-LM)[np.concatenate([np.nonzero(t)[0] for t in F])];
    for x,y in((0,25),(25,60),(60,300)):m=(hi>=x)&(hi<y);print("   lid %d-%d px from clip 1's: %d frames, median flat %.2f, with depth %.2f"%(x,y,m.sum(),np.median(es[m]),np.median(ed[m])))
    Z=np.array(Z);print("depth per lash, mm, middle (folds agree within):",(Z[...,0].mean(0)/57.4).round(2).tolist(),"+-",round(float(np.median(Z[...,0].std(0))/57.4),2))
    res={}
    for ang in range(0,180,20):
        d=np.array([np.cos(np.deg2rad(ang)),np.sin(np.deg2rad(ang))]);e=[]
        for te in F:z,s=learn(np.nonzero(~te)[0],d,it=12);e.append(test(np.nonzero(te)[0],z,s,d))
        e=np.concatenate(e);res[ang]=(round(float(e.mean()),3),round(float(np.median(e)),3))
    print("direction (90 = straight up/down):",res)
    z,s=learn(np.arange(len(H)),V);q=pickle.load(open("detect/lash3d.pkl","rb"))["z"];print("depth from these moments against depth from clip 1 (separate video): r %.2f middle, %.2f all"%(np.corrcoef(z[:,0],q[:,0])[0,1],np.corrcoef((z).ravel(),q.ravel())[0,1]));pickle.dump(dict(z=z,s=s,K=K,LM=LM),open("detect/lash3d_long3.pkl","wb"))
