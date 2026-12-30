# what else moves the lashes? non-rigid factor model (Bregler/Tomasi): after affine + depth x lid, K more shared patterns. per lash loadings (3 along it) from the training moments; in a held-out frame the pattern sizes come from the OTHER lashes only
import sys;sys.argv=["x",".7"]
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/g_lash3d_long3.py").read().split('if __name__=="__main__":')[0])
def lstw(A,y,rid):
    w=np.ones_like(y)
    for _ in range(6):c=np.linalg.solve(np.einsum("...nk,...n,...nj->...kj",A,w,A)+rid,np.einsum("...nk,...n->...k",A,w*y)[...,None])[...,0];r=y-np.einsum("...nk,...k->...n",A,c);w=1/np.maximum(1,np.abs(r)/.7)
    return c
def fitm(ix,Kf,V,it=30,seed=0):   # loadings G (L,K,3), depth z, static s, affine
    z,s=learn(ix,V);T=turn(l[ix],N[ix],V);n=len(ix);r=np.random.default_rng(seed);R=O[ix]-T*np.einsum("hpk,hk->hp",BZ,z)-np.einsum("hpk,hk->hp",BZ,s);a=affine(R,np.arange(L));R=R-np.einsum("thpk,tk->thp",XA_,a);u,sv,vt=np.linalg.svd(np.clip(R,-3,3).reshape(n,-1),full_matrices=False);c=u[:,:Kf]*np.sqrt(n);G=np.zeros((L,Kf,3))
    for _ in range(it):
        for h in range(L):
            M=np.concatenate([(c[:,None,:,None]*BZ[h][None,:,None,:]).reshape(n,6,-1),T[:,h,:,None]*BZ[h][None],np.broadcast_to(BZ[h],(n,6,3))],-1).reshape(n*6,-1);y=(O[ix][:,h]-np.einsum("tpk,tk->tp",XA[ix][:,h],a)).ravel();q=lstw(M,y,np.diag([1.]*(3*Kf)+[2e-2]*3+[.5]*3));G[h]=q[:3*Kf].reshape(Kf,3);z[h]=q[3*Kf:3*Kf+3];s[h]=q[-3:]
        a,c=amp(ix,G,z,s,V,np.arange(L));m=c.mean(0);c=c-m;sd=c.std(0)+1e-9;c=c/sd
    return G*sd[None,:,None],z,s,m/sd
def amp(ix,G,z,s,V,w):
    Kf=G.shape[1];T=turn(l[ix],N[ix],V);y=O[ix]-T*np.einsum("hpk,hk->hp",BZ,z)-np.einsum("hpk,hk->hp",BZ,s);X=np.concatenate([XA[ix],np.broadcast_to(np.einsum("hpk,hck->hpc",BZ,G),(len(ix),L,6,Kf))],-1);q=lstw(X[:,w].reshape(len(ix),-1,6+Kf),y[:,w].reshape(len(ix),-1),np.diag([.3]*6+[1.5]*Kf));return q[:,:6],q[:,6:]
def testm(ix,G,z,s,V):
    T=turn(l[ix],N[ix],V);y=O[ix]-T*np.einsum("hpk,hk->hp",BZ,z)-np.einsum("hpk,hk->hp",BZ,s);e=np.zeros_like(y);g=np.einsum("hpk,hck->hpc",BZ,G)
    for h in range(L):a,c=amp(ix,G,z,s,V,np.arange(L)!=h);e[:,h]=y[:,h]-np.einsum("tpk,tk->tp",XA[ix][:,h],a)-c@g[h].T
    return np.abs(e)
if __name__=="__main__":
    ue=np.unique(ep);p=np.random.default_rng(0).permutation(len(ue));F=[np.isin(ep,ue[p[i::7]]) for i in range(7)];V=np.array([0,1.]);r=np.random.default_rng(1)
    for Kf in(1,2,3,4,6):
        e=[];w=[]
        for te in F:G,z,s,m=fitm(np.nonzero(~te)[0],Kf,V);e.append(testm(np.nonzero(te)[0],G,z,s,V));w.append(testm(np.nonzero(te)[0],G[r.permutation(L)],z,s,V))
        e=np.concatenate(e);w=np.concatenate(w);print("extra shared patterns %d: held-out moments mean %.2f median %.2f | patterns swapped between lashes %.2f %.2f"%(Kf,e.mean(),np.median(e),w.mean(),np.median(w)),flush=True)
    z,s=learn(np.arange(len(H)),V);R=O-turn(l,N,V)*np.einsum("hpk,hk->hp",BZ,z)-np.einsum("hpk,hk->hp",BZ,s);R=R-np.einsum("thpk,tk->thp",XA_,affine(R,np.arange(L)));Hh=np.array(H);k=np.nonzero(np.diff(Hh)<=2)[0];d1=np.abs(R[k+1]-R[k]);r2=np.random.default_rng(2).permutation(len(H));d2=np.abs(R-R[r2])
    print("leftover of the same lash, neighbouring frames differ by %.2f px (median %.2f, %d pairs), frames far apart by %.2f (%.2f)"%(d1.mean(),np.median(d1),len(k),d2.mean(),np.median(d2)));ag=np.array([OUT[h]["agree"] for h in H]);q=np.abs(R).mean(2);print("leftover where the two starts agree < .3 px: %.2f (%.2f of lashes) | where not: %.2f"%(q[ag<.3].mean(),(ag<.3).mean(),q[ag>=.3].mean()));sv=np.linalg.svd(R.reshape(len(H),-1),compute_uv=False);print("patterns in the leftover, share",(sv[:8]**2/(sv**2).sum()).round(2).tolist())
