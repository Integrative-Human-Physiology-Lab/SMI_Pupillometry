# each lash turns about its own root; roots ride on the lid edge, which moves as a smooth curve. per frame: root movement (quadratic along the lid, 2D: 6 numbers) + one turn/scale for all lash directions (2x2: 4) + depth direction (2). per lash: depth along it, zero at the root. against: one rigid plate (8 numbers) and the same 12 numbers with other meanings
import sys
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/g_lash_modes2.py").read().split("ue=np.unique(ep)")[0].replace("print(","(lambda *a,**k:None)("))
ref=np.asarray(D["G0"]["lid"],float);RT_=[]
for c in C:   # follow the lash back to the lid edge along its own direction at the start (at most 60 px)
    d=c[0]-c[min(6,len(c)-1)];d/=np.hypot(*d);p=c[0].copy();q=p.copy()
    for k in range(60):
        if q[1]<=np.interp(q[0],np.arange(len(ref)),ref):break
        q=q+d
    RT_.append(q)
RT_=np.array(RT_);rel=(PM-RT_[:,None])/100;hx=(RT_[:,0]-RT_[:,0].mean())/100;ry=(RT_[:,1]-RT_[:,1].mean())/100
dist_=np.hypot(*(PM-RT_[:,None]).transpose(2,0,1))/100;BR=np.stack([dist_,dist_**2],-1)   # depth basis: 0 at the root
def Xroot(ix,q=2):b=np.stack([hx**k for k in range(q+1)],-1);return np.concatenate([N[ix][...,a:a+1]*b[None,:,None,:] for a in(0,1)]+[N[ix][...,a:a+1]*rel[None] for a in(0,1)],-1)
def fitr(ix,XF,B,it=30,seeds=3,V0=np.array([0,1.])):
    best=None;n=len(ix);X0=XF(ix);na=X0.shape[-1];nb=B.shape[-1]
    for sd in range(seeds):
        r=np.random.default_rng(sd);z=r.normal(0,.3,(L,nb));s=np.zeros((L,3))
        for _ in range(it):
            Zp=np.einsum("hpk,hk->hp",B,z);X=np.concatenate([X0,N[ix]*Zp[None,...,None]],-1);y=O[ix]-np.einsum("hpk,hk->hp",BZ,s);q=lstw(X.reshape(n,-1,na+2),y.reshape(n,-1),np.diag([.3]*na+[.05]*2));e=q[:,na:];e=e-e.mean(0);sc=e.std()+1e-9;e/=sc;z=z*sc;A=q[:,:na];Nd=np.einsum("thpk,tk->thp",N[ix],e);R=O[ix]-np.einsum("thpk,tk->thp",X0,A)
            for h in range(L):M=np.concatenate([Nd[:,h,:,None]*B[h][None],np.broadcast_to(BZ[h],(n,6,3))],-1).reshape(n*6,-1);c_=lstw(M,R[:,h].ravel(),np.diag([1.]*nb+[.5]*3));z[h],s[h]=c_[:nb],c_[nb:]
        res=np.abs(R-Nd*np.einsum("hpk,hk->hp",B,z)-np.einsum("hpk,hk->hp",BZ,s)).mean()
        if best is None or res<best[0]:best=(res,z.copy(),s.copy(),e.copy(),A.copy())
    return best
def tst(ix,XF,B,z,s,rid=1.5):
    X=np.concatenate([XF(ix),N[ix]*np.einsum("hpk,hk->hp",B,z)[None,...,None]],-1);na=X.shape[-1]-2;y=O[ix]-np.einsum("hpk,hk->hp",BZ,s);er=np.zeros_like(y)
    for h in range(L):w=np.arange(L)!=h;q=lstw(X[:,w].reshape(len(ix),-1,na+2),y[:,w].reshape(len(ix),-1),np.diag([.3]*na+[rid]*2));er[:,h]=y[:,h]-np.einsum("tpk,tk->tp",X[:,h],q)
    return np.abs(er)
def quad(ix):p=Q;q=[p[...,0]**2,p[...,0]*p[...,1],p[...,1]**2];return np.concatenate([XA[ix]]+[(N[ix][...,a]*v[None])[...,None] for a in(0,1) for v in q],-1)
MODELS={"plate (affine), depth":(lambda ix:XA[ix],BZ),"smooth stretch (quadratic) + depth":(quad,BZ),"roots on a straight lid":(lambda ix:Xroot(ix,1),BR),"roots on a curved lid":(lambda ix:Xroot(ix,2),BR),"roots on a curved lid, x^3":(lambda ix:Xroot(ix,3),BR)}
if __name__=="__main__":
    print("root distance from the start of the traced piece, px:",np.hypot(*(PM[:,0]-RT_).T).round().astype(int).tolist())
    ue=np.unique(ep);p=np.random.default_rng(0).permutation(len(ue));F=[np.isin(ep,ue[p[i::7]]) for i in range(7)];r=np.random.default_rng(3)
    for nm,(XF,B) in MODELS.items():
        e=[];f0=[];w=[]
        for te in F:
            tr,te=np.nonzero(~te)[0],np.nonzero(te)[0];b=fitr(tr,XF,B,seeds=2);e.append(tst(te,XF,B,b[1],b[2]));w.append(tst(te,XF,B,b[1][r.permutation(L)],b[2]))
            b0=np.zeros_like(b[1]);R0=O[tr];s0=b[2]*0
            for _ in range(8):A=lstw(XF(tr).reshape(len(tr),-1,XF(tr).shape[-1]),(R0-np.einsum("hpk,hk->hp",BZ,s0)).reshape(len(tr),-1),.3*np.eye(XF(tr).shape[-1]));q=R0-np.einsum("thpk,tk->thp",XF(tr),A);s0=np.stack([lstw(np.broadcast_to(BZ[h],(len(tr),6,3)).reshape(-1,3),q[:,h].ravel(),.5*np.eye(3)) for h in range(L)])
            f0.append(tst(te,XF,B,b0,s0))
        e,f0,w=map(np.concatenate,(e,f0,w));print("%-36s held-out px mean/median: no depth %.2f/%.2f | with depth %.2f/%.2f | depths swapped %.2f/%.2f"%(nm,f0.mean(),np.median(f0),e.mean(),np.median(e),w.mean(),np.median(w)),flush=True)
