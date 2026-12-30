# what is the extra pattern? (a) its size per frame against measured things; (b) rigid test: is it the SAME depth turned about a second axis? model R: turn e(t) free in 2D per frame (from the other lashes), one depth per lash = truly rigid; against F: one free pattern
import sys
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/a_lash_modes.py").read().split('\nif __name__=="__main__":')[0]);V=np.array([0,1.]);al=np.arange(len(H));Hh=np.array(H)
G,z,s,m=fitm(al,1,V);a,c=amp(al,G,z,s,V,np.arange(L));c=c[:,0]
FR=np.load("../../../fullrec/frames.npz",allow_pickle=True);print("measured:",{k:FR[k].shape for k in FR.files});pu=FR["pupil_full"].astype(float);op=FR["openness"].astype(float);f=lambda v:(lambda g:"%.2f"%np.corrcoef(c[g],v[g])[0,1])(np.isfinite(v))
sp=np.array([np.nanmean(op[h+1:h+3])-np.nanmean(op[h-2:h]) for h in Hh]);cl=np.array([l[(Hh>=h-1)&(Hh<=h+1)].ptp() if 0 else 0 for h in Hh])
A0=np.array([OUT[h]["C"] for h in H]);td=np.array([OUT[h].get("clipf",0) for h in H])
print("size of the pattern against: lid height",f(l),"| lid height squared",f((l-l.mean())**2),"| opening speed",f(sp),"| amount of speed",f(np.abs(sp)),"| pupil x",f(pu[Hh,0]),"| pupil y",f(pu[Hh,1]),"| time",f(Hh*1.),"| fan rotation",f(A0[:,0,1]-A0[:,1,0]+a[:,3]/100-a[:,4]/100),"| fan stretch x",f(A0[:,0,0]+a[:,2]/100),"y",f(A0[:,1,1]+a[:,5]/100),"| place x",f(A0[:,2,0]+a[:,0]),"y",f(A0[:,2,1]+a[:,1]))
ld=np.einsum("hpk,hk->hp",BZ,G[:,0]);zz=np.einsum("hpk,hk->hp",BZ,z);n=N.mean(0);print("pattern along the lashes: middle",ld.mean(1).round(1).tolist());print("root against tip size: %.2f, %.2f px"%(np.abs(ld[:,0]).mean(),np.abs(ld[:,-1]).mean()),"| against depth x sideways: r %.2f, depth x up: r %.2f"%(np.corrcoef(ld.ravel(),(zz*n[...,0]).ravel())[0,1],np.corrcoef(ld.ravel(),(zz*n[...,1]).ravel())[0,1]))
def rigid(ix,D2,it=30,seeds=3):
    best=None;n=len(ix)
    for sd in range(seeds):
        z,s=learn(ix,V);r=np.random.default_rng(sd);z=z/100;e=np.c_[r.normal(0,1,n),(l[ix]-LM)*K*100] if D2 else None;lam=.02
        for _ in range(it):
            Zp=np.einsum("hpk,hk->hp",BZ,z);X=np.concatenate([XA[ix],N[ix]*Zp[None,...,None]],-1);y=O[ix]-np.einsum("hpk,hk->hp",BZ,s);q=lstw(X.reshape(n,-1,8),y.reshape(n,-1),np.diag([.3]*6+[.05]*2));e=q[:,6:];mm=e.mean(0);e=e-mm;sc=e.std()+1e-9;e/=sc;z=z*sc;A=q[:,:6];Nd=np.einsum("thpk,tk->thp",N[ix],e);R=O[ix]-np.einsum("thpk,tk->thp",XA[ix],A)
            for h in range(L):M=np.concatenate([Nd[:,h,:,None]*BZ[h][None],np.broadcast_to(BZ[h],(n,6,3))],-1).reshape(n*6,-1);c_=lstw(M,R[:,h].ravel(),np.diag([1.]*3+[.5]*3));z[h],s[h]=c_[:3],c_[3:]
        Zp=np.einsum("hpk,hk->hp",BZ,z);res=np.abs(R-Nd*Zp-np.einsum("hpk,hk->hp",BZ,s)).mean()
        if best is None or res<best[0]:best=(res,z.copy(),s.copy(),e)
    return best
def testr(ix,z,s):
    Zp=np.einsum("hpk,hk->hp",BZ,z);X=np.concatenate([XA[ix],N[ix]*Zp[None,...,None]],-1);y=O[ix]-np.einsum("hpk,hk->hp",BZ,s);er=np.zeros_like(y)
    for h in range(L):w=np.arange(L)!=h;q=lstw(X[:,w].reshape(len(ix),-1,8),y[:,w].reshape(len(ix),-1),np.diag([.3]*6+[1.5]*2));er[:,h]=y[:,h]-np.einsum("tpk,tk->tp",X[:,h],q)
    return np.abs(er)
ue=np.unique(ep);p=np.random.default_rng(0).permutation(len(ue));F=[np.isin(ep,ue[p[i::7]]) for i in range(7)];e=[];w=[];r=np.random.default_rng(3)
for te in F:_,z_,s_,_=rigid(np.nonzero(~te)[0],True);e.append(testr(np.nonzero(te)[0],z_,s_));w.append(testr(np.nonzero(te)[0],z_[r.permutation(L)],s_))
e=np.concatenate(e);w=np.concatenate(w);print("RIGID 3D (one depth per lash, turn free about both axes, lid height not used): held-out mean %.2f median %.2f | depths swapped %.2f %.2f"%(e.mean(),np.median(e),w.mean(),np.median(w)))
b=rigid(al,True);u,sv,vt=np.linalg.svd(b[3]-b[3].mean(0),full_matrices=False);ang=np.degrees(np.arctan2(vt[0,1],vt[0,0]))%180;print("   the turn: main direction %.0f deg (90 = straight up/down), share %.2f; main turn against lid height r %.2f, second %.2f"%(ang,sv[0]**2/(sv**2).sum(),np.corrcoef(u[:,0],l)[0,1],np.corrcoef(u[:,1],l)[0,1]))
