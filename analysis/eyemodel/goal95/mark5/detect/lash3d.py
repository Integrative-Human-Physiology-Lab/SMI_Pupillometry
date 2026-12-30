# 3D from motion for lashes that ride on the lid (Tomasi-Kanade / Vid2Curve idea: error only ACROSS the hair). per frame: a free affine motion shared by all; turn = measured lid height (4.7 deg per 100 px) about one axis; per lash: depth z(u) along it. depth learned in one stretch, movement predicted in the other, px
import sys,io,contextlib,pickle;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/height_lid.py").read())
K=np.deg2rad(4.7)/100;D={}
for nm in RES:
    O,N,U,P=setup(nm);l=lidh(nm);D[nm]=[O,N,P,l]
LM=np.concatenate([D[k][3] for k in D]).mean();L=O.shape[1];BZ=np.stack([np.ones_like(U),U,U**2-.45],-1);PM=D["mt4"][2].mean(0);C0=PM.mean((0,1))
def solve(sets,ang=90.,nz=3,it=60,lam=2e-3,keep=None):   # sets: list of (O,N,l). returns z coefficients (px of depth), affines, static offsets per set
    w=np.arange(L) if keep is None else keep;d=np.array([np.cos(np.deg2rad(ang)),np.sin(np.deg2rad(ang))]);Q=(PM-C0)/100;z=np.zeros((L,nz));A=[np.zeros((len(s[0]),6)) for s in sets];St=[np.zeros((L,3)) for s in sets]
    XA=[np.stack([N[...,0],N[...,1],*(N[...,a]*Q[None,...,b] for a in(0,1) for b in(0,1))],-1) for _,N,_ in sets];XZ=[(K*(l-LM))[:,None,None,None]*(N@d)[...,None]*BZ[None,...,:nz] for _,N,l in sets]
    for _ in range(it):
        for i,(O,N,l) in enumerate(sets):
            zz=np.einsum("thpk,hk->thp",XZ[i],z);r=O-zz-np.einsum("hpk,hk->hp",BZ,St[i]);X=XA[i][:,w].reshape(len(O),-1,6);A[i]=np.linalg.solve(np.einsum("tnk,tnj->tkj",X,X)+.3*np.eye(6),np.einsum("tnk,tn->tk",X,r[:,w].reshape(len(O),-1))[...,None])[...,0]
        for h in range(L):
            M=[];Y=[]
            for i,(O,N,l) in enumerate(sets):
                R=O[:,h]-np.einsum("tpk,tk->tp",XA[i][:,h],A[i]);x=XZ[i][:,h];M.append((x-x.mean(0)).reshape(-1,nz));Y.append((R-R.mean(0)).ravel())
            M=np.concatenate(M);Y=np.concatenate(Y);z[h]=np.linalg.solve(M.T@M+lam*np.diag([1,1,2][:nz])*1.,M.T@Y)
            for i,(O,N,l) in enumerate(sets):R=(O[:,h]-np.einsum("tpk,tk->tp",XA[i][:,h],A[i])-XZ[i][:,h]@z[h]).mean(0);St[i][h]=np.linalg.lstsq(BZ[h],R,rcond=None)[0]
    return z,A,St,XA,XZ
def score(s,z,ang=90.,nz=3):   # unseen stretch, depth fixed: affine of a frame from the OTHER lashes; movement of the lash predicted; rms px
    O,N,l=s;d=np.array([np.cos(np.deg2rad(ang)),np.sin(np.deg2rad(ang))]);Q=(PM-C0)/100;XA=np.stack([N[...,0],N[...,1],*(N[...,a]*Q[None,...,b] for a in(0,1) for b in(0,1))],-1);Z=np.einsum("thpk,hk->thp",(K*(l-LM))[:,None,None,None]*(N@d)[...,None]*BZ[None,...,:nz],z);R=O-Z;R=R-R.mean(0);XA=XA-XA.mean(0)*0;e=np.zeros_like(O)
    for h in range(L):
        w=np.arange(L)!=h;X=XA[:,w].reshape(len(O),-1,6);a=np.linalg.solve(np.einsum("tnk,tnj->tkj",X,X)+.3*np.eye(6),np.einsum("tnk,tn->tk",X,R[:,w].reshape(len(O),-1))[...,None])[...,0];q=R[:,h]-np.einsum("tpk,tk->tp",XA[:,h],a);e[:,h]=q-q.mean(0)
    return e
if __name__=="__main__":
    S={k:(D[k][0],D[k][1],D[k][3]) for k in D};r=np.random.default_rng(0);rms=lambda e:np.sqrt((e**2).mean());ma=lambda e:np.abs(e).mean()
    for lam in(2e-3,2e-2,.2):
        print("--- depth held back by",lam)
        for a,b in(("mt4","mt4a"),("mt4a","mt4")):
            z=solve([S[a]],lam=lam)[0];e=score(S[b],z);e0=score(S[b],z*0);n=[ma(score(S[b],z[r.permutation(L)])) for _ in range(40)]
            print("depth from %-4s -> unseen %-4s | mean px across the hair: flat %.3f, with depth %.3f, depths swapped median %.3f best %.3f (as good %d of 40) | lashes better %d of %d | depth spread %.0f px = %.1f mm"%(a,b,ma(e0),ma(e),np.median(n),min(n),sum(v<=ma(e) for v in n),(np.abs(e).mean((0,2))<np.abs(e0).mean((0,2))).sum(),L,z[:,0].std(),z[:,0].std()/57.4),flush=True)
    print("direction of the turn (90 = lid moves straight up and down):",{ang:tuple(round(float(ma(score(S[b],solve([S[a]],ang=ang,lam=2e-2,it=30)[0],ang=ang))),3) for a,b in(("mt4","mt4a"),("mt4a","mt4"))) for ang in(0,30,60,75,90,105,120,150)})
    # plant: known depths, real noise size
    for sd in range(3):
        q=np.random.default_rng(sd);zt=np.c_[q.normal(0,60,L),q.normal(0,40,L),q.normal(0,10,L)];T={}
        for k in S:O,N,l=S[k];T[k]=((K*(l-LM))[:,None,None]*N[...,1]*np.einsum("hpk,hk->hp",BZ,zt)[None]+np.repeat(q.normal(0,.2,O.shape[:2])[...,None],6,2)+q.normal(0,.1,O.shape[:2])[...,None]*U,N,l)
        z=solve([T["mt4"]],lam=2e-2)[0];print("PLANT %d: flat %.3f -> with depth %.3f on the unseen stretch | true against found depth r %.2f"%(sd,ma(score(T["mt4a"],z*0)),ma(score(T["mt4a"],z)),np.corrcoef(zt[:,0],z[:,0])[0,1]))
    z=solve(list(S.values()),lam=2e-2)[0];pickle.dump(dict(z=z,K=K,LM=LM),open("detect/lash3d.pkl","wb"))
