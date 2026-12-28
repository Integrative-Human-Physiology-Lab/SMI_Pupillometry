# redo of the light test on all reopenings with the eyeball centre moved sideways (dx mm). (1) lamps re-solved from the reflections; (2) map over light directions: error of predicted shadow motion, anchored at the steady frame only
import sys,json,pickle,time,numpy as np
from scipy.optimize import least_squares
from multiprocessing import Pool
B="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/";sys.path.insert(0,B+"fullrec/code");sys.path.insert(0,B+"light_model/code")
DX=None
def setup(dx):
    global DX,FM,G,rig,sdir,az_el;DX=dx
    import fr_model as FM,geom_bn as G,rig
    from bundle import sdir,az_el
    if not hasattr(FM.Reo,"_o"):
        FM.Reo._o=FM.Reo.set
        def st(s):
            if not hasattr(s,"_sh"):
                s._sh=1;s.eyeT=np.array(s.eyeT,float)+[DX,0,0];a=np.radians(s.gaze[0]);s.gaze=(float(np.degrees(np.arcsin(np.clip(np.sin(a)+DX/10.48,-1,1)))),s.gaze[1])
            FM.Reo._o(s)
        FM.Reo.set=st
def lamps(dx):
    setup(dx);g0=np.degrees(np.arcsin(dx/10.48));O=[]
    for i in FM.REO:
        try:PJ=json.load(open(f"{FM.D}/pose/{i}.json"))["frames"]
        except Exception:continue
        for f,p in list(PJ.items())[-3:]:
            if p.get("glints_full") and len(p["glints_full"])==2 and p.get("limbus_full") and p.get("T"):O.append((np.array(p["glints_full"][0])-[235,0],np.array(p["glints_full"][1])-[235,0],np.array(p["limbus_full"][:2])-[235,0],p.get("gaze",[0,0]),p["T"]))
    O=O[::max(1,len(O)//60)];n=len(O);gz=np.array([o[3] for o in O],float);T=np.array([o[4][:2] for o in O],float);T0=T.copy();T0[:,0]+=dx;gz[:,0]=np.degrees(np.arcsin(np.sin(np.radians(gz[:,0]))+dx/10.48))
    R=json.load(open(B+"light_model/PROPOSED_RIG_LEDS.json"));p0=np.r_[R["LED_temporal"]["pos_mm"],R["LED_nasal"]["pos_mm"],gz.ravel(),T0.ravel()]
    # globe position per frame held near its shifted value (headset steady), gaze free
    def res(p):
        lt,ln=p[:3],p[3:6];g=p[6:6+2*n].reshape(n,2);t=np.c_[p[6+2*n:].reshape(n,2),np.zeros(n)];r=[]
        for k,o in enumerate(O):r+=list(rig.glint_px(g[k],t[k],lt)-o[0])+list(rig.glint_px(g[k],t[k],ln)-o[1])+list(rig.limbus_px(g[k],t[k])-o[2])+list((t[k,:2]-T0[k])/.05)
        return np.array(r+[(np.linalg.norm(lt)-33)/20,(np.linalg.norm(ln)-60)/40])
    from scipy.sparse import lil_matrix
    J=lil_matrix((8*n+2,len(p0)),dtype=int);J[:,:6]=1
    for k in range(n):J[8*k:8*k+8,6+2*k:8+2*k]=1;J[8*k:8*k+8,6+2*n+2*k:8+2*n+2*k]=1
    o=least_squares(res,p0,jac_sparsity=J,loss="soft_l1",max_nfev=60);e=o.fun[:8*n].reshape(n,8)[:,:4]
    return dict(n=n,temporal=o.x[:3].tolist(),nasal=o.x[3:6].tolist(),refl_err=float(np.median(np.abs(e))))
def one(a):
    dx,ids,Ls=a;setup(dx);out=[]
    for i in ids:
        try:R=FM.Reo(i)
        except Exception as e:continue
        if R.s.shape[1]==0 or len(R.xk)==0:continue
        R.set();P3=[R.caster3d(R.lam0+o) for o in FM.DLAM[::2]];s0=R.s[R.il];n=R.s.shape[1];jj=np.arange(n);E=np.full((len(Ls),n),np.nan);V=R.sval.copy();V[R.il]=False;tr=np.where(V.any(1))[0]
        mv=np.array([np.median(np.linalg.norm(R.s[V[:,j],j]-s0[j],axis=1)) if V[:,j].any() else np.nan for j in jj])
        for l,L in enumerate(Ls):
            Pp=np.stack([R.shadow_of(P,np.array(L)) for P in P3]);dd=np.linalg.norm(Pp[:,R.il][:,None]-s0[None,:,None],axis=-1);dd=np.where(np.isfinite(dd)&R.cand[None],dd,np.inf)
            for j in jj:
                if not np.isfinite(mv[j]):continue
                oi,k=np.unravel_index(dd[:,j].argmin(),dd[:,j].shape)
                if dd[oi,j,k]>15:continue
                po=Pp[oi,:,k]+s0[j]-Pp[oi,R.il,k];e=np.linalg.norm(po[V[:,j]]-R.s[V[:,j],j],axis=1);e=np.where(np.isfinite(e),e,40);E[l,j]=np.median(e)
        out.append((i,E,mv))
    return out
if __name__=="__main__":
    t0=time.time();setup(0.);acc=json.load(open(f"{FM.D}/borders_checked.json"))["accepted"];ids=[i for i in FM.REO if i in set(acc)];print(len(ids),"reopenings",flush=True)
    AZ=np.arange(-70,71,14);EL=np.arange(-30,46,15);RES={}
    for dx in(0.,-2.78):
        with Pool(1) as p:Lp=p.apply(lamps,(dx,))
        Ls=[(200*sdir(a,e)).tolist() for e in EL for a in AZ]+[Lp["temporal"],Lp["nasal"]]
        with Pool(3) as p:R=sum(p.imap_unordered(one,[(dx,ids[k::12],Ls) for k in range(12)]),[])
        E=np.concatenate([r[1] for r in R],1);mv=np.concatenate([r[2] for r in R]);g=mv>=15;C=np.where(np.isfinite(E),np.minimum(E,40),40)[:,g];RES[dx]=dict(E=E,mv=mv,lamps=Lp,Ls=Ls,ids=[r[0] for r in R for _ in range(r[1].shape[1])])
        print("\n=== eyeball moved %.2f mm | moving shadow tracks %d (stay-still error %.1f px) | %.0f s"%(dx,g.sum(),np.median(mv[g]),time.time()-t0));print("lamps from reflections (error %.1f px, n %d): temporal az %.0f el %.0f r %.0f | nasal az %.0f el %.0f r %.0f"%(Lp["refl_err"],Lp["n"],*az_el(np.array(Lp["temporal"])),*az_el(np.array(Lp["nasal"]))))
        print("median error px (missing = 40), rows = light height, columns = azimuth (+ nose)");print("       "+" ".join("%5d"%a for a in AZ));M=np.median(C[:-2],1).reshape(len(EL),-1);cv=np.isfinite(E[:-2][:,g]).mean(1).reshape(len(EL),-1)
        for e,r,c in zip(EL,M,cv):print("%4d | "%e+" ".join("%5.1f"%x for x in r)+"   reach % "+" ".join("%3.0f"%(100*x) for x in c))
        for nm,l in(("temporal lamp",-2),("nasal lamp",-1)):print(nm,"median %.1f, reach %.0f%%, median where reached %.1f"%(np.median(C[l]),100*np.isfinite(E[l,g]).mean(),np.nanmedian(E[l,g])))
        pickle.dump(RES,open("detect/lightmap.pkl","wb"));sys.stdout.flush()
