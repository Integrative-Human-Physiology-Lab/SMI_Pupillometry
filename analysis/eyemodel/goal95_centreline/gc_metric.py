"""THE METRIC (PREREG_metric.json). Real side = traced curves of a stack; other side = any curve set (projected 3D strands, the other stack's
curves, the known synthetic strands, shifted sets for chance)."""
from gc_common import *
import pickle
from gc_steger import resample
import mc2_lidband as LB
def tang(P,h=4):
    n=len(P); i=np.arange(n); t=P[np.minimum(i+h,n-1)]-P[np.maximum(i-h,0)]; return t/(np.linalg.norm(t,axis=1,keepdims=True)+1e-9)
def dens(q): return resample(q,.5)
def seg_dist(P,Q):
    """point -> polyline distance (exact on segments) and the segment direction"""
    a,b=Q[:-1],Q[1:]; ab=b-a; L2=(ab**2).sum(1)+1e-12; u=np.clip(((P[:,None]-a[None])*ab[None]).sum(2)/L2,0,1); c=a[None]+u[...,None]*ab[None]; d=np.linalg.norm(P[:,None]-c,axis=2); k=d.argmin(1); return d[np.arange(len(P)),k],k
def traces(tag):
    """traceable curves of a stack + per-point resolvable flag + lash/shadow pair flag"""
    f=pickle.load(open(OUT+f"trace_{tag}.pkl","rb")); C=[dict(P=P.astype(float),con=c,w=w,s=s) for P,c,w,s in zip(f["P"],f["con"],f["w"],f["sig"])]; real=tag[0] in "THMC"
    if tag[0]=="M": _m=[r["g0"] for r in json.loads(str(np.load(OUT+"mstack.npz")["meta"]))].index(int(tag[1:])); _s=json.load(open(OUT+"mreg0.json"))[_m]
    back=(lambda P:P-np.stack([np.interp(P[:,0],[210,610,965,1225],[x[k] for x in _s]) for k in (1,2)],1)) if tag[0]=="M" else (lambda P:P)
    for c in C: c["len"]=len(c["P"]); c["t"]=tang(c["P"]); c["fwhm"]=np.sqrt(c["w"]**2+(1.9*c["s"])**2)          # ~FWHM of a bar w blurred by s
    allp=np.concatenate([c["P"] for c in C]); own=np.concatenate([np.full(c["len"],i) for i,c in enumerate(C)]); good=np.concatenate([c["con"]>=2 for c in C]); allt=np.concatenate([c["t"] for c in C])
    hug=LB.huggers([back(c["P"])[::4] for c in C]) if real else [dict(hugger=False)]*len(C); out=[]
    for i,c in enumerate(C):
        D=np.linalg.norm(c["P"][:,None]-allp[None],axis=2); D[:,(own==i)|~good]=1e9; k=D.argmin(1); near=D[np.arange(c["len"]),k]; par=np.abs((c["t"]*allt[k]).sum(1))>np.cos(np.radians(15)); r=(near>=c["fwhm"])&(c["con"]>=4)
        i0=0; rr=np.zeros_like(r)
        while i0<len(r):
            if not r[i0]: i0+=1; continue
            j=i0
            while j<len(r) and r[j]: j+=1
            if j-i0>=10: rr[i0:j]=True
            i0=j
        c["res"]=rr; c["near"]=near; c["med"]=float(np.median(c["con"])); c["hug"]=hug[i]["hugger"]; c["id"]=i; c["clump"]=float(np.median(c["w"]))>9.
        # possible lash + its own shadow: ONE other curve runs parallel (<= 15 deg) at a near-constant offset (sd <= 1.5 px, 1.5-16 px) over >= 20 px
        c["pair"]=-1; pp=(near<16)&par
        for j in np.unique(own[k[pp]]) if pp.any() else []:
            m=pp&(own[k]==j)
            if m.sum()>=20 and near[m].std()<=1.5: c["pair"]=int(j)
        c["ok"]=c["len"]>=20 and c["med"]>=4 and not c["hug"]; out.append(c)
    af=OUT+"alpha_mean.npy"
    if real and os.path.exists(af):                          # AMENDMENT 2026-12-25 (before any refit was scored): lash evidence = median frozen-LashNet alpha >= .15 (skin texture has none); reported NEXT TO the preregistered set
        A=np.load(af)
        for c in out: _q=back(c["P"]); c["alpha"]=float(np.median(cv2.remap(A,_q[None,:,0].astype(np.float32),_q[None,:,1].astype(np.float32),1)))
    return [c for c in out if c["ok"]],out
def score(real,other):
    """other: list of (m,2) polylines. Per real curve the ONE curve with the smallest mean distance over the whole trace, uncapped"""
    O=[dens(np.asarray(q,float)) for q in other]; bb=np.array([np.r_[q.min(0),q.max(0)] for q in O]); R=[]
    TO=[np.diff(q,axis=0) for q in O]; TO=[t/(np.linalg.norm(t,axis=1,keepdims=True)+1e-9) for t in TO]
    for c in real:
        P=c["P"]; ce=P.mean(0); lb=np.hypot(np.maximum(np.maximum(bb[:,0]-ce[0],ce[0]-bb[:,2]),0),np.maximum(np.maximum(bb[:,1]-ce[1],ce[1]-bb[:,3]),0)); best=(1e9,-1,None); anyd=np.full(len(P),1e9)
        for j in np.argsort(lb):
            if lb[j]>best[0] and lb[j]>c["len"]/2+8: break
            d,k=seg_dist(P,O[j]); al=np.abs((c["t"]*TO[j][k]).sum(1))>np.cos(np.radians(25)); anyd=np.minimum(anyd,np.where(al,d,1e9))
            if d.mean()<best[0]: best=(d.mean(),j,d,al)
        R.append(dict(id=c["id"],n=len(P),d=best[2],al=best[3],j=int(best[1]),mean=float(best[0]),res=c["res"],any=anyd,con=c["med"],pair=c["pair"],clump=c["clump"]))
    return R
def summary(R):
    d=np.concatenate([r["d"] for r in R]); al=np.concatenate([r["al"] for r in R]); rs=np.concatenate([r["res"] for r in R]); an=np.concatenate([r["any"] for r in R]); m=np.array([r["mean"] for r in R]); f=lambda x:round(float(x),3); cov=(d<=3)&al; 
    o=dict(n_traces=len(R),arc_px=len(d),ERR_all_mean=f(d.mean()),err_all_median=f(np.median(d)),err_all_p90=f(np.percentile(d,90)),per_trace_mean=f(m.mean()),per_trace_median=f(np.median(m)),COV3=f(cov.mean()),COV1=f(((d<=1)&al).mean()),err_within_cov3=f(d[cov].mean()) if cov.any() else None,
           share_resolvable=f(rs.mean()),ERR_resolvable=f(d[rs].mean()) if rs.any() else None,med_resolvable=f(np.median(d[rs])) if rs.any() else None,COV3_resolvable=f(cov[rs].mean()) if rs.any() else None,
           any_curve_cov3=f((an<=3).mean()),any_curve_err=f(an[an<=3].mean()) if (an<=3).any() else None,any_curve_err_resolvable=f(an[(an<=3)&rs].mean()) if ((an<=3)&rs).any() else None,any_curve_med_resolvable=f(np.median(an[(an<=3)&rs])) if ((an<=3)&rs).any() else None)
    return o
def shifted(curves,dx):
    """shift along the lid: x by dx, y by the border's own change"""
    b=DA.border531(); xs=np.arange(len(b)); out=[]
    for q in curves: q=np.asarray(q,float).copy(); y0=np.interp(q[:,0].mean(),xs,b); q[:,0]+=dx; q[:,1]+=np.interp(q[:,0].mean(),xs,b)-y0; out.append(q)
    return out
def show(nm,s): print(f"{nm:34s} err all {s['ERR_all_mean']:7.3f} med {s['err_all_median']:6.3f} p90 {s['err_all_p90']:7.2f} | cov3 {s['COV3']:.3f} cov1 {s['COV1']:.3f} | resolvable {s['share_resolvable']:.2f}: err {s['ERR_resolvable']} med {s['med_resolvable']} cov {s['COV3_resolvable']} | any-curve cov3 {s['any_curve_cov3']} err {s['any_curve_err']} (res {s['any_curve_err_resolvable']}, med {s['any_curve_med_resolvable']}) n {s['n_traces']} px {s['arc_px']}",flush=True)
