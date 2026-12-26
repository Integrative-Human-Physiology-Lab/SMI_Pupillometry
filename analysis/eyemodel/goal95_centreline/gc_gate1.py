"""Gate 1 scores (PREREG_tracer.json): current linker (trace_<S>) against the joint tracer (trace_B<S><suffix>). A curve FOLLOWS a known lash where it lies within 3 px and 25 deg of it for >= 8 px
(gaps <= 3 px). Wrong join = the fewest known lashes that explain the curve in order, minus one. usage: gc_gate1.py <suffix or -> S3 S4 S5"""
from gc_metric import *
from gc_floor_runs import visruns
from gc_gain import dress
def runs(P,T,TT,bb):
    t=tang(P); F={}
    for k,q in enumerate(T):
        if (P.max(0)<bb[k][0]-3).any() or (P.min(0)>bb[k][1]+3).any(): continue
        D=np.linalg.norm(P[:,None]-q[None],axis=2); m=D.argmin(1); ok=(D[np.arange(len(P)),m]<=3)&(np.abs((t*TT[k][m]).sum(1))>np.cos(np.radians(25)))
        if ok.sum()>=8: F[k]=(cv2.morphologyEx(ok.astype(np.uint8)[None],cv2.MORPH_CLOSE,np.ones((1,5),np.uint8))[0]>0,m)
    out=[]; i=0
    while i<len(P):
        b=(0,-1)
        for k,(ok,m) in F.items():
            if ok[i]: e=np.flatnonzero(~ok[i:]); L=e[0] if len(e) else len(P)-i; b=max(b,(L,k))
        if b[0]>=8: out.append((b[1],i,i+b[0],F[b[1]][1][i],F[b[1]][1][i+b[0]-1])); i+=b[0]
        else: i+=1
    return out
def joins(C,T):
    TT=[tang(q) for q in T]; bb=[(q.min(0),q.max(0)) for q in T]; wrong=0; px=0; ends=[]
    for n,P in enumerate(C):
        r=runs(P,T,TT,bb); px+=len(P); wrong+=sum(a[0]!=b[0] for a,b in zip(r,r[1:]))
        if r:
            a,b=r[0],r[-1]
            if a[1]<=6: ends.append((n,a[0],a[3],np.sign(a[3]-a[4]),P[0]))
            if b[2]>=len(P)-6: ends.append((n,b[0],b[4],np.sign(b[4]-b[3]),P[-1]))
    miss=sum(1 for i,a in enumerate(ends) for b in ends[i+1:] if a[0]!=b[0] and a[1]==b[1] and a[3]!=b[3] and np.linalg.norm(a[4]-b[4])<=25 and (b[2]-a[2])*a[3]>-5); return wrong,miss,px
def one(tag,file):
    z=np.load(OUT+f"synth_{tag}.npz"); V=z["vis"] if "vis" in z else np.load(OUT+"synth_vis.npz")[tag]; vis=[r for q,v in zip(z["px"],V) for r in visruns(q,v,z["mask"])]; C=traces(file)[0]; a=summary(score(C,vis)); b=summary(score(dress(vis),[c["P"] for c in C])); w,m,px=joins([c["P"] for c in C],[resample(q.astype(float)) for q in z["px"]])
    return dict(curves=len(C),px=px,mean=a["ERR_all_mean"],median=a["err_all_median"],cov=100*a["COV3"],res_mean=a["ERR_resolvable"],res_median=a["med_resolvable"],back_mean=b["ERR_all_mean"],back_cov=100*b["COV3"],wrong1000=1000*w/px,missed=m)
if __name__=="__main__":
    suf="" if sys.argv[1]=="-" else sys.argv[1]; R={}
    for t in sys.argv[2:]:
        for nm,fl in (("current",t),("joint","B"+t+suf)):
            r=one(t,fl); R[t,nm]=r; print(f"{t} {nm:8s} "+" ".join(f"{k} {v:.2f}" for k,v in r.items()),flush=True)
    T=sys.argv[2:]; g=lambda n,k:np.mean([R[t,n][k] for t in T]); fall=[1-R[t,"joint"]["mean"]/R[t,"current"]["mean"] for t in T]
    c=dict(mean_falls_20pct=1-g("joint","mean")/g("current","mean")>=.2,falls_in_each=min(fall)>0,wrong_joins_fall=g("joint","wrong1000")<g("current","wrong1000"),back_mean_ok=g("joint","back_mean")<=1.02*g("current","back_mean"),back_cov_ok=g("joint","back_cov")>=g("current","back_cov")-1)
    print("AVERAGE "+" | ".join(f"{n}: "+" ".join(f"{k} {g(n,k):.2f}" for k in R[T[0],n]) for n in ("current","joint"))); print("mean falls by",[f"{100*x:.0f} %" for x in fall],c,"-> GATE 1",("PASS" if all(c.values()) else "FAIL") if T==["S30","S31","S32"] else "(development, not the gate)")
