"""(1) Split the difference between same-height runs into trace noise / registration / rest. (2) 'ADJUSTED PER MOMENT': 2 numbers per strand, fitted on half a of a run, scored on half b.
RULES FIXED BEFORE SEEING ANY NUMBER (2026-12-25)
 split: matched curves = the metric's one best curve covers >= 60 % of the trace within 6 px. Per matched curve: median perpendicular offset (position) -> robust variance (1.4826 MAD)^2.
        noise N = same run a-b; via T total V = run i - run j over T; direct D = same pair registered directly; S = direct after a further smooth field (cubic polynomial) fitted on OTHER curves (5-fold).
        registration = V - S (what a better smooth warp removes), rest = S - N.
 adjust: strand = model strand (strands3d_T, observed part). Rooted: rotation about the root + bend, d(s) = p1 s/L + p2 (s/L)^2; loose piece: shift + rotation, d(s) = p1 + p2 (2s/L-1). Prior sd 2 px (p1)
        and 1 px (p2), data = perpendicular offsets to the nearest aligned trace of half a within 6 px, every 5 px, sd 1 px, robust, 6 rounds. No adjustment if half a gives no support.
 score: THE metric, real = traces of half b. Arms: none / own half a / half a of ANOTHER run / half a of all other runs averaged. Image check on half b (no trace involved): darkness at the curve against 5 px either side."""
from gc_gain import *
RUNS=[49442,49531,49570,49626,49885]; REFR=49626; TR={k:traces(k) for k in [f"Cr{g}{h}" for g in RUNS for h in "ab"]+[f"Cd{g}a" for g in RUNS if g!=REFR]}; cur=lambda k:[c["P"] for c in TR[k][1] if not c["hug"]]
def offs(A,B):
    out=[]
    for c,r in zip(A,score(A,B)):
        if ((r["d"]<=6)&r["al"]).mean()<.6: continue
        q=dens(B[r["j"]]); d,k=seg_dist(c["P"],q); P=c["P"]; v=q[k]-P; n=np.stack([-c["t"][:,1],c["t"][:,0]],1); n=n*np.where(n[:,1:]>0,1,-1) if abs(c["t"][:,0]).mean()>.7 else n*np.where(n[:,:1]>0,1,-1); o=(v*n).sum(1); out.append([*P.mean(0),*n.mean(0),np.median(o),c["res"].mean()>.5])
    return np.array(out)
var=lambda x:(1.4826*np.median(np.abs(x-np.median(x))))**2; rv0=lambda x:(1.4826*np.median(np.abs(x)))**2
def smooth_cv(O):
    A=PB(O[:,:2]); X=np.c_[A*O[:,2:3],A*O[:,3:4]]; r=np.full(len(O),np.nan); f=np.random.default_rng(1).integers(0,5,len(O))
    for k in range(5):
        t=f!=k; w=np.ones(t.sum())
        for _ in range(10): p=np.linalg.solve((X[t]*w[:,None]).T@X[t]+1.*np.eye(16),(X[t]*w[:,None]).T@O[t,4]); e=O[t,4]-X[t]@p; w=1/(1+(e/1.5)**2)
        r[~t]=O[~t,4]-X[~t]@p
    return r
def basis(L,rooted): s=np.linspace(0,1,L); return np.stack([s,s*s],1) if rooted else np.stack([np.ones(L),2*s-1],1)
def adjust(S,C):
    A=np.concatenate(C); TA=np.concatenate([tang(c) for c in C]); tr=cKDTree(A); out=[]
    for P,ro in S:
        P5=P; B=basis(len(P),ro); t=tang(P); n=np.stack([-t[:,1],t[:,0]],1); p=np.zeros(2); i=np.arange(0,len(P),5)
        for _ in range(6):
            q=P[i]+(B[i]@p)[:,None]*n[i]; d,k=tr.query(q,k=10,distance_upper_bound=6.); ok_=np.isfinite(d); k=np.where(ok_,k,0); al=(np.abs((TA[k]*t[i][:,None]).sum(2))>COS)&ok_; d=np.where(al,d,1e9); j=d.argmin(1); h=d[np.arange(len(i)),j]<1e8
            if h.sum()<3: p=np.zeros(2); break
            e=((A[k[np.arange(len(i)),j]]-P[i])*n[i]).sum(1)[h]; X=B[i][h]; w=1/(1+((e-X@p)/2)**2); p=np.linalg.solve((X*w[:,None]).T@X+np.diag([1/4.,1.]),(X*w[:,None]).T@e)
        out.append(p)
    return np.array(out)
def move(S,p): return [P+(basis(len(P),ro)@q)[:,None]*np.stack([-tang(P)[:,1],tang(P)[:,0]],1) for (P,ro),q in zip(S,p)]
def dark(I,C):
    v=[]
    for P in C: t=tang(P); n=np.stack([-t[:,1],t[:,0]],1); g=lambda o:cv2.remap(I,(P+o*n)[None,:,0].astype(np.float32),(P+o*n)[None,:,1].astype(np.float32),1)[0]; v.append(np.mean((g(5)+g(-5))/2-g(0)))
    return np.array(v)
if __name__=="__main__":
    out={}; Ns,Vs,Ss,Ds,Vr=[],[],[],[],[]
    print("SPLIT. median px / cover of the metric, and robust sd of per-curve position (matched curves)")
    for g in RUNS: s=summary(score(TR[f"Cr{g}a"][0],cur(f"Cr{g}b"))); O=offs(TR[f"Cr{g}a"][0],cur(f"Cr{g}b")); Ns.append([s["err_all_median"],s["COV3"],s["med_resolvable"],s["ERR_all_mean"],rv0(O[:,4]),len(O)])
    for g in RUNS:
        for h in RUNS:
            if g!=h: s=summary(score(TR[f"Cr{g}a"][0],cur(f"Cr{h}a"))); O=offs(TR[f"Cr{g}a"][0],cur(f"Cr{h}a")); Vs.append([s["err_all_median"],s["COV3"],s["med_resolvable"],s["ERR_all_mean"],rv0(O[:,4]),rv0(smooth_cv(O))])
    for h in RUNS:
        if h!=REFR:
            for k,L in ((f"Cd{h}a",Ds),(f"Cr{h}a",Vr)): s=summary(score(TR[f"Cr{REFR}a"][0],cur(k))); O=offs(TR[f"Cr{REFR}a"][0],cur(k)); L.append([s["err_all_median"],s["COV3"],s["med_resolvable"],s["ERR_all_mean"],rv0(O[:,4]),rv0(smooth_cv(O))])
    f=lambda n,X:print(f"  {n:52s} n {len(X):2d} | median {np.mean([x[0] for x in X]):.2f} (range {min(x[0] for x in X):.2f}-{max(x[0] for x in X):.2f}) cover {100*np.mean([x[1] for x in X]):.0f} % resolvable {np.mean([x[2] for x in X]):.2f} mean {np.mean([x[3] for x in X]):.2f} | position sd {np.sqrt(np.mean([x[4] for x in X])):.2f}"+(f", after smooth field from other curves {np.sqrt(np.mean([x[5] for x in X])):.2f}" if len(X[0])>5 and X is not Ns else ""),flush=True)
    f("same run, half a vs half b",Ns); f("different runs, registered via T (all pairs)",Vs); f("  pairs with run 49626, via T",Vr); f("  the same pairs, registered directly",Ds)
    V,N=np.mean([x[4] for x in Vs]),np.mean([x[4] for x in Ns]); R=np.mean([x[4] for x in Vr]); S=min(np.mean([x[5] for x in Vs]),np.mean([min(x[4],x[5]) for x in Ds])*V/R); print(f"  SHARES of position variance between runs ({V:.2f} px^2): trace noise {100*N/V:.0f} %, registration {100*(V-S)/V:.0f} %, rest {100*(S-N)/V:.0f} % -> rest sd {np.sqrt(max(S-N,0)):.2f} px"); out["split"]=dict(N=N,V=V,S=S,same=Ns,via=Vs,direct=Ds,via_ref=Vr)
    z=np.load(OUT+"strands3d_T_ph.npz"); S0=[(resample(q[max(int(round(h*len(q))),0):].astype(float)),bool(r)) for q,h,r in zip(z["px"],z["hidden_share"],z["rooted"])]; S0=[s for s in S0 if len(s[0])>=12]; adj={g:adjust(S0,cur(f"Cr{g}a")) for g in RUNS}; arms={k:[] for k in ("none","own half a","another run","mean of other runs")}; dk={k:[] for k in arms}
    print("ADJUSTED PER MOMENT: strands",len(S0),"| |p1| p50/p90",np.percentile(np.abs(np.concatenate([a[:,0] for a in adj.values()])),[50,90]).round(2),"|p2|",np.percentile(np.abs(np.concatenate([a[:,1] for a in adj.values()])),[50,90]).round(2))
    for g in RUNS:
        I=np.load(OUT+f"stack_Cr{g}b.npz")["mean"].astype(np.float32); b=TR[f"Cr{g}b"][0]
        for k,P in [("none",[0*adj[g]]),("own half a",[adj[g]]),("another run",[adj[h] for h in RUNS if h!=g]),("mean of other runs",[np.mean([adj[h] for h in RUNS if h!=g],0)])]:
            q=[(summary(score(b,move(S0,p))),np.mean(dark(I,move(S0,p)))) for p in P]; arms[k].append({m:float(np.mean([x[0][m] for x in q])) for m in KEY}); dk[k].append(float(np.mean([x[1] for x in q])))
    for k,L in arms.items(): print(f"  {k:20s} mean {np.mean([x['ERR_all_mean'] for x in L]):.2f} median {np.mean([x['err_all_median'] for x in L]):.2f} cover {100*np.mean([x['COV3'] for x in L]):.0f} % | resolvable mean {np.mean([x['ERR_resolvable'] for x in L]):.2f} median {np.mean([x['med_resolvable'] for x in L]):.2f} | better median than 'none' in {sum(x['err_all_median']<y['err_all_median'] for x,y in zip(L,arms['none']))}/{len(L)} runs | darkness at curve in half b {np.mean(dk[k]):.2f} grey (better in {sum(x>y for x,y in zip(dk[k],dk['none']))}/{len(L)})")
    ce=[c for c in np.corrcoef(np.array([adj[g][:,0] for g in RUNS]))[np.triu_indices(5,1)]]; print("adjustments (p1) correlate between runs:",np.round(ce,2),"mean",round(float(np.mean(ce)),2)); out.update(arms=arms,dark=dk); json.dump(out,open(OUT+"moment.json","w"),indent=1,default=float)
