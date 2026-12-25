"""Where does the metric's tail come from? A BREAKDOWN of ERR_all_mean / ERR_resolvable (PREREG_metric.json stays the headline).
Rules fixed before any number was seen (2026-12-25). Side A = the traced held-out curves (as in the metric), side B = model strands, the T trace, or the synthetic truth.
Each point of A keeps the metric's distance d to its ONE best B curve j. d <= 3 px: 'near'. d > 3 px, first rule that fits:
 clump    : A or j is a clump (width > 9 px) and d <= the larger clump width -> same bundle, other edge
 parallel : another B curve covers the point (<= 3 px, <= 25 deg), and over most of that run j runs alongside (<= 25 deg, <= 16 px) -> neighbours swapped
 split    : another B curve covers it and j has already ENDED (its nearest point is an end) -> one side joined, the other did not
 crossing : another B curve covers it and j goes on elsewhere -> different link at a crossing
 absent   : no B curve covers it and < 20 % of the whole A curve is covered by any B curve -> the lash is not in B at all
 overshoot: no B curve covers it, j has ended, and the run reaches an end of A -> A runs on further than B
 gap      : no B curve covers it, anything else
Shares add up to the mean. 'referee' (H1/H2 only): at the tail points, does the third stack's single best curve follow A (<= 3 px)?"""
from gc_metric import *
CA=["near","clump","parallel","split","crossing","absent","overshoot","gap"]
def runs(m):
    e=np.flatnonzero(np.diff(np.r_[0,m.astype(int),0])); return list(zip(e[::2],e[1::2]))
def split(A,B,wB,clB,ref=None):
    """A: traces(); B polylines; wB median widths; clB clump flags -> per point d, cause, res, curve id, referee"""
    R=score(A,B); RF=score(A,ref) if ref is not None else None; O=[]
    for n,(c,r) in enumerate(zip(A,R)):
        q=dens(np.asarray(B[r["j"]],float)); d,k=seg_dist(c["P"],q); t=np.diff(q,axis=0); t/=np.linalg.norm(t,axis=1,keepdims=True)+1e-9; par=np.abs((c["t"]*t[k]).sum(1))>np.cos(np.radians(25)); end=(k<=1)|(k>=len(q)-3); cov=r["any"]<=3; far=d>3; z=np.zeros(len(d),int); w=max([np.median(c["w"])]*bool(c["clump"])+[wB[r["j"]]]*bool(clB[r["j"]])+[0])
        cl=far&(d<=w); z[cl]=1
        for a,b in runs(far&~cl&cov): s=slice(a,b); p=(par[s]&(d[s]<=16)).mean()>.5; z[s]=2 if p else np.where(end[s],3,4)
        ab=cov.mean()<.2
        for a,b in runs(far&~cl&~cov): s=slice(a,b); z[s]=5 if ab else np.where(end[s]&(a==0 or b==len(d)),6,7)
        O.append(np.c_[d,z,c["res"],np.full(len(d),n),(RF[n]["d"]<=3) if RF else np.full(len(d),np.nan)])
    return np.concatenate(O)
def table(nm,X,out):
    for part,m in (("all",np.ones(len(X),bool)),("resolvable",X[:,2]>0)):
        x=X[m]; tot=x[:,0].sum(); o=dict(mean=x[:,0].mean(),median=np.median(x[:,0]),points=len(x)); print(f"{nm} | {part}: mean {o['mean']:.2f} median {o['median']:.2f}  tail (>3 px) {100*(x[:,1]>0).mean():.0f} % of points")
        for i,c in enumerate(CA):
            s=x[:,1]==i; o[c]=dict(points=float(s.mean()),px=float(x[s,0].sum()/len(x)),share=float(x[s,0].sum()/tot),curves=len(np.unique(x[s,3])),referee_with_A=None if not s.any() or np.isnan(x[s,4]).any() else float(x[s,4].mean())); v=o[c]; print(f"    {c:9s} {100*v['points']:5.1f} % of points | {v['px']:5.2f} px = {100*v['share']:3.0f} % of the mean | {v['curves']:3d} curves"+("" if v["referee_with_A"] is None else f" | referee follows A {100*v['referee_with_A']:.0f} %"))
        cs=np.sort([x[x[:,3]==i,0].sum() for i in np.unique(x[:,3])])[::-1]; o["top10pct_curves_share"]=float(cs[:max(1,len(cs)//10)].sum()/tot); print(f"    worst 10 % of curves carry {100*o['top10pct_curves_share']:.0f} % of the mean"); out[f"{nm} | {part}"]=o
if __name__=="__main__":
    out={}; TR={t:traces(t) for t in ("T","H1","H2")}; g=lambda al:([c["P"] for c in al],[np.median(c["w"]) for c in al],[c["clump"] for c in al]); by={c["id"]:c for c in TR["T"][1]}
    z=np.load(OUT+"strands3d_T_ph.npz"); M=([q.astype(float) for q in z["px"]],[np.median(by[i]["w"]) for i in z["trace_id"]],list(z["clump"])); X={}
    for h,o in (("H1","H2"),("H2","H1")):
        for nm,B in (("model",M),("T trace (floor)",g(TR["T"][1]))): X[nm,h]=split(TR[h][0],*B,ref=[c["P"] for c in TR[o][1]]); table(f"{nm} vs {h}",X[nm,h],out)
        a,b=X["model",h],X["T trace (floor)",h]
        for part,m in (("all",a[:,2]>-1),("resolvable",a[:,2]>0)):
            f=m&(a[:,1]>0); s=float(a[f&(b[:,1]>0),0].sum()/a[f,0].sum()); out[f"model tail also in floor {h} {part}"]=s; print(f"  {h} {part}: {100*s:.0f} % of the model's tail sits where the T trace itself is also > 3 px from {h}")
    OK=[c for c in TR["T"][1] if not c["hug"]]; kept={int(i) for i in z["trace_id"]}; table("model vs its own T trace",split([c for c in TR["T"][0]],*M),out); print("traceable T curves with no 3D strand:",sum(c["id"] not in kept for c in TR["T"][0]),"of",len(TR["T"][0]))
    from gc_floor_runs import visruns
    V=np.load(OUT+"synth_vis.npz")
    for t in ("S0","S1","S2"):
        y=np.load(OUT+f"synth_{t}.npz"); tr=[r for q,v in zip(y["px"],V[t]) for r in visruns(q,v,y["mask"])]; table(f"synthetic {t}: trace vs truth",split(traces(t)[0],tr,[0]*len(tr),[False]*len(tr)),out)
    json.dump(out,open(OUT+"tail.json","w"),indent=1); np.savez_compressed(OUT+"tail_points.npz",**{f"{a}_{b}".replace(" ","_"):v for (a,b),v in X.items()})
