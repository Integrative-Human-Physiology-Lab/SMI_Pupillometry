"""Per-lash sideways motion with lid height (o1: px normal to the lash per 50 px of lid shift, beyond the smooth warp). usage: gc_slopes.py tagA tagB [tagC]
Repeatability between fits, smoothness along the lid, relation to image length; every correlation next to its permutation spread. Normal sign: left normal of the root->tip direction,
so horizontal motion dx = slope * n_x etc. is also given as a signed ALONG-LID value (positive = towards larger x)."""
from gc_metric import *
from itertools import combinations
rk=lambda a:np.argsort(np.argsort(a)).astype(float); sp=lambda a,b:float(np.corrcoef(rk(a),rk(b))[0,1])
tags=sys.argv[1:]; B={t:pickle.load(open(OUT+f"ba_{t}.pkl","rb")) for t in tags}; ids=sorted(set.intersection(*[set(map(int,b["trace_id"])) for b in B.values()])); px0=[next(v for v in B[tags[0]]["views"] if v["nm"]=="T")["px"][list(B[tags[0]]["trace_id"]).index(i)] for i in ids]
rec={}
for t in tags:
    b=B[t]; k={int(i):n for n,i in enumerate(b["trace_id"])}; P=next(v for v in b["views"] if v["nm"]=="T")["px"]; r=[]
    for i in ids:
        o=np.asarray(b["o1"][k[i]]); q=np.asarray(P[k[i]]); n=len(o); h=int(b["hidden_share"][k[i]]*n); s=np.linspace(0,1,n); T=tang(q,3); N_=np.stack([-T[:,1],T[:,0]],1); o_=o[h:]; s_=s[h:]; A=np.polyfit(s_,o_,1) if len(o_)>3 else [0,o_.mean()]; r.append([o_.mean(),np.polyval(A,s_[0]),np.polyval(A,1.),A[0]*(1-s_[0]),(o_*N_[h:,0]).mean(),(o_*N_[h:,1]).mean(),np.std(o_-np.polyval(A,s_))])
    rec[t]=np.array(r)
nm=["mean","root","tip","tip-root","dx","dy","non-linear rest"]; x=np.array([q[:,0].mean() for q in px0]); L=np.array([len(q)*2. for q in px0]); up=np.array([abs(q[-1,1]-q[0,1]) for q in px0]); rs=np.random.default_rng(0); out={}
print("strands in all fits",len(ids)); 
for t in tags: r=rec[t]; print(t,"per 50 px lid shift:",{n:f"mean {r[:,k].mean():+.2f} sd {r[:,k].std():.2f}" for k,n in enumerate(nm)})
for a,b in combinations(tags,2):
    for k in (0,1,2,3,4):
        u,v=rec[a][:,k],rec[b][:,k]; c=sp(u,v); null=[sp(u,rs.permutation(v)) for _ in range(500)]; out[f"{a}|{b}|{nm[k]}"]=c; print(f"repeat {a} vs {b} {nm[k]:9s} rank corr {c:+.2f} (permuted 95 %: {np.percentile(np.abs(null),95):.2f}) | regression slope {np.polyfit(u,v,1)[0]:+.2f} | sd of the difference {np.std(u-v):.2f}, of the values {np.std(np.r_[u,v]):.2f}")
m=np.mean([rec[t] for t in tags],0); o=np.argsort(x); 
for k in (4,0,3):
    g=m[:,k]
    for lo,hi in ((0,15),(15,30),(30,60),(60,120)):
        D=np.abs(x[:,None]-x[None]); i,j=np.where(np.triu((D>=lo)&(D<hi),1)); f=lambda g:np.corrcoef(g[i],g[j])[0,1]; null=[f(rs.permutation(g)) for _ in range(200)]; print(f"neighbours {lo:3d}-{hi:3d} px apart, {nm[k]:8s}: corr {f(g):+.2f} (permuted 95 %: {np.percentile(np.abs(null),95):.2f}) n {len(i)}")
for k,n in ((0,"|mean|"),(3,"|tip-root|"),(4,"|dx|")): print(n,"vs image length",f"{sp(np.abs(m[:,k]),L):+.2f}","vs vertical extent",f"{sp(np.abs(m[:,k]),up):+.2f}","(|r| > %.2f is beyond chance)"%(2/np.sqrt(len(ids))))
json.dump(dict(tags=tags,ids=ids,names=nm,per_fit={t:rec[t].round(3).tolist() for t in tags},repeat=out,x=x.round(1).tolist()),open(OUT+"slopes_"+"_".join(tags)+".json","w"))
