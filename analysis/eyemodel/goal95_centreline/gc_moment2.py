"""Follow-up: the 5 long runs all lie in ONE settled stretch (49442-49919). Same measures ACROSS stretches (post hoc, after seeing groups.npz): early 48403 48452, middle 48857 48905 49027, late = the 5 runs.
Early / middle runs are the 11-13 frame C stacks (late halves have 12), so frame counts still match."""
from gc_moment import *
E=dict(early=[48403,48452],before=[48544,48612],middle=[48857,48905,49027]); tc={g:traces(f"C{g}") for v in E.values() for g in v}; cc=lambda t:[c["P"] for c in t[1] if not c["hug"]]
def row(nm,pairs):
    X=[]
    for a,b in pairs: s=summary(score(a[0],cc(b))); O=offs(a[0],cc(b)); X.append([s["err_all_median"],s["COV3"],rv0(O[:,4]),rv0(smooth_cv(O)),len(O)])
    X=np.array(X); print(f"  {nm:34s} pairs {len(X):2d} | median {X[:,0].mean():.2f} cover {100*X[:,1].mean():.0f} % | position sd {np.sqrt(X[:,2].mean()):.2f}, after smooth field from other curves {np.sqrt(X[:,3].mean()):.2f}",flush=True); return X.tolist()
late=[TR[f"Cr{g}a"] for g in RUNS]; o={}
o["same"]=row("same run, half vs half",[(TR[f"Cr{g}a"],TR[f"Cr{g}b"]) for g in RUNS]); o["late"]=row("late vs late (one stretch)",[(a,b) for a in late for b in late if a is not b])
for k,v in E.items(): o[k]=row(f"late vs {k}",[(a,tc[g]) for a in late for g in v])
o["early-middle"]=row("early vs middle",[(tc[a],tc[b]) for a in E["early"] for b in E["middle"]])
z=np.load(OUT+"strands3d_T_ph.npz"); S0=[(resample(q[max(int(round(h*len(q))),0):].astype(float)),bool(r)) for q,h,r in zip(z["px"],z["hidden_share"],z["rooted"])]; S0=[s for s in S0 if len(s[0])>=12]; adj={g:adjust(S0,cur(f"Cr{g}a")) for g in RUNS}; ad2={g:adjust(S0,cc(t)) for g,t in tc.items()}
print("ADJUSTED PER MOMENT, scored on half b of the 5 late runs"); base=None
for k,f in [("none",lambda g:[0*adj[g]]),("own half a",lambda g:[adj[g]]),("another late run",lambda g:[adj[h] for h in RUNS if h!=g])]+[(f"run of the {n} stretch",lambda g,v=v:[ad2[x] for x in v]) for n,v in E.items()]:
    A=[]; 
    for g in RUNS: I=np.load(OUT+f"stack_Cr{g}b.npz")["mean"].astype(np.float32); q=[(summary(score(TR[f"Cr{g}b"][0],move(S0,p))),dark(I,move(S0,p)).mean()) for p in f(g)]; A.append([np.mean([x[0][m] for x in q]) for m in KEY]+[np.mean([x[1] for x in q])])
    A=np.array(A); base=A if base is None else base; m=A.mean(0); o["arm "+k]=A.tolist(); print(f"  {k:28s} mean {m[0]:.2f} median {m[1]:.2f} cover {100*m[2]:.0f} % | resolvable mean {m[3]:.2f} median {m[4]:.2f} | darkness {m[6]:.2f} | median better than none in {int((A[:,1]<base[:,1]).sum())}/5",flush=True)
L=np.array([adj[g][:,0] for g in RUNS]); print("p1 correlation, late vs",{k:round(float(np.mean([np.corrcoef(a,ad2[g][:,0])[0,1] for a in L for g in v])),2) for k,v in E.items()},"late vs late",round(float(np.mean(np.corrcoef(L)[np.triu_indices(5,1)])),2)); json.dump(o,open(OUT+"moment2.json","w"),default=float)
