"""Are the synthetic crossings harder / less realistic than the real ones? Same site finder, same selection as gc_crossings.py (largest effect, 5 per strip) on real T and synthetic S0-S2.
(1) site properties real vs synthetic; (2) accuracy of the PRESENT linker and of the top score on synthetic truth: all sites, selected sites, and only sites where the right answer contains
a join (the reviewer's definite answers never were 'don't join', so that is the like-for-like condition). No review label is read."""
from gc_kbest import *
from gc_gain import dress
def analyse(tag):
    f=pickle.load(open(OUT+f"trace_{tag}.pkl","rb")); lam=np.max([ST.ridge(f["I"],s)["lam"] for s in (1.5,2.2,3.)],0); al=traces(tag)[1]; keep=[c for c in al if not(tag=="T" and (c["hug"] or c["alpha"]<.15)) and c["med"]>=2 and c["len"]>=14]; cs=[c["P"] for c in keep]; ps=pieces(cs); ed,X=edges(ps,cs,lam,f["mask"]); own={tuple(p):(i,k) for i,c in enumerate(cs) for k,p in enumerate(c)}; o=[own[tuple(p[0])] for p in ps]; cur={(2*i+1,2*(i+1)) for i in range(len(ps)-1) if o[i][0]==o[i+1][0]}; con=[]
    for i,p in enumerate(ps): k=o[i][1]; con.append(np.median(keep[o[i][0]]["con"][k:k+len(p)]))
    ed.update({p:0. for p in cur-set(ed)}); S=sites(ed); T=None
    if tag[0]=="S": z=np.load(OUT+f"synth_{tag}.npz"); T=truth(ps,[resample(q.astype(float)) for q in z["px"]])
    out=[]
    for d,L in S:
        if len(L)<2: continue
        ends={e for p in d for e in p}; pc=sorted({e//2 for e in ends}); r={i:k for k,i in enumerate(pc)}; bl=lambda P:build([ps[i] for i in pc],{(2*r[a//2]+a%2,2*r[b//2]+b%2) for a,b in P}); now=frozenset(p for p in cur if p in d); cand=[now,frozenset()]+[P for s,P in L[:8]]; F=[bl(P) for P in set(cand)]; cst=lambda A,B:sum(min((seg_dist(a,b)[0] for b in B),key=lambda d:d.mean()).sum() for a in A)
        q=dict(tag=tag,x=np.mean([X[e][0] for e in ends]),n=len(L),eff=max([cst(a,b) for a in F for b in F if a is not b] or [0]),gap=float(np.median([np.linalg.norm(X[a]-X[b]) for a,b in d])),plen=float(np.median([len(ps[i]) for i in pc])),con=float(np.median([con[i] for i in pc])),conmin=float(min(con[i] for i in pc)),margin=L[0][0]-L[1][0],joined=len(now)>0,near=float(np.sort(cKDTree(np.concatenate(cs)[::4]).query(np.mean([X[e] for e in ends],0),k=30)[0])[-1]))
        if T is not None:
            lab,R,_=T; kn={e for e in ends if lab[e//2]>=0}; want={p for p in R if p[0] in ends or p[1] in ends}; j=lambda P:{p for p in P if p[0] in kn or p[1] in kn}==want; q.update(ok=len(kn)==len(ends),want=len(want),reach=want<=set(d),cur=j(now),top=j(L[0][1]),rnd=float(np.mean([j(P) for s,P in L])))
        out.append(q)
    b=np.clip(((np.array([q["x"] for q in out])-min(q["x"] for q in out))/(np.ptp([q["x"] for q in out])+1e-6)*8).astype(int),0,7)
    for k in range(8):
        for i in sorted([i for i in range(len(out)) if b[i]==k],key=lambda i:-out[i]["eff"])[:5]: out[i]["sel"]=True
    return out
A={t:analyse(t) for t in ("T","S0","S1","S2")}; syn=A["S0"]+A["S1"]+A["S2"]
for nm,g in (("ALL sites",lambda q:True),("SELECTED sites",lambda q:q.get("sel"))):
    print(nm)
    for t,L in (("real T",A["T"]),("synthetic",syn)): L=[q for q in L if g(q)]; print(f"  {t:10s} n {len(L):3d} | two options {100*np.mean([q['n']==2 for q in L]):.0f} % | present linker joins {100*np.mean([q['joined'] for q in L]):.0f} % | median [p10 p90]: "+"  ".join(f"{k} {np.median([q[v] for q in L]):.1f} [{np.percentile([q[v] for q in L],10):.1f} {np.percentile([q[v] for q in L],90):.1f}]" for k,v in (("gap px","gap"),("piece px","plen"),("contrast","con"),("weakest","conmin"),("crowding px","near"),("effect","eff"))))
def acc(nm,L):
    if L: n=len(L); print(f"  {nm:58s} n {n:3d} | present linker {100*np.mean([q['cur'] for q in L]):3.0f} % | top score {100*np.mean([q['top'] for q in L]):3.0f} % | random {100*np.mean([q['rnd'] for q in L]):3.0f} %")
print("ACCURACY on synthetic truth (sites where every piece has a known lash)")
K=[q for q in syn if q["ok"]]
for nm,g in (("all",lambda q:1),("selected",lambda q:q.get("sel")),("a join is right",lambda q:q["want"]>0 and q["reach"]),("selected, a join is right",lambda q:q.get("sel") and q["want"]>0 and q["reach"]),("selected, a join is right, two options",lambda q:q.get("sel") and q["want"]>0 and q["reach"] and q["n"]==2),("selected, a join is right, > two options",lambda q:q.get("sel") and q["want"]>0 and q["reach"] and q["n"]>2),("no join is right",lambda q:q["want"]==0),("weakest piece >= 10 grey, a join is right",lambda q:q["conmin"]>=10 and q["want"]>0 and q["reach"])): acc(nm,[q for q in K if g(q)])
print("share of synthetic sites where NO join is right:",f"{100*np.mean([q['want']==0 for q in K]):.0f} %")
json.dump(A,open(OUT+"sites_real_vs_synth.json","w"),default=lambda o:o.item() if hasattr(o,"item") else str(o))
