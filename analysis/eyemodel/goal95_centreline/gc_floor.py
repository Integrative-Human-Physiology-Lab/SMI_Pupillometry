"""Step 1e: measurement floor. Repeatability (independent stacks), same-identity refit, synthetic truth, planted truth, chance."""
from gc_metric import *; import warnings; warnings.filterwarnings("ignore")
O={}; have=lambda t: os.path.exists(OUT+f"trace_{t}.pkl")
A={t:traces(t) for t in ("T","H1","H2") if have(t)}
for t,(ok,al) in A.items(): n=sum(c["len"] for c in ok); print(t,"curves",len(al),"traceable",len(ok),"px",n,"huggers",sum(c["hug"] for c in al),"pairs flagged",sum(c["pair"]>=0 for c in ok),"clumps",sum(c["clump"] for c in ok),"fwhm med",round(float(np.median(np.concatenate([c["fwhm"] for c in ok]))),2))
for a,b in (("H1","T"),("H2","T"),("H2","H1")):
    if a in A and b in A:
        oth=[c["P"] for c in A[b][1]]; s=O[f"repeat {a} vs {b}"]=summary(score(A[a][0],oth)); show(f"REPEAT {a} vs {b}",s)
        Q=[summary(score(A[a][0],shifted(oth,dx))) for dx in (-120,-85,-55,-25,25,55,85,120)]; s=O[f"chance {a} vs {b}"]={k:(None if Q[0][k] is None else round(float(np.mean([q[k] for q in Q if q[k] is not None])),3)) for k in Q[0]}; show(f"  CHANCE (shifted {b})",s)
def visruns(q,v,m,lo=.10):
    """visible (own opacity >= lo), in-mask runs of a truth strand, >= 20 px"""
    P=resample(q); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; o=np.interp(np.linspace(0,d[-1],len(P)),d,v); k=np.round(P).astype(int); ok=(o>=lo)&(k[:,0]>=2)&(k[:,0]<m.shape[1]-2)&(k[:,1]>=2)&(k[:,1]<m.shape[0]-2); ok[ok]=m[k[ok,1],k[ok,0]]; out=[]; i=0; ok=cv2.morphologyEx(ok.astype(np.uint8)[None],cv2.MORPH_CLOSE,np.ones((1,9),np.uint8))[0]>0
    while i<len(P):
        if not ok[i]: i+=1; continue
        j=i
        while j<len(P) and ok[j]: j+=1
        if j-i>=20: out.append(P[i:j])
        i=j
    return out
V=np.load(OUT+"synth_vis.npz")
for t in ("S0","S1","S2","P0","P1"):
    if not have(t): continue
    z=np.load(OUT+f"synth_{t}.npz"); ok,al=traces(t); m=z["mask"]; tr=[r for q,v in zip(z["px"],V[t]) for r in visruns(q,v,m)]
    if t[0]=="S":
        s=O[f"synthetic {t}: trace vs truth"]=summary(score(ok,tr)); show(f"SYNTH {t} trace vs truth",s); Q=[summary(score(ok,shifted(tr,dx))) for dx in (-55,55,120)]; s=O[f"synthetic chance {t}"]={k:(None if Q[0][k] is None else round(float(np.mean([q[k] for q in Q if q[k] is not None])),3)) for k in Q[0]}; show("  CHANCE",s)
    base=[c["P"][c["con"]>=2] for c in A["T"][1]] if t[0]=="P" else []; TR=[]
    for i,P in enumerate(tr):
        o=np.concatenate(base+[x for j,x in enumerate(tr) if j!=i]); TR.append(dict(P=P,t=tang(P),len=len(P),con=None,med=0,id=i,pair=-1,clump=False,res=np.linalg.norm(P[:,None]-o[None],axis=2).min(1)>=8.))
    s=O[f"{t}: truth vs best trace"]=summary(score(TR,[c["P"] for c in al])); show(f"{t} TRUTH vs best trace (recall)",s)
json.dump(O,open(OUT+"floor.json","w"),indent=1)
