"""Localisation with FIXED identity: (a) synthetic S0-S2: start = truth + a smooth random offset (sd 1.2 px), refit, error vs truth; (b) T's curves refitted on
H1 / H2 (and T itself): repeatability without topology differences. Scans the bending weight / width freedom / field knots; settings chosen on (a) ONLY."""
from gc_metric import *; import mc2_gpu; mc2_gpu.acquire("goal95 local")
import torch, gc_ribbon as RB, itertools; from gc_trace import load
dev="cuda"
def refit(I,mask,cs,**k):
    y1=int(np.where(mask.any(1))[0].max())+12; return RB.fit(torch.as_tensor(I[:y1],device=dev,dtype=torch.float32),torch.as_tensor(mask[:y1],device=dev,dtype=torch.float32),cs,its=500,**k)
def perp(Pf,Pr):                                          # refitted curve vs reference polyline, perpendicular, interior points
    return seg_dist(Pf,Pr)[0]
def spacing(cs,i,k=None):
    o=np.concatenate([c for j,c in enumerate(cs) if j!=i]); return np.linalg.norm(cs[i][:,None]-o[None],axis=2).min(1)
V=np.load(OUT+"synth_vis.npz"); SY={}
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
def perturb(P,rng,sd=1.2):
    n=np.stack([-tang(P)[:,1],tang(P)[:,0]],1); g=np.arange(0,len(P)+25,25); return resample(P+n*(sd*np.interp(np.arange(len(P)),g,rng.normal(size=len(g))))[:,None])
T=traces("T")[1]; TT=[c["P"] for c in T if c["ok"] or c["med"]>=2]
for t in ("S0","S1","P0","P1"):
    rng=np.random.default_rng(5); z=np.load(OUT+f"synth_{t}.npz"); m=z["mask"]; cs=[r for q,v in zip(z["px"],V[t]) for r in visruns(q,v,m)]; ini=[perturb(P,rng) for P in cs]
    if t[0]=="P": sp=[spacing([c]+TT+[d for d in cs if d is not c],0) for c in cs]; ini=ini+TT
    else: sp=[spacing(cs,i) for i in range(len(cs))]
    SY[t]=(z["I"],m,cs,ini,sp); print(t,"truth curves",len(cs))
def rep(nm,f,ref,sp):
    D=[];G=[]
    for P,c,r in zip(f["P"][:len(ref)],f["con"],ref): D.append(perp(P,r)); G.append((c,))
    d=np.concatenate(D); c=np.concatenate([g[0] for g in G]); s=np.concatenate([np.interp(np.linspace(0,1,len(P)),np.linspace(0,1,len(q)),q) for P,q in zip(f["P"][:len(ref)],sp)]); r=(c>=4)&(s>=8); f3=lambda x:round(float(x),3); a=c>=4
    B={f"{lo}-{hi}":f3(d[a&(s>=lo)&(s<hi)].mean()) for lo,hi in ((0,2),(2,4),(4,6),(6,8),(8,12),(12,99))}; C={f"c{lo}-{hi}":f3(d[(s>=8)&(c>=lo)&(c<hi)].mean()) for lo,hi in ((0,2),(2,4),(4,8),(8,16),(16,99))}
    print(f"{nm:44s} all(c>=4) {d[a].mean():.3f} med {np.median(d[a]):.3f} | resolvable({r.mean():.2f}) {d[r].mean():.3f} med {np.median(d[r]):.3f} p90 {np.percentile(d[r],90):.3f} | by spacing {B} | by contrast {C}",flush=True); return dict(all=f3(d[a].mean()),med=f3(np.median(d[a])),res=f3(d[r].mean()),res_med=f3(np.median(d[r])),res_p90=f3(np.percentile(d[r],90)),share=f3(r.mean()),spacing=B,contrast=C)
if __name__=="__main__":
    O={}; grid=[dict(bend=b,KB=k) for b in (25.,100.,400.) for k in (28,)]+[dict(bend=100.,KB=20),dict(bend=100.,KB=45)]
    spT=[spacing(TT,i) for i in range(len(TT))]
    for g in grid:
        for t in ("S0","S1","P0","P1"): I,m,cs,ini,sp=SY[t]; O[f"{g} {t}"]=rep(f"{g} SYNTH {t} (start err {np.mean(np.concatenate([perp(a,b) for a,b in zip(ini,cs)])):.2f})",refit(I,m,ini,**g),cs,sp)
        fs={k:refit(*load(k),TT,**g) for k in ("T","H1","H2")}
        for a,b in (("H1","T"),("H2","T"),("H2","H1")): O[f"{g} {a}-{b}"]=rep(f"{g} REAL {a} vs {b}",fs[a],fs[b]["P"],spT)
        json.dump(O,open(OUT+"local.json","w"),indent=1); mc2_gpu.between()
