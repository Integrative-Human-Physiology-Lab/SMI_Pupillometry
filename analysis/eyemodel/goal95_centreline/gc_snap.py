"""Chance level WITH the same snap: T's curves shifted along the lid by dx, re-optimised by the same ribbon fit on H1, then scored against H1's own traces."""
from gc_metric import *; import mc2_gpu; mc2_gpu.acquire("goal95 snap")
import torch, gc_ribbon as RB; from gc_trace import load
I,m=load("H1"); y1=int(np.where(m.any(1))[0].max())+12; It,M=[torch.as_tensor(a[:y1],device="cuda",dtype=torch.float32) for a in (I,m)]; ok,_=traces("H1"); T=[c["P"] for c in traces("T")[1]]; O={}
for dx in (0,-85,-55,55,85):
    cs=[resample(q[(q[:,0]>1)&(q[:,0]<DA.W-2)&(q[:,1]>1)&(q[:,1]<y1-2)]) for q in shifted(T,dx) if ((q[:,0]>1)&(q[:,0]<DA.W-2)&(q[:,1]>1)&(q[:,1]<y1-2)).sum()>12]
    f=RB.fit(It,M,cs,its=500); O[dx]=summary(score(ok,f["P"])); show(f"snapped, shift {dx}",O[dx])
q=[O[d] for d in O if d]; O["mean_shifted"]={k:round(float(np.mean([a[k] for a in q])),3) for k in q[0]}; show("SNAPPED CHANCE mean",O["mean_shifted"]); json.dump(O,open(OUT+"snap_chance.json","w"),indent=1)
