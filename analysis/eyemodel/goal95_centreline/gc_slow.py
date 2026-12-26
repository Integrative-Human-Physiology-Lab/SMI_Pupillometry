"""SLOW PASSAGES of the upper lid through the range between 42957 (phi 11.5) and 42960 (phi 15.1). Lid angle per frame closure/lid_phi.npy (about 15 px per degree, from 42955 -> 42966).
Only even 5-min blocks (g//9000 even), without 62560-63640 (C1), 63449-63530, 66520-66696. A passage: contiguous frames from <= LO to >= HI (or down) without leaving [LO-1.5, HI+1.5] in between."""
import numpy as np, json
LM="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/"; OUT=LM+"goal95/centreline/"; phi=np.load(LM+"closure/lid_phi.npy"); n=len(phi); g=np.arange(n); LO,HI=11.5,15.1; PX=14.6
ok=(g//9000%2==0)&~((g>=62560)&(g<=63640))&~((g>=66520)&(g<=66696))
print("allowed frames",ok.sum(),"| finite angle",(ok&np.isfinite(phi)).sum(),"| inside the range",(ok&(phi>LO)&(phi<HI)).sum())
R=[]; last=None                                                             # last = (frame, side) of the latest frame outside the open range
for i in range(n):
    if not ok[i] or not np.isfinite(phi[i]): last=None; continue
    s=-1 if phi[i]<=LO else 1 if phi[i]>=HI else 0
    if s==0: continue
    if last and last[1]!=s: a,b=last[0],i; p=phi[a:b+1]; R.append(dict(a=int(a),b=int(b),dir="up" if s>0 else "down",inside=int(b-a-1),max_step_px=round(float(np.abs(np.diff(p)).max()*PX),1),med_step_px=round(float(np.median(np.abs(np.diff(p)))*PX),1),phi=[round(float(v),1) for v in p]))
    last=(i,s)
print("crossings",len(R),"up",sum(r["dir"]=="up" for r in R)); c=np.array([r["inside"] for r in R]); print("frames inside: count >=1,2,3,4,6,8,12:",[(k,int((c>=k).sum())) for k in (1,2,3,4,6,8,12)])
S=sorted([r for r in R if r["inside"]>=4],key=lambda r:(r["max_step_px"]>=16,r["max_step_px"])); json.dump(S,open(OUT+"slow_passages.json","w"),indent=1)
for r in S[:40]: print(r["a"],r["b"],r["dir"],"inside",r["inside"],"max step",r["max_step_px"],"px |",r["phi"] if len(r["phi"])<26 else str(r["phi"][:12])+" ... "+str(r["phi"][-8:]))
