"""Pixel averages of the clip stacks in two DISJOINT halves (runs alternate, so both span the clip): CA<k> / CB<k> = first k runs of each half in order of |lid shift| -> trace noise against number of runs. CPU."""
from gc_common import *
L=sorted(json.load(open(OUT+"cstack.json")),key=lambda r:abs(r["shift"][1])); H=dict(A=L[0::2],B=L[1::2]); T=np.load(OUT+"stack_T.npz")["mean"]
for h,R in H.items():
    for k in (2,4,8,len(R)):
        Z=[np.load(OUT+f"stack_C{r['g0']}.npz") for r in R[:k]]; w=np.array([np.where(z["n"]>=3,z["n"],0) for z in Z],np.float32); s=np.array([z["mean"] for z in Z]); low=lambda a:cv2.GaussianBlur(a,(0,0),25); s=np.array([a-low(a)+low(T) for a in s]); n=w.sum(0); m=np.where(n>0,(s*w).sum(0)/np.maximum(n,1),T); nm=f"C{h}{k if k<len(R) else 'all'}"; np.savez_compressed(OUT+f"stack_{nm}.npz",mean=m.astype(np.float32),n=n,frames=[]); print(nm,len(Z),"runs, frames",int(np.median(n)),"max |lid shift|",round(max(abs(r["shift"][1]) for r in R[:k]),1))
