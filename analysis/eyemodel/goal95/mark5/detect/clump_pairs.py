# which K / T lashes does the merge rule join, over all clip 2 frames; three link measures
import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,clumps as C
H=json.load(open("detect/hairs.json"));N="ABCDEF";R={}
def meas(p,q):
    D=np.hypot(p[:,None,0]-q[None,:,0],p[:,None,1]-q[None,:,1]);s=lambda a,b:(D.min(1)<7).mean() if a else (D.min(0)<7).mean();ov=max(s(1,0),s(0,1));m=np.nonzero(D.min(1)<7)[0];k=m[0]/len(p) if len(m) else 1.;m=np.nonzero(D.min(0)<7)[0];k=min(k,m[0]/len(q)) if len(m) else 1.;return float(C.linked(p,q)),ov,1-k,-float(np.hypot(*(p[0]-q[0])))
for f in map(int,H):
    B=C.best(f);k={}
    for h in N:
        p=np.array(H[str(f)][h][0])[:,:2]-[900,0]
        if not B:continue
        s=[np.median(np.hypot(o["q"][:,None,0]-p[None,:,0],o["q"][:,None,1]-p[None,:,1]).min(0)) for o in B];i=int(np.argmin(s))
        if s[i]<7:k[h]=i
    for a in k:
        for b in k:
            if a<b:R.setdefault(a+b,[]).append((1,1,1,0) if k[a]==k[b] else meas(B[k[a]]["q"],B[k[b]]["q"]))
print("pair  frames  joined  shared length  merges early  root distance")
for p in sorted(R):v=np.array(R[p]);print(p,"same " if (p[0] in "ABC")==(p[1] in "ABC") else "cross",len(v),v.mean(0).round(2).tolist())
for j,n in enumerate(("joined","shared length","merges early","roots close")):
    s=[np.mean([v[j] for v in R[p]]) for p in R if (p[0] in "ABC")==(p[1] in "ABC")];c=[np.mean([v[j] for v in R[p]]) for p in R if (p[0] in "ABC")!=(p[1] in "ABC")];print("%-14s pooled over the clip: a same-clump pair scores higher than a cross pair in %.0f %% of comparisons"%(n,100*np.mean([(x>y)+.5*(x==y) for x in s for y in c])))
