"""how often does the numbering rule of PREREG_high.json give a number by accident? Same rule, carried lines moved 8-20 px sideways first (8 directions x 3 distances); and per line: which high lines it takes then"""
from gc_highroute import *
import gc_highroute as RO
Z=pickle.load(open(OUT+"high_lines.pkl","rb")); K=Z["K"]
def beside(P,Q): dd,_=seg_dist(P,Q); e=np.minimum(np.linalg.norm(P-Q[0],axis=1),np.linalg.norm(P-Q[-1],axis=1)); k=(dd<e-1e-6)|(dd<2); return (float(np.median(dd[k])),float(k.mean())) if k.sum()>=8 else (99.,0.)
def rule(P,s):
    w=[]
    for A in rt.values():
        c=sorted((a,k) for k,x in K.items() for a,o in [beside(ap(A,P)+s,x["P"])] if o>=.5)
        if c and c[0][0]<=4 and (len(c)<2 or c[0][0]<.5*c[1][0]): w.append(c[0][1])
    b=max(set(w),key=w.count) if w else None; return b if b is not None and w.count(b)>=3 else None
band=[n for n,P in L.items() if np.mean([cv2.pointPolygonTest(BAND.astype(np.float32),tuple(map(float,p)),True)>-15 for p in P])>.7]; real={n:rule(L[n],0) for n in band}; ok={n:b for n,b in real.items() if b is not None}; S=[np.array([np.cos(a),np.sin(a)])*r for r in (8,14,20) for a in np.arange(8)*np.pi/4]; ch=np.array([[rule(L[n],s) is not None for s in S] for n in band]); print("low lines in the band",len(band),"numbered",ok); print(f"rate real {len(ok)/len(band):.2f}  moved 8/14/20 px {ch[:,:8].mean():.2f} {ch[:,8:16].mean():.2f} {ch[:,16:].mean():.2f}")
for n in ok: print("low",n,"length",len(L[n]),"accident rate of this line",ch[band.index(n)].mean().round(2))
