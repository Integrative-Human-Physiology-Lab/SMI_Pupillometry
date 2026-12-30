"""one exam for every combination of parts. A hidden 30 % of the found lines, slow frames after the blink. B lashes seen on both sides of the blink: picture strip like itself or like its neighbour (never used by the tracker). C known lashes hidden 5/10/20 frames, clip 4 (reference = rt3 tracks)."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import core as C,rt,rt2,rt3,lash_strip as S,homecheck_fn as HF,numpy as np,pickle
from concurrent.futures import ProcessPoolExecutor
R3=rt3.run;NEW=len(rt.FF)>5
ONLY=os.environ.get("EXAM_ONLY");SET={"lid + map (rt4)":{},"step by step (rt3)":dict(rt3=True),"no height memory":dict(memory=False),"guessed uncertainties":dict(creep=.05,line=2.2,pose=6.,blink=0.),"+ lid height shift":dict(place="height"),"+ neighbours":dict(neigh=True),"+ both ways vote":dict(vote=True),"+ height + vote":dict(place="height",vote=True),"all":dict(place="height",neigh=True,vote=True)}
SET={n:k for n,k in SET.items() if not ONLY or n in ONLY.split("|")};rt3.VAR={n:dict(core=k) for n,k in SET.items()};rt3.run=lambda c,drop={},core=None,**k:R3(c,drop,**k) if core is None else (C.run(c,drop,**core),[0])
K_OUT=S.K.G95+"tracker/"
def go(c,drop={},rt3=False,**k):return R3(c,drop)[0] if rt3 else C.run(c,drop,**k)
def ab(a):
    n,c=a;k=SET[n];TT=go(c,**k);v=HF.pic(c,TT) if c!=3 or NEW else [];dr={f:{i for i,h in enumerate(rt.hid[f]) if h} for f in rt.FF[c]};T2=go(c,dr,**k);cov=[];F=rt.FF[c]
    for i,f in enumerate(F):
        P=[t.h[f] for t in T2 if f in t.h and sum(g!=f for g in t.seen)>=3]
        if (c!=3 or NEW) and i>rt.LOW[c]+4 and abs(S.H[f]-S.H[F[i-1]])<=C.FAST and rt.hid[f].any() and len(P)>=5:cov.append((rt.hidden(f,P),np.mean([rt.hidden(f,P,s) for s in rt.SH]),len(P)))
    return n,c,len(TT),v,cov,[dict(id=t.id,h=t.h,seen=t.seen,maybe={},back=t.back) for t in TT]
if __name__=="__main__":
    with ProcessPoolExecutor(8) as ex:
        X=list(ex.map(ab,[(n,c) for n in SET for c in sorted(rt.FF)]));Y=[] if os.path.exists("../centreline/mark5/low.json") or os.path.exists("low.json") else sum(ex.map(rt3.job,[(3,g,s) for g in(5,10,20) for s in range(8,72,4)]),[])
    for n in SET:
        x=[q for q in X if q[0]==n];v=np.array(sum([q[3] for q in x],[])).reshape(-1,2);per=[np.mean([a[0] for a in q[4]]) for q in x if q[4]];cv=np.concatenate([q[4] for q in x if q[4]]);w=v[:,0]>v[:,1]
        print("%-20s A hidden after blink %.2f (sideways %.2f, %.0f lashes; clips %s) | B itself wins %.2f of %d, picture %.2f vs %.2f | lashes %s | C "%(n,*cv.mean(0)," ".join("%.2f"%p for p in per),w.mean(),len(v),*v.mean(0),[q[2] for q in x])+" ".join("%d: right %.2f wrong %.2f"%(g,np.mean([y[3]=="right" for y in Y if y[0]==n and y[1]==g]),np.mean([y[3]=="wrong old number" for y in Y if y[0]==n and y[1]==g])) for g in(5,10,20)))
    for n1 in list(SET)[1:]:            # each against the first, blink by blink
        n0=list(SET)[0];g=lambda n,i:{q[1]:q for q in X if q[0]==n};a,b=g(n0,0),g(n1,0);fa=lambda q:np.mean([z[0] for z in q[4]]) if q[4] else np.nan;fb=lambda q:np.mean([z[0]>z[1] for z in q[3]]) if q[3] else np.nan
        for nm,h in(("A",fa),("B",fb)):d=np.array([h(b[c])-h(a[c]) for c in a]);d=d[np.isfinite(d)];r=np.random.default_rng(0);pm=np.abs((d*r.choice([-1,1],(20000,len(d)))).mean(1));print("%s: %s minus %s, mean per blink %+.3f, better in %d, worse in %d of %d, sign-flip p %.3f"%(nm,n1,n0,d.mean(),(d>0).sum(),(d<0).sum(),len(d),(pm>=abs(d.mean())-1e-12).mean()))
    pickle.dump({(q[0],q[1]):q[5] for q in X},open(K_OUT+"exam.pkl","wb"));print("EXAMDONE")
