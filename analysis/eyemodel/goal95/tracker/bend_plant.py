"""Is the bend switch right? Planted lashes: lines of open frame 12, each kept whole and carried by the MEASURED curved lid line at its root (truth known), 30 % missing per frame, 1 px noise; optionally the lashes also swing with lid height (up to 50 deg by 8 mm, seen from the front: foreshortened, hanging down when shut). Share of planted lashes predicted within 5 px in blink frames, by the right number. python run.py tracker/bend_plant.py"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import core as C,rt,rt3,lash_strip as S,numpy as np
from parts import *
from concurrent.futures import ProcessPoolExecutor
def top(f,x):return np.interp(x,np.arange(787),np.asarray(S.K.TOP[f],float)[:787])
def plant(c,swing):
    F=rt.FF[c];L0=[(lambda p:p if p[0,1]<=p[-1,1] else p[::-1])(np.asarray(p,float)) for p in FINDER["strands"](F[11])];g=np.random.default_rng(c);h0=S.H[F[11]];tr={};out={}
    for f in F:
        tr[f]=[]
        for p in L0:
            r=p[0];q=p-r
            if swing:a=np.clip((S.H[f]-h0)/460,0,1);q=q*np.array([1,1+1.2*a])
            tr[f].append(q+r+[0,top(f,r[0])-top(F[11],r[0])])
        out[f]=[(k,t+g.normal(0,1,2)) for k,t in enumerate(tr[f]) if f==F[0] or g.random()>.3]
    return tr,out
def one(a):
    c,swing,b=a;F=rt.FF[c];tr,out=plant(c,swing);FINDER["plant"]=lambda f:[p for _,p in out[f]];T=C.run(c,finder="plant",bend=b);h0=np.median([S.H[f] for f in F[2:14]]);ok=n=0;af=an=0
    for t in T:
        ids=[out[f][k][0] for f,k in t.seen.items() if F.index(f)<=15]
        if len(ids)<3:continue
        k=max(set(ids),key=ids.count)
        for f in F[16:]:
            if f not in t.h or not 0<=tr[f][k][:,1].mean()<1080:continue
            e=np.hypot(*(rt.res(tr[f][k],rt.NP)-t.h[f]).T).mean()<5
            if S.H[f]-h0>60:n+=1;ok+=e
            elif F.index(f)>30:an+=1;af+=e
    return c,ok,n,af,an
if __name__=="__main__":
    cs=[c for c in sorted(rt.FF) if c!=13]
    with ProcessPoolExecutor(8) as ex:
        for sw in(0,1):
            for b in(None,"root","point"):
                R=np.array(list(ex.map(one,[(c,sw,b) for c in cs])),float);print("%-24s bend=%-6s in the blink %.2f | after it %.2f | clips %s"%("lashes also lengthen" if sw else "ride on the curve only",b,R[:,1].sum()/R[:,2].sum(),R[:,3].sum()/R[:,4].sum()," ".join("%.2f"%v for v in R[:,1]/np.maximum(R[:,2],1))),flush=True)
