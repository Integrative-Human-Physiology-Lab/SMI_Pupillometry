"""Eye open, before the blink: why is a hidden line not covered by a tracked lash? For each hidden line: how steady is it (share of the 5 frames before and after in which the finder draws a line at the same place on the lid, still eye), and how far is the nearest tracked lash. python run.py tracker/open_miss.py"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import core as C,rt,rt3,lash_strip as S,numpy as np
from parts import *
from concurrent.futures import ProcessPoolExecutor
def fit(p,Q):   # nearest parallel line: median distance of p's points to it
    b=99.
    for q in Q:
        d,i=cKDTree(q).query(p);v=np.abs((rt.dirs(q)[i]*rt.dirs(p)).sum(1));b=min(b,np.median(d)+(30 if np.median(v)<.9 else 0))
    return b
def one(c):
    F=rt.FF[c];h0=np.median([S.H[f] for f in F[2:14]]);dr={f:{i for i,h in enumerate(rt.hid[f]) if h} for f in F};T=C.run(c,dr);o=[]
    D={f:[rt.res(np.asarray(q["pts"],float),40) for q in S.C[f]] for f in F}
    for i in range(6,19):
        f=F[i]
        if abs(S.H[f]-h0)>20:continue
        P=[rt.res(t.h[f],40) for t in T if f in t.h and sum(g!=f for g in t.seen)>=3]
        for k in dr[f]:
            p=D[f][k];st=[]
            for j in range(i-5,min(i+6,len(F))):
                if j==i or j<0 or abs(S.H[F[j]]-h0)>20:continue
                g=F[j];dy=np.asarray(S.K.TOP[g],float)[393]-np.asarray(S.K.TOP[f],float)[393];st.append(fit(p+[0,dy],D[g])<3)
            top=np.interp(p[:,0],np.arange(787),np.asarray(S.K.TOP[f],float)[:787]);o.append((c+1,np.mean(st),fit(p,P),np.hypot(*np.diff(p,axis=0).T).sum(),(p[:,1]-top).min(),p[:,0].mean()))
    return o
if __name__=="__main__":
    with ProcessPoolExecutor(8) as ex:R=np.array(sum(ex.map(one,sorted(rt.FF)),[]),float)
    s,d,l,b=R[:,1],R[:,2],R[:,3],R[:,4];print(len(R),"hidden lines | tracked lash within 3 px: %.2f, within 6 px: %.2f"%((d<3).mean(),(d<6).mean()))
    print("how steady the FINDER draws the line -> share of all | tracked within 3 px | 3-6 px | nothing near | median length px")
    for lo,hi in((0,.2),(.2,.5),(.5,.8),(.8,1.01)):k=(s>=lo)&(s<hi);print("  in %3d-%3d %% of neighbour frames: %.2f | %.2f | %.2f | %.2f | %.0f"%(lo*100,min(hi,1)*100,k.mean(),(d[k]<3).mean(),((d[k]>=3)&(d[k]<6)).mean(),(d[k]>=6).mean(),np.median(l[k])))
    m=d>=3;print("of the misses: flickering lines (<50 %%): %.2f | steady but 3-6 px off: %.2f | steady, nothing near: %.2f"%((m&(s<.5)).sum()/m.sum(),(m&(s>=.5)&(d<6)).sum()/m.sum(),(m&(s>=.5)&(d>=6)).sum()/m.sum()))
    print("per clip, steady lines tracked:"," ".join("%d:%.2f"%(c,(d[(R[:,0]==c)&(s>=.5)]<3).mean()) for c in np.unique(R[:,0])))
    np.save(os.environ["LASH_DATA"]+"/tracker/open_miss.npy",R)
