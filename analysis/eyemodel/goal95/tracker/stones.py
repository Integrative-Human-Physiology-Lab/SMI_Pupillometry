"""stepping stones: lay ALL found lines of one frame on those of a frame of another blink, by lid height and height step. score = share of line points with a parallel line within 3 px (rt.lay search over slide, stretch, lean).
control: the first frame's lines mirrored left to right about the lid line, same search. excess = real - mirrored."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from parts import *
from concurrent.futures import ProcessPoolExecutor
def lines(f):return np.array([rt.res(np.asarray(q["pts"],float),NP) for q in S.C[f]])
def share(f,g,mirror):
    P=lines(f);Q=lines(g)
    if min(len(P),len(Q))<12:return np.nan
    if mirror:h=lambda x:np.polyval(rt.PL[f],x);x=786-P[...,0];P=np.stack([x,P[...,1]-h(P[...,0])+h(x)],-1)
    D=Q.reshape(-1,2);dd=(D,np.concatenate([rt.dirs(q) for q in Q]),np.repeat(np.arange(len(Q)),NP),cKDTree(D));M=max((rt.lay(P,dd,rt.mv(f,g,np.array([u,e,l])),np.ones(len(P)),(14,9,6,5)) for u in range(-60,61,15) for e in(-.2,0,.2) for l in(-.25,0,.25)),key=lambda r:r[1])[0]
    X=rt.ap(M,P);t=rt.dirs(X).reshape(-1,2);X=X.reshape(-1,2);d,i=dd[3].query(X);ok=(d<3)&(np.abs((dd[1][i]*t).sum(1))>.92);inn=(X[:,0]>0)&(X[:,0]<787)&(X[:,1]>0)&(X[:,1]<1080);return ok[inn].mean() if inn.sum()>60 else np.nan
def job(a):b,s,f,g=a;return b,s,share(f,g,False),share(f,g,True)
if __name__=="__main__":
    B=[(c,f,S.H[f]) for c in rt.FF for f in rt.FF[c]];rng=np.random.default_rng(5);J=[];hb=[(150,320),(320,420),(420,540),(540,680),(680,900)];st=[(0,12),(20,35),(45,70),(90,130)]
    for b,(lo,hi) in enumerate(hb):
        A=[x for x in B if lo<=x[2]<hi]
        for s,(p,q) in enumerate(st):
            L=[(x[1],y[1]) for x in A for y in B if x[0]!=y[0] and p<=y[2]-x[2]<q]
            for k in rng.permutation(len(L))[:60]:J.append((b,s,*L[k]))
    print("pairs",len(J),"| frames per height",[sum(lo<=x[2]<hi for x in B) for lo,hi in hb],flush=True)
    with ProcessPoolExecutor(8) as ex:R=np.array(list(ex.map(job,J,chunksize=4)))
    print("lid height px | step 0-12, 20-35, 45-70, 90-130 px lower:  real/mirrored (excess, share of pairs real wins)")
    for b,(lo,hi) in enumerate(hb):
        o=[]
        for s in range(4):
            r=R[(R[:,0]==b)&(R[:,1]==s)&np.isfinite(R[:,2:]).all(1)];o.append("%.2f/%.2f (%+.2f, %.2f) n%d"%(r[:,2].mean(),r[:,3].mean(),(r[:,2]-r[:,3]).mean(),(r[:,2]>r[:,3]).mean(),len(r)) if len(r)>4 else "-")
        print("%d-%d | "%(lo,hi)+" | ".join(o))
    np.save(S.K.G95+"tracker/stones.npy",R);print("STONESDONE")
