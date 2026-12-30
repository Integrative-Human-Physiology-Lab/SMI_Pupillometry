"""lash inventory over many blinks (ideas 177, 188): one lash = one number in the whole recording. every blink clip gives a map of its lashes (tracker core, base version); maps are laid on each other where the lid stands at the same height, one-to-one, only clear pairs.
checks: LOOPS a->b->c against a->c (nothing drawn by hand), the same with every map pushed 15 px sideways after laying (chance), and the picture strip (not used for linking) itself against neighbour."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import core as C,rt,rt2,rt3,lash_strip as S,numpy as np,pickle,itertools
from scipy.optimize import linear_sum_assignment as LSA
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
NP=rt.NP;OUT=S.K.G95+"tracker/"
def clip(c):return c,[dict(id=t.id,h=t.h,seen=t.seen) for t in C.run(c) if len(t.seen)>=8]
def slow(c):F=rt.FF[c];return [f for i,f in enumerate(F) if i and abs(S.H[f]-S.H[F[i-1]])<8 and S.H[f]<S.H[F[0]]+60]
def near(t,f,F):return min(abs(F.index(f)-F.index(g)) for g in t["seen"])<=2
def link(a):
    ca,cb,TA,TB,push=a;FA,FB=rt.FF[ca],rt.FF[cb];P=sorted((abs(S.H[x]-S.H[y]),x,y) for x in slow(ca)[::2] for y in slow(cb)[::2])
    if not P:return ca,cb,push,[],0,None
    best=None
    for _,fa,fb in P[:3]:
        A=[t for t in TA if fa in t["h"] and near(t,fa,FA)];B=[t for t in TB if fb in t["h"] and near(t,fb,FB)]
        if min(len(A),len(B))<8:continue
        X=np.array([t["h"][fa] for t in A]);Y=[t["h"][fb] for t in B];D=np.concatenate(Y);dd=(D,np.concatenate([rt.dirs(q) for q in Y]),np.repeat(np.arange(len(Y)),NP),cKDTree(D))
        (M,s),q=max(((rt.lay(X,dd,rt.mv(fa,fb,np.array([u,e,l])),np.ones(len(X)),(14,9,6,5)),(u,e,l)) for u in range(-60,61,10) for e in(-.15,0,.15) for l in(-.2,0,.2)),key=lambda r:r[0][1])
        if best is None or s>best[0]:best=(s,M,A,B,fa,fb)
    if best is None:return ca,cb,push,[],0,None
    s,M,A,B,fa,fb=best;Z=rt.ap(M,np.array([t["h"][fa] for t in A]))+np.array([push,0.]);W=np.full((len(A),len(B)),50.)
    for i,p in enumerate(Z):
        for j,t in enumerate(B):
            q=t["h"][fb]
            if np.hypot(*(p.mean(0)-q.mean(0)))<80:e,th,g=rt3.pair(p,q);W[i,j]=min(50,(e/4)**2+(th/.12)**2+(g/20)**2)
    r,k=LSA(W);L=[]
    for i,j in zip(r,k):
        o=min(np.delete(W[i],j).min(),np.delete(W[:,j],i).min())
        if W[i,j]<6 and o-W[i,j]>3:L.append((A[i]["id"],B[j]["id"],float(W[i,j])))
    return ca,cb,push,L,s,(fa,fb)
if __name__=="__main__":
    cs=sorted(rt.FF)
    with ProcessPoolExecutor(8) as ex:
        TT=dict(ex.map(clip,cs));R=list(ex.map(link,[(a,b,TT[a],TT[b],p) for p in(0,15.) for a,b in itertools.permutations(cs,2) if a<b],chunksize=2))
    for p in(0,15.):
        N={(a,b):{x:y for x,y,_ in L} for a,b,q,L,s,_ in R if q==p};ok=n=0;kb={}
        for a,b,c in itertools.combinations(cs,3):
            for x,y in N[a,b].items():
                if y in N[b,c] and x in N[a,c]:n+=1;ok+=N[b,c][y]==N[a,c][x]
        print("maps pushed %2.0f px: links per pair of blinks %.0f of ~%.0f lashes | loops that close %.2f (%d)"%(p,np.mean([len(v) for v in N.values()]),np.mean([len(t) for t in TT.values()]),ok/max(n,1),n))
    v=[]
    for a,b,q,L,s,fr in R:
        if q or not L:continue
        fa,fb=fr;A={t["id"]:t for t in TT[a]};B={t["id"]:t for t in TT[b]}
        for x,y,_ in L:
            s1=rt2.strip(fa,A[x]["h"][fa]);o=[t for t in B.values() if t["id"]!=y and fb in t["h"]];m=min(o,key=lambda t:np.hypot(*(t["h"][fb].mean(0)-B[y]["h"][fb].mean(0))));v.append(((s1*rt2.strip(fb,B[y]["h"][fb])).mean(),(s1*rt2.strip(fb,m["h"][fb])).mean(),abs(rt.FF[b][0]-rt.FF[a][0])/1800))
    v=np.array(v);print("picture: itself %.2f neighbour %.2f, itself wins %.2f (%d links)"%(v[:,0].mean(),v[:,1].mean(),(v[:,0]>v[:,1]).mean(),len(v)))
    for lo,hi in((0,1),(1,5),(5,12),(12,25)):
        k=(v[:,2]>=lo)&(v[:,2]<hi)
        if k.sum()>10:print("   blinks %d-%d min apart: itself wins %.2f (%d)"%(lo,hi,(v[k,0]>v[k,1]).mean(),k.sum()))
    # inventory: strongest links first, a lash number holds at most one track per blink; a new link must agree with most existing links
    G={(c,t["id"]):{(c,t["id"])} for c in cs for t in TT[c]};own={k:k for k in G};E=sorted(((w,(a,x),(b,y)) for a,b,q,L,s,_ in R if q==0 for x,y,w in L));K_={(p,q) for _,p,q in E};K_|={(q,p) for p,q in K_}
    for w,p,q in E:
        a,b=own[p],own[q]
        if a==b or {c for c,_ in G[a]}&{c for c,_ in G[b]}:continue
        if sum((x,y) in K_ for x in G[a] for y in G[b])<.5*len(G[a])*len(G[b]):continue
        G[a]|=G[b]
        for x in G[b]:own[x]=a
        del G[b]
    z=sorted((len(g) for g in G.values()),reverse=True);print("inventory: lashes seen in >= 3 blinks %d, >= 6 %d, >= 10 %d (of %d blinks); single sightings %d"%(sum(k>=3 for k in z),sum(k>=6 for k in z),sum(k>=10 for k in z),len(cs),sum(k==1 for k in z)))
    pickle.dump(dict(G=[sorted(g) for g in G.values() if len(g)>1],TT=TT,R=[r for r in R if r[2]==0]),open(OUT+"inventory.pkl","wb"));print("INVDONE")
