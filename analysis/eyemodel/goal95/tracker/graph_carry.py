"""lashes of the open eye carried into the blink: joint solution (graph.py) against today's tracker (rt4 place). score per frame: share of lash points with a parallel found line within 5 px.
control: the same places pushed +-13 and +-20 px along the lid (mean). note: the joint solution has used the lines of the tested frames (as has the tracker), so this compares the two; it is not a blind test."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from parts import *
import pickle
from graph import solve
g=pickle.load(open(S.K.G95+"tracker/graph.pkl","rb"));Z,F=g["Z"],g["F"];ix={f:i for i,f in enumerate(F)};TT=pickle.load(open(S.K.G95+"tracker/inventory.pkl","rb"))["TT"]
def sc(P,f):
    Q=np.array([rt.res(np.asarray(q["pts"],float),NP) for q in S.C[f]]);D=Q.reshape(-1,2);T=np.concatenate([rt.dirs(q) for q in Q]);X=P.reshape(-1,2);t=rt.dirs(P).reshape(-1,2);d,i=cKDTree(D).query(X);k=(X[:,0]>0)&(X[:,0]<787)&(X[:,1]>0)&(X[:,1]<1080);return ((d<5)&(np.abs((T[i]*t).sum(1))>.9))[k].mean() if k.sum()>40 else np.nan
def ctl(P,f):
    a=np.polyfit(np.arange(787),S.K.TOP[f][:787],1)[0];u=np.array([1,a])/np.hypot(1,a);return np.nanmean([sc(P+s*u,f) for s in(-20,-13,13,20)])
R=[]
for c in sorted(TT):
    op=[f for f in rt.FF[c] if f in ix and S.H[f]<S.H[rt.FF[c][0]]+15][:12]
    for f in rt.FF[c]:
        if f not in ix or S.H[f]<S.H[rt.FF[c][0]]+60 or not op:continue
        A=[]
        for t in TT[c]:
            r=[x for x in op if x in t["seen"]]
            if not r or f not in t["h"]:continue
            x=r[-1];p=rt.res(np.asarray(S.C[x][t["seen"][x]]["pts"],float),NP);A.append((rt.ap(rt.mv(x,f,Z[ix[f]]-Z[ix[x]]),p),rt.ap(rt.mv(x,f,np.zeros(3)),p),np.asarray(t["h"][f])))
        if len(A)<8:continue
        G,L,H=(np.array([a[k] for a in A]) for k in range(3));R.append((c,S.H[f],sc(G,f),ctl(G,f),sc(H,f),ctl(H,f),sc(L,f),ctl(L,f)))
R=np.array(R);print("lid height px (frames): joint solution / pushed aside | today's tracker / pushed | lid line only / pushed")
for lo,hi in((200,420),(420,680),(680,1000)):
    q=R[(R[:,1]>=lo)&(R[:,1]<hi)]
    if len(q)>4:print("%d-%d (%d): %.2f / %.2f | %.2f / %.2f | %.2f / %.2f | joint gains more than tracker in %.2f of frames"%(lo,hi,len(q),*np.nanmean(q[:,2:],0),((q[:,2]-q[:,3])>(q[:,4]-q[:,5])).mean()))
cs=sorted(set(R[:,0]));u=np.array([np.nanmean((R[:,2]-R[:,3]-R[:,4]+R[:,5])[R[:,0]==c]) for c in cs]);r=np.random.default_rng(1);s=[(u*r.choice([-1,1],len(u))).mean() for _ in range(10000)];print("per blink, gain of joint minus gain of tracker: mean %+.3f, better in %d of %d blinks, sign-flip p %.4f"%(u.mean(),(u>0).sum(),len(u),(np.abs(s)>=abs(u.mean())).mean()));print("CARRYDONE")
