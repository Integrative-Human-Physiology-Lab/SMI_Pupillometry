"""the tracker. lashes (or clumps) = landmarks fixed on the lid, lid = what moves. uncertainties measured (see idcard/rt4.py UNC). every part can be switched: CFG."""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from parts import *
from scipy.optimize import linear_sum_assignment as LSA
CFG=dict(finder="strands",place="fixed",memory=True,neigh=False,vote=False,creep=.07,line=.32,pose=1.,blink=16.,bend=None)
SLOPE=1.5          # prior spread of the height shift, px per 100 px of lid height: from 'depth helps where the lid is > 60 px away, 1.18 -> 1.06' and 1.0-1.5 px left after the shared movement (12-28); not tuned
class T_:
    def __init__(s,i,m,f,k,slope):s.id=i;s.m=m;s.x=np.zeros(2);s.C=np.diag([4.,SLOPE**2 if slope else 0.]);s.a=.004;s.hit=1;s.miss=0;s.ok=False;s.h={};s.seen={f:k};s.pre={};s.old={};s.back=[];s.H0=S.H[f]
def walk(seq,drop={},cfg={}):
    g=dict(CFG,**cfg);ref=seq[0];T=[];done=[];nid=0;Z={};z=np.zeros(3);was=False;slope=g["place"]=="height"
    for i,f in enumerate(seq):
        L=FINDER[g["finder"]](f);L=[bent(q,f,g["bend"],-1) for q in L] if g["bend"] else L;ix=[k for k in range(len(L)) if k not in drop.get(f,())];D=[rt.res(L[k],NP) for k in ix];a=seq[i-1] if i else f;fast=abs(S.H[f]-S.H[a])>FAST;s=0
        off=lambda t:float(t.x[0]+t.x[1]*np.clip((S.H[f]-t.H0)/100,-3.5,3.5))
        cv={t.id:rt3.shift(t.m,off(t),0) for t in T}
        if T and D:
            U=[t for t in T if t.ok] if sum(t.ok for t in T)>=6 else T;z,s=pose(ref,f,np.array([cv[t.id] for t in U]),np.array([min(1,.2+.1*t.hit)*.9**min(t.miss,12) for t in U]),D,z,Z,seq,i,fast,g["memory"])
        if i==0 or not fast and s>.2:Z[f]=z.copy()
        M=rt.mv(ref,f,z);Mi=np.linalg.inv(M);cur={t.id:rt.ap(M,cv[t.id]) for t in T}
        for t in T:t.pre[f]=cur[t.id];t.C[0,0]+=g["creep"]+(g["blink"] if fast and not was else 0);t.a+=.0001
        was=fast or (was and S.H[f]>S.H[seq[0]]+60);used=set();inn={}
        if T and D:
            zu=np.array([64.,.02]) if fast else np.array([g["pose"],.003]);W=np.full((len(T),len(D)),1e3);O={}
            for j,t in enumerate(T):
                hv=np.array([1.,np.clip((S.H[f]-t.H0)/100,-3.5,3.5)]);v=hv@t.C@hv
                for k,q in enumerate(D):
                    if np.hypot(*(q.mean(0)-cur[t.id].mean(0)))>110:continue
                    e,th,gp=rt3.pair(cur[t.id],q);m2=e*e/(min(v,25)+zu[0]+g["line"])+th*th/(min(t.a,.02)+zu[1]+.0025)+(gp/25)**2+(0 if t.ok else 2)
                    if m2<11:W[j,k]=m2;O[j,k]=(e,th)
            r,k=LSA(W)
            for j,q in zip(r,k):
                if W[j,q]>=11:continue
                t=T[j];hv=np.array([1.,np.clip((S.H[f]-t.H0)/100,-3.5,3.5)]);R=g["line"]+zu[0]*(2 if fast else .5);Ra=.0025+zu[1]*(2 if fast else .5);G=t.C@hv/(hv@t.C@hv+R);e,th=O[j,q]
                t.x=t.x+G*e;t.C=t.C-np.outer(G,hv@t.C);ga=t.a/(t.a+Ra);t.a*=1-ga;t.m=rt3.shift(t.m,0,ga*th);cur[t.id]=rt.ap(M,rt3.shift(t.m,off(t),0));inn[t.id]=(float(hv@G)*e,cur[t.id].mean(0))
                if t.ok and t.miss>3:t.back.append(f)
                t.hit+=1;t.miss=0;t.seen[f]=ix[q];used.add(q)
            if g["neigh"] and inn:      # unseen lash goes along with seen neighbours: share .35 within 25 px, none beyond 60 (move_groups.py)
                E=np.array([v[0] for v in inn.values()]);Pm=np.array([v[1] for v in inn.values()])
                for t in T:
                    if t.id in inn or not t.ok:continue
                    d=np.hypot(*(Pm-cur[t.id].mean(0)).T);w=np.exp(-(d/25)**2/2)*(d<60)
                    if w.sum()>.2:e=.35*(w*E).sum()/w.sum()*min(1,w.sum());t.x[0]+=e;cur[t.id]=rt3.shift(cur[t.id],e,0)
        for t in T:t.miss+=t.id not in inn;t.ok=t.ok or t.hit>=4;t.h[f]=cur[t.id]
        for q in range(len(D)):
            if q not in used:nid+=1;t=T_(nid,rt.ap(Mi,D[q]),f,ix[q],slope);t.h[f]=D[q];T.append(t)
        T=[t for t in T if t.ok or t.miss<=2]
    if g["bend"]:
        for t in T:t.h={f:bent(p,f,g["bend"],1) for f,p in t.h.items()};t.pre={f:bent(p,f,g["bend"],1) for f,p in t.pre.items()}
    return [t for t in T if t.ok]
class J_:pass
def run(c,drop={},**cfg):
    seq=rt.FF[c];A=walk(seq,drop,cfg)
    if not dict(CFG,**cfg)["vote"]:return A
    B=walk(seq[::-1],drop,cfg);W=np.zeros((len(A),len(B)))
    for i,a in enumerate(A):
        for j,b in enumerate(B):n=sum(b.seen.get(f)==k for f,k in a.seen.items());W[i,j]=n if n>=3 and n>=.34*min(len(a.seen),len(b.seen)) else 0
    r,k=LSA(-W);out=[]
    for i,j in zip(r,k):
        if W[i,j]<=0:continue
        a,b=A[i],B[j];t=J_();t.id=a.id;t.ok=True;t.old={};t.back=[];t.seen={f:q for f,q in a.seen.items() if b.seen.get(f) in(None,q)};t.seen.update({f:q for f,q in b.seen.items() if f not in a.seen});t.h={};t.pre={}
        for f in seq:                      # each walk is trusted near its own sightings
            I=seq.index(f);da=min((abs(I-seq.index(x)) for x in a.seen),default=99);db=min((abs(I-seq.index(x)) for x in b.seen),default=99)
            u=a if f in a.h and (da<=db or f not in b.h) else b
            if f in u.h:t.h[f]=u.h[f];t.pre[f]=u.pre.get(f,u.h[f])
        out.append(t)
    return out
