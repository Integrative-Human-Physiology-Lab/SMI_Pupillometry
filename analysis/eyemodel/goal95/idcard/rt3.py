"""rt2 + LASH MEMORY (Valentin 12-30: a lash goes in and out of focus, it still exists; a lost lash is still estimated by its Kalman filter).
A confirmed lash never dies. Lost (> LOSTN misses): keeps moving with the shared movement + its seen neighbours, uncertainty grows, search gate grows with it.
Lines no active track wants are compared with the LOST lashes first. clear winner -> old number back; two fit -> 'unsure', evidence added every frame until one wins; none fits -> new number.
No pictures used, detection unchanged. test: known lashes hidden for 5/10/20 frames."""
import rt,rt2,lash_strip as S,numpy as np,pickle,time,sys
from scipy.optimize import linear_sum_assignment as LSA
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
K=S.K;FF=rt.FF;NP=rt.NP;F,Q,H,Rm=rt2.F,rt2.Q,rt2.H,rt2.Rm;lin,pair=rt2.lin,rt2.pair;LOSTN=2;CAP=12.
class Tk:
    def __init__(s,i,p,f,k):s.id=i;s.P=rt.res(p,NP);s.x=np.zeros(4);s.C=np.diag([1,.03,2,.03])**2.;s.hit=1;s.miss=0;s.h={f:s.P};s.seen={f:k};s.ok=False;s.cand={};s.maybe={};s.old={};s.back=[];s.pre={};s.anch=0
def shift(P,e,th):
    m,d,_=lin(P);n=np.array([-d[1],d[0]]);c,s=np.cos(th),np.sin(th);return (P-m)@np.array([[c,-s],[s,c]]).T+m+n*e
def cost(t,q):
    if np.hypot(*(q.mean(0)-t.P.mean(0)))>140:return 1e3,None
    e,th,g=pair(t.P,q);y=np.array([e,th]);C=t.C[:2,:2].copy();C[0,0]=min(C[0,0],CAP**2);C[1,1]=min(C[1,1],.15**2);return y@np.linalg.inv(C+Rm)@y+(g/25)**2,y
def correct(t,y,q,f,k):
    G=t.C@H.T@np.linalg.inv(H@t.C@H.T+Rm);dx=G@y;t.x=t.x+dx;t.C=(np.eye(4)-G@H)@t.C;t.P=shift(t.P,dx[0],dx[1]);t.x[:2]=0;t.hit+=1;t.miss=0;t.seen[f]=k
    if t.hit<4 and pair(t.P,q)[2]==0 and np.hypot(*(q.mean(0)-t.P.mean(0)))<15:t.P=rt.res(.5*t.P+.5*(q if lin(t.P)[1]@lin(q)[1]>0 else q[::-1]),NP)
    return dx
def start(seq,slow,e):      # first frame index of the fast episode (short slow stretches with the lid low count as part of it)
    H0=S.H[seq[e]];j=e
    while j>0 and (seq[j] not in slow or S.H[seq[j]]>H0+30 or any(seq[m] not in slow for m in range(max(0,j-6),j))):j-=1
    return j
def run(c,drop={},memory=True,neigh=True,margin=5.,models=None,grid=True,home=True,push=0.,log=None):   # models(a,f) -> list of candidate moves for the fast lid part
    seq=FF[c];T=[];done=[];nid=0;epi=0;z=np.zeros(3);zv=np.diag([3,.03,.03])**2.;ms=[]
    slow={g for j,g in enumerate(seq) if not j or abs(S.H[g]-S.H[seq[j-1]])<=rt2.FAST}
    for i,f in enumerate(seq):
        ix=[k for k in range(len(S.C[f])) if k not in drop.get(f,())];D=[rt.res(S.C[f][k]["pts"],NP) for k in ix];t0=time.perf_counter();a=seq[i-1] if i else f
        if T and D:
            A=np.concatenate(D);dd=(A,np.concatenate([rt.dirs(q) for q in D]),np.repeat(np.arange(len(D)),NP),cKDTree(A));act=[t for t in T if t.miss<=6] or T;P=np.array([t.P for t in act]);w=np.array([min(1,.3+.2*t.hit)*.7**t.miss for t in act])
            zp=z*.6;Zv=zv*.4+np.diag([4,.02,.03])**2;(M,s),_=max([(rt.lay(P,dd,rt.mv(a,f,q),w,(20,14,9,6)),q) for q in(zp,zp*0)],key=lambda b:b[0][1])
            if s>.15:
                pa,pb=rt.PL[a],rt.PL[f];c0=np.array([393.,np.polyval(pa,393.)]);u,v=rt.ap(M,np.array([c0,c0+[0,100]]));zm=np.array([u[0]-c0[0],np.log(np.clip((v[1]-np.polyval(pb,v[0])-(u[1]-np.polyval(pb,u[0])))/100,.5,2)),np.clip((v[0]-u[0])/100,-1,1)]);R=np.diag([2,.03,.03])**2/max(s,.1);G=Zv@np.linalg.inv(Zv+R);z=zp+G@(zm-zp);zv=(np.eye(3)-G)@Zv
            else:M=rt.mv(a,f,zp);z=zp;zv=Zv
            if abs(S.H[f]-S.H[a])>rt2.FAST:
                if grid:(M2,s2),_=max([(rt.lay(P,dd,rt.mv(a,f,q),w,(20,14,9,6)),q) for q in [np.array([u,e*-(S.H[f]-S.H[a])/400,l]) for u in(-40,-20,0,20,40) for e in(0,1.) for l in(-.3,0,.3)]],key=lambda b:b[0][1]);M,s=(M2,s2) if s2>s+.05 else (M,s)
                if models:
                    C_=[(rt.lay(P,dd,m,w,(12,8,6)),m) for m in models(a,f)];(M3,s3),m0=max(C_,key=lambda b:b[0][1]);M=(M3 if s3>.15 else m0) if (not grid or s3>s-.03) else M
            for t in T:                                    # Kalman prediction, for lost ones too
                p=rt.ap(M,t.P);x=F@t.x;C=F@t.C@F.T+Q;t.P=shift(p,x[0],x[1]);t.x=np.r_[0,0,x[2:]];t.C=C;t.pre[f]=t.P
            on=[t for t in T if t.miss<=LOSTN or not t.ok or not memory];lost=[t for t in T if t not in on];used=set();J=[]
            if on:
                W=np.full((len(on),len(D)),1e3);O={}
                for j,t in enumerate(on):
                    for k,q in enumerate(D):
                        m2,y=cost(t,q)
                        if m2<13:W[j,k]=m2;O[j,k]=y
                r,k=LSA(W);g=W[r,k]<13
                for j,q in zip(r[g],k[g]):t=on[j];c0=t.P.mean(0);correct(t,O[j,q],D[q],f,ix[q]);used.add(q);J.append((t,q));t._d=t.P.mean(0)-c0
                hit={id(t) for t,_ in J}
                for t in on:t.miss+=id(t) not in hit
            if neigh and J:                               # lost lashes go along with the seen neighbours
                m=np.array([t.P.mean(0) for t,_ in J]);d_=np.array([t._d for t,_ in J])
                for t in lost:
                    d=np.hypot(*(m-t.P.mean(0)).T);wt=np.exp(-(d/50)**2/2)
                    if wt.sum()>.3:t.P=t.P+(wt[:,None]*d_).sum(0)/(wt.sum()+.5)
            for t in lost:t.miss+=1
            for q in range(len(D)):
                if q not in used:nid+=1;t=Tk(nid,D[q],f,ix[q]);t.miss=0;T.append(t);J.append((t,q))
            if memory:                                    # young or unsure tracks against the lost lashes
                pool=[t for t,_ in J if not t.ok or t.maybe or len(t.seen)<=10];lost=[l for l in lost if l.miss>LOSTN];qof={id(t):q for t,q in J};claims=[]
                for t in pool:
                    for l in lost:
                        if sum(g in slow for g in t.seen if g in l.seen)>=2:continue       # truly two lashes only if both were seen together at least twice with the lid slow (was: any overlap; lost lash 10 of clip 1 to number 44)
                        m2,_=cost(l,D[qof[id(t)]]);t.cand.setdefault(l.id,[]).append(min(m2,25.))
                    L={l.id:l for l in lost};t.cand={k:v for k,v in t.cand.items() if k in L};b=sorted((np.mean(v[-6:]),k) for k,v in t.cand.items())
                    b=[x for x in b if x[0]<9]
                    if b and t.hit>=2 and (len(b)==1 or b[1][0]-b[0][0]>margin/min(3,t.hit-1)):claims.append((b[0][0],t,L[b[0][1]]))
                    if t.hit>=4 and not t.ok:t.ok=True
                    t.maybe={k:v for v,k in b} if t.ok else {}
                got=set()
                for s_,t,l in sorted(claims,key=lambda x:x[0]):
                    if l.id in got:continue
                    rv=sorted(x[0] for x in claims if x[2] is l)
                    if len(rv)>1 and rv[1]-rv[0]<margin/2:continue     # two lines want the same lash: wait
                    got.add(l.id);y=cost(l,D[qof[id(t)]])[1]
                    if y is None:continue
                    l.C[0,0]=min(l.C[0,0],CAP**2);correct(l,y,D[qof[id(t)]],f,ix[qof[id(t)]]);l.x[:]=0;l.back.append(f)
                    for g_,k_ in t.seen.items():l.seen.setdefault(g_,k_)
                    for g_,p_ in t.h.items():l.h[g_]=p_
                    T=[u for u in T if u is not t]
            else:
                for t in T:
                    if t.hit>=4:t.ok=True
        else:
            for q in range(len(D)):nid+=1;T.append(Tk(nid,D[q],f,ix[q]))
        # SAME SPOT (Valentin, 12-30): after a fast lid part, when the lid is slow and back at a height where a lash was seen before, the filter restarts from that place on the lid (4 px, 5 deg), not from where it drifted in the blink
        if i and f not in slow:epi=i
        if memory and home and epi and f in slow and D:
            hs=[]
            for t in T:
                if not t.ok or t.anch>=epi:continue
                g=[x for x in t.seen if x in slow and seq.index(x)<start(seq,slow,epi) and abs(S.H[x]-S.H[f])<15]
                if g:x=max(g,key=lambda x:(-round(abs(S.H[x]-S.H[f])/5),seq.index(x)));hs.append((t,rt.res(K.toxy(f,K.touv(x,t.h[x])),NP)))
            if hs:
                if push:hs=[(t,shift(p_,push,0)) for t,p_ in hs]
                W=np.full((len(hs),len(D)),1e3)
                for j,(t,p_) in enumerate(hs):
                    for k,q in enumerate(D):
                        if np.hypot(*(q.mean(0)-p_.mean(0)))<90:
                            e,th,g_=pair(p_,q);W[j,k]=(e/4)**2+(th/.09)**2+(g_/25)**2
                r_,k_=LSA(W);own={t.seen[f]:t for t in T if f in t.seen};new_=set();todo=[(hs[j][0],hs[j][1],k) for j,k in zip(r_,k_) if W[j,k]<9]
                if log is not None:log.append((c,len(todo),len(hs)))
                for t,p_,k in todo:t.seen.pop(f,None)
                for t,p_,k in todo:
                    u=own.get(ix[k]);t.P=p_;t.x[:]=0;t.C=np.diag([16.,.008,2,.0009]);correct(t,cost(t,D[k])[1] if cost(t,D[k])[1] is not None else np.zeros(2),D[k],f,ix[k]);t.anch=epi;t.back.append(f)
                    if u is not None and u is not t:
                        u.seen.pop(f,None)
                        if seq.index(min(u.h))>=start(seq,slow,epi) and u not in [a_ for a_,_,_ in todo]:new_.add(id(u))      # number born in the blink on this lash: folded into the old one
                        else:u.miss=max(u.miss,LOSTN+1)
                T=[t for t in T if id(t) not in new_]
                for t,p_ in hs:                            # not found now: estimate still restarts at its place, wider
                    if t.anch<epi and t.miss>LOSTN:t.P=p_;t.x[:]=0;t.C=np.diag([36.,.01,2,.0009])
        for t in T:t.h[f]=t.P;(t.old.__setitem__(f,dict(t.maybe)) if t.maybe else None)
        keep=lambda t:(memory and t.ok) or t.miss<=(6 if t.ok else 1)
        done+=[t for t in T if not keep(t)];T=[t for t in T if keep(t)];ms.append((time.perf_counter()-t0)*1e3)
    return [t for t in done+T if t.ok],ms
VAR={"no memory (ends after 6)":dict(memory=False),"memory, shared movement only":dict(neigh=False),"memory + neighbours":dict()}
def near(f,p):
    o=set()
    for k,q in enumerate(S.C[f]):
        e,th,g=pair(p,rt.res(q["pts"],NP))
        if abs(e)<5 and abs(th)<.35 and g==0 and np.hypot(*(q["pts"].mean(0)-p.mean(0)))<120:o.add(k)
    return o
def job(a):
    c,gap,st=a;REF=run(c)[0];seq=FF[c];i0=st;i1=st+gap;A=[f for f in seq[max(0,i0-6):i0]];B=seq[i1:i1+8]
    if i1+4>len(seq) or i0<5:return []
    R=[t for t in REF if sum(f in t.seen for f in A)>=3 and sum(f in t.seen for f in B)>=3 and not any(A[0]<=b for b in t.back)];rng=np.random.default_rng(st+100*gap);rng.shuffle(R);R=R[:5]
    if not R:return []
    drop={}
    for f in seq[i0:i1]:
        s=set()
        for t in R:s|=near(f,t.h[f]) if f in t.h else set()
        drop[f]=s
    out=[]
    for n,k in VAR.items():
        TT=run(c,drop,**k)[0];W={}
        for t in TT:
            for f,d in t.seen.items():W[f,d]=t
        for r in R:
            b=[W.get((f,r.seen[f])) for f in A if f in r.seen];b=[x for x in b if x]
            if not b:continue
            me=max(set(x.id for x in b),key=[x.id for x in b].count);aft=[W.get((f,r.seen[f])) for f in B if f in r.seen];ids=[x.id for x in aft if x]
            if not ids:res="none"
            else:
                m=max(set(ids),key=ids.count);x=next(t for t in TT if t.id==m);res="right" if m==me else("unsure, right one among them" if any(me in x.old.get(f,{}) for f in B) else("wrong old number" if min(x.seen)<seq[i0] else "new number"))
            t=next((t for t in TT if t.id==me),None);f=next(f for f in B if f in r.seen);e=abs(pair(t.pre[f],rt.res(S.C[f][r.seen[f]]['pts'],NP))[0]) if t and f in t.pre else np.nan;out.append((n,gap,c,res,e))
    return out
if __name__=="__main__":
    J=[(c,g,s) for c in(3,) for g in(5,10,20) for s in range(8,72,4)]
    with ProcessPoolExecutor(8) as ex:R=sum(ex.map(job,J),[])
    KS=["right","unsure, right one among them","wrong old number","new number","none"]
    print("clip 4, known lashes hidden, then shown again")
    for n in VAR:
        for g in(5,10,20):
            r=[x for x in R if x[0]==n and x[1]==g]
            if r:print("  %-30s %2d frames: "%(n,g)+" | ".join("%s %.2f"%(k,np.mean([x[3]==k for x in r])) for k in KS)+" | Kalman estimate before matching off %.1f px on return (n %d)"%(np.nanmedian([x[4] for x in r]),len(r)))
    OUT={}
    for c in sorted(FF):
        a,ms=run(c);b,_=run(c,memory=False);OUT[c]=[dict(id=t.id,h=t.h,seen=t.seen,maybe=t.old,back=t.back) for t in a];print("clip %d: numbers used %d -> %d with memory, times a lash got its number back %d, %.0f ms per frame"%(c+1,len(b),len(a),sum(len(t.back) for t in a),np.median(ms)))
    # is the lash that got its number back the same one? picture strip, not used by the tracker
    v=[]
    for c,TT in OUT.items():
        for t in TT:
            for b in t["back"]:
                p=[f for f in t["seen"] if FF[c].index(f)<FF[c].index(b)-LOSTN]
                if not p:continue
                e=max(p,key=FF[c].index);o=[u for u in TT if u is not t and e in u["h"]]
                if not o:continue
                n=min(o,key=lambda u:np.hypot(*(u["h"][e].mean(0)-t["h"][e].mean(0))));s=rt2.strip(b,t["h"][b]);v.append((c,(s*rt2.strip(e,t["h"][e])).mean(),(s*rt2.strip(e,n["h"][e])).mean()))
    v=np.array(v)
    for nm,m in(("clip 4",v[:,0]==3),("blink clips",v[:,0]!=3)):
        if m.any():print("number given back, %s: picture like itself before %.2f, like its neighbour %.2f, itself wins %.2f (%d)"%(nm,v[m,1].mean(),v[m,2].mean(),(v[m,1]>v[m,2]).mean(),m.sum()))
    pickle.dump(OUT,open(K.OUT+"rt3.pkl","wb"));print("RT3DONE")
