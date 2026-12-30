"""LID + MAP tracker (Valentin 12-30: a lash is not a ball or a missile; it comes back to the same spot on the lid). SLAM idea: lashes = landmarks fixed on the lid (no speed), lid = the thing that moves.
map: every lash as a curve in one reference frame. each frame: lid pose (height measured, slide / log stretch / lean found by laying the WHOLE MAP on the found lines, starting from the last pose and from poses at a similar lid height earlier) -> one-to-one matching -> small Kalman correction of the lash's fixed place (weak in the fast part).
detection unchanged, no pictures."""
import rt,rt2,rt3,lash_strip as S,numpy as np,pickle,time,sys
from scipy.optimize import linear_sum_assignment as LSA
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
# uncertainties. "guess" = mine; "measured" = our notebook (OPEN_QUESTIONS.md, BN_070622 LEFT), fixed before running, not tuned here:
#  creep: 1.01 px left after 10-20 frames when only the shared movement is used (TRACKER v1, 12-29 11:23) -> .07 px2 per frame
#  line : same lash in neighbouring frames .38 px (PLAN 3, 12-28 23:00) and a line's own redraw .42 px (cards.txt) -> .32 px2
#  pose : left after the shared movement, held-out moments 1.0 px (lash_modes.py) -> 1 px2, slow lid
#  blink: each lash lands 3-5 px off after a blink, neighbours just as close (LASH MEMORY v3) -> +16 px2 per blink
#  angle and the fast-lid pose were never measured: still guesses
UNC={"guess":dict(creep=.05,line=2.2,pose=6.,blink=0.),"measured":dict(creep=.07,line=.32,pose=1.,blink=16.)}
K=S.K;FF=rt.FF;NP=rt.NP;pair=rt3.pair;RUN3=rt3.run
def par(M,a,f):
    pa,pb=rt.PL[a],rt.PL[f];c0=np.array([393.,np.polyval(pa,393.)]);u,v=rt.ap(M,np.array([c0,c0+[0,100]]));return np.array([u[0]-c0[0],np.log(np.clip((v[1]-np.polyval(pb,v[0])-(u[1]-np.polyval(pb,u[0])))/100,.4,2.5)),np.clip((v[0]-u[0])/100,-1.5,1.5)])
class L:
    def __init__(s,i,m,f,k):s.id=i;s.m=m;s.C=np.array([4.,.004]);s.hit=1;s.miss=0;s.ok=False;s.h={};s.seen={f:k};s.pre={};s.old={};s.back=[]
def run(c,drop={},same=True,unc='guess',**_):
    u_=UNC[unc];was=False
    seq=FF[c];ref=seq[0];T=[];done=[];nid=0;Z={};ms=[];z=np.zeros(3)
    for i,f in enumerate(seq):
        ix=[k for k in range(len(S.C[f])) if k not in drop.get(f,())];D=[rt.res(S.C[f][k]["pts"],NP) for k in ix];t0=time.perf_counter();a=seq[i-1] if i else f;dh=abs(S.H[f]-S.H[a]);fast=dh>rt2.FAST;s=0
        if T and D:
            A=np.concatenate(D);dd=(A,np.concatenate([rt.dirs(q) for q in D]),np.repeat(np.arange(len(D)),NP),cKDTree(A));U=[t for t in T if t.ok] if sum(t.ok for t in T)>=6 else T;P=np.array([t.m for t in U]);w=np.array([min(1,.2+.1*t.hit)*(.9**min(t.miss,12)) for t in U])
            st=[(z,0.)]
            if same:
                g=sorted((x for x in Z if abs(S.H[x]-S.H[f])<25),key=lambda x:abs(S.H[x]-S.H[f]))[:4];st+=[(Z[x],.02) for x in g if seq.index(x)<i-1]
            if fast:st+=[(z+np.array([u,e,l]),-.03) for u in(-30,0,30) for e in(-.25,0,.25) for l in(-.3,0,.3)]
            B=[]
            for q,b in st:
                M,sc=rt.lay(P,dd,rt.mv(ref,f,q),w,(20,14,9,6));B.append((sc+b,sc,par(M,ref,f)))
            _,s,zm=max(B,key=lambda b:b[0])
            if s>.12:G=np.clip(s*(2.5 if fast else 1.6),.2,.9);zp=z;z=zp+G*(zm-zp) if np.abs((zm-zp)/[12,.12,.12]).max()<1 else zm
            elif same and st[1:2] and not fast:z=st[1][0]
        if not fast and s>.2 or i==0:Z[f]=z.copy()
        M=rt.mv(ref,f,z);Mi=np.linalg.inv(M);cur={t.id:rt.ap(M,t.m) for t in T}
        for t in T:t.pre[f]=cur[t.id];t.C=t.C+np.array([u_['creep']+(u_['blink'] if fast and not was else 0),.0001])                 # no speed; its place on the lid may creep a little
        was=fast or (was and S.H[f]>S.H[seq[0]]+60)
        used=set();hit=set()
        if T and D:
            zu=np.array([64.,.02]) if fast else np.array([u_['pose'],.003]);W=np.full((len(T),len(D)),1e3);O={}
            for j,t in enumerate(T):
                for k,q in enumerate(D):
                    if np.hypot(*(q.mean(0)-cur[t.id].mean(0)))>110:continue
                    e,th,g=pair(cur[t.id],q);m2=e*e/(min(t.C[0],25)+zu[0]+u_['line'])+th*th/(min(t.C[1],.02)+zu[1]+.0025)+(g/25)**2+(0 if t.ok else 2)
                    if m2<11:W[j,k]=m2;O[j,k]=(e,th)
            r,k=LSA(W)
            for j,q in zip(r,k):
                if W[j,q]>=11:continue
                t=T[j];R=np.array([u_['line'],.0025])+(zu*2 if fast else zu*.5);G=t.C/(t.C+R);e,th=O[j,q];p=rt3.shift(cur[t.id],G[0]*e,G[1]*th);t.C=(1-G)*t.C;t.m=rt.ap(Mi,p);cur[t.id]=p
                if t.ok and t.miss>3:t.back.append(f)
                t.hit+=1;t.miss=0;t.seen[f]=ix[q];used.add(q);hit.add(t.id)
        for t in T:
            t.miss+=t.id not in hit;t.ok=t.ok or t.hit>=4;t.h[f]=cur[t.id]
        for q in range(len(D)):
            if q not in used:nid+=1;t=L(nid,rt.ap(Mi,D[q]),f,ix[q]);t.h[f]=D[q];T.append(t)
        keep=lambda t:t.ok or t.miss<=2;done+=[t for t in T if not keep(t)];T=[t for t in T if keep(t)];ms.append((time.perf_counter()-t0)*1e3)
    return [t for t in T if t.ok],ms
def both(c,drop={},slam=None,unc='guess',**k):return RUN3(c,drop,**k) if slam is None else run(c,drop,same=slam,unc=unc)
rt3.run=both;rt3.VAR={"step by step + same-spot patch":{},"lid + map, no height memory":dict(slam=False),"LID + MAP":dict(slam=True),"LID + MAP, measured":dict(slam=True,unc="measured")}
def job(a):return rt3.job(a)
if __name__=="__main__":
    import homecheck_fn as HF
    F=FF[0]
    for n,k in rt3.VAR.items():
        V=[];nn=[];cov=[];mm=[]
        for c in sorted(FF):
            TT,ms=both(c,**k);nn.append(len(TT));mm+=ms
            if c!=3:V+=HF.pic(c,TT)
            if c==0:
                x=next((t for t in TT if t.seen.get(F[22])==28),None);print(n,"| lash 10 seen",[F.index(f)+1 for f in sorted(x.seen)] if x else None,"| real line in 44, 57:",[(x.seen.get(F[43])==22),(x.seen.get(F[56])==24)] if x else "")
            dr={f:{i for i,h in enumerate(rt.hid[f]) if h} for f in FF[c]};T2,_=both(c,dr,**k)
            if c!=3:
                for i,f in enumerate(FF[c]):
                    P=[t.h[f] for t in T2 if f in t.h and sum(g<f for g in t.seen)>=3]
                    if i>rt.LOW[c]+4 and abs(S.H[f]-S.H[FF[c][i-1]])<=rt2.FAST and rt.hid[f].any() and len(P)>=5:cov.append((rt.hidden(f,P),np.mean([rt.hidden(f,P,s) for s in rt.SH]),len(P)))
        V=np.array(V).reshape(-1,2);print("   numbers per clip",nn,"| both sides of the blink %d, picture %.2f against neighbour %.2f, itself wins %.2f | after the blink hidden lines covered %.2f (sideways %.2f, %.0f lashes) | %.0f ms"%(len(V),*V.mean(0),(V[:,0]>V[:,1]).mean(),*np.mean(cov,0),np.median(mm)))
    J=[(3,g,s) for g in(5,10,20) for s in range(8,72,4)]
    with ProcessPoolExecutor(8) as ex:R=sum(ex.map(job,J),[])
    KS=["right","unsure, right one among them","wrong old number","new number","none"]
    for n in rt3.VAR:
        for g in(5,10,20):
            r=[x for x in R if x[0]==n and x[1]==g];print("  %-30s hidden %2d: "%(n,g)+" | ".join("%s %.2f"%(k,np.mean([x[3]==k for x in r])) for k in KS)+" | estimate off %.1f px (n %d)"%(np.nanmedian([x[4] for x in r]),len(r)))
    pickle.dump({c:[dict(id=t.id,h=t.h,seen=t.seen,maybe={},back=t.back) for t in run(c,unc='measured')[0]] for c in FF},open(K.OUT+"rt4.pkl","wb"));print("RT4DONE")
