"""standard multi-object tracker on the found lines, in time order, no pictures: shared movement with its own Kalman filter -> per-track Kalman prediction -> best one-to-one matching (Hungarian) -> correct / coast -> births (3 hits) and deaths (6 misses). fast lid (> FAST px per frame): tracks are put to sleep; when the lid is slow again they are recognised by ID card + order along the lid.
checks: hidden 30 % of lines; and for recognised lashes the picture strip, never used by the tracker."""
import rt,lash_strip as S,numpy as np,pickle,time
from scipy.optimize import linear_sum_assignment as LSA
from scipy.spatial import cKDTree
K=S.K;FF=rt.FF;NP=rt.NP;FAST=18.;F=np.eye(4);F[0,2]=F[1,3]=.7;F[2,2]=F[3,3]=.6;Q=np.diag([1.,.02,1.,.015])**2;H=np.eye(2,4);Rm=np.diag([1.5,.05])**2
def lin(p):m=p.mean(0);v=p[-1]-p[0];L=np.hypot(*v)+1e-6;return m,v/L,L
def pair(P,q):          # track curve against a found line: across distance, turn, gap along
    m,t,L=lin(P);mq,tq,Lq=lin(q);s=np.sign(t@tq) or 1.;n=np.array([-t[1],t[0]]);a=(q-m)@t;e=(q-m)@n;c=(P-m)@n;x=(P-m)@t;o=np.argsort(x);e=e-np.interp(a,x[o],c[o]);gap=max(0,max(a.min()-x.max(),x.min()-a.max()));k=(a>x.min()-8)&(a<x.max()+8);return (np.median(e[k]) if k.sum()>1 else e[np.abs(a).argmin()]),float(np.arctan2(t[0]*tq[1]*s-t[1]*tq[0]*s,s*(t@tq))),gap
class Tk:
    n=0
    def __init__(s,p,f):Tk.n+=1;s.id=Tk.n;s.P=rt.res(p,NP);s.x=np.zeros(4);s.C=np.diag([1,.03,2,.03])**2.;s.hit=1;s.miss=0;s.age=1;s.h={f:s.P};s.seen={f}
def run(c,hide=True,through=False,X=None):   # through: do not sleep in the fast part. X {frame: move from a common frame}: shared movement given (GPU paths)
    seq=FF[c];T=[];sleep=[];done=[];links=[];z=np.zeros(3);zv=np.diag([3,.03,.03])**2.;seg=0;ms=[];slowrun=0;pred=[];asleep=False
    for i,f in enumerate(seq):
        D=[rt.res(q["pts"],NP) for q,h in zip(S.C[f],rt.hid[f]) if not(h and hide)];t0=time.perf_counter();dh=abs(S.H[f]-S.H[seq[i-1]]) if i else 0
        if dh>FAST and not through:
            if not asleep:sleep.append(dict(f=seq[i-1],T=[t for t in T if t.hit>=4 and t.miss<=4]));done+=T;T=[];asleep=True;z[:]=0;zv=np.diag([3,.03,.03])**2.
            continue
        if asleep:asleep=False
        if T and D:
            a=seq[i-1];fd=rt.found(f) if hide else None;A=np.concatenate(D);dd=(A,np.concatenate([rt.dirs(q) for q in D]),np.repeat(np.arange(len(D)),NP),cKDTree(A));P=np.array([t.P for t in T]);w=np.array([min(1,.3+.2*t.hit)*.7**t.miss for t in T])
            zp=z*.6;Zv=zv*.4+np.diag([4,.02,.03])**2;B=[(rt.lay(P,dd,rt.mv(a,f,q),w,(20,14,9,6)),q) for q in(zp,zp*0)];(M,s),q0=max(B,key=lambda b:b[0][1])
            if s>.15:
                pa,pb=rt.PL[a],rt.PL[f];c0=np.array([393.,np.polyval(pa,393.)]);u,v=rt.ap(M,np.array([c0,c0+[0,100]]));zm=np.array([u[0]-c0[0],np.log(np.clip((v[1]-np.polyval(pb,v[0])-(u[1]-np.polyval(pb,u[0])))/100,.5,2)),np.clip((v[0]-u[0])/100,-1,1)]);R=np.diag([2,.03,.03])**2/max(s,.1);G=Zv@np.linalg.inv(Zv+R);z=zp+G@(zm-zp);zv=(np.eye(3)-G)@Zv
            else:M=rt.mv(a,f,zp);z=zp;zv=Zv
            if through and dh>FAST:
                pre=[(rt.lay(P,dd,rt.mv(a,f,q),w,(20,14,9,6)),q) for q in [np.array([u,e*-(S.H[f]-S.H[a])/400,l]) for u in(-40,-20,0,20,40) for e in(0,1.) for l in(-.3,0,.3)]];(M2,s2),_=max(pre,key=lambda b:b[0][1]);M=M2 if s2>s+.05 else M
            if X is not None:M=X[f]@np.linalg.inv(X[a]);M3,s3=rt.lay(P,dd,M,w,(8,6,5));M=M3 if s3>.15 and np.abs(rt.ap(M3,P)-rt.ap(M,P)).max()<20 else M
            for t in T:
                p=rt.ap(M,t.P);x=F@t.x;C=F@t.C@F.T+Q;m,d,_=lin(p);n=np.array([-d[1],d[0]]);ca,sa=np.cos(x[1]),np.sin(x[1]);t.P=(p-m)@np.array([[ca,-sa],[sa,ca]]).T+m+n*x[0];t.x=np.r_[0,0,x[2:]];t.C=C
            W=np.full((len(T),len(D)),1e3);O={}
            for j,t in enumerate(T):
                I=np.linalg.inv(H@t.C@H.T+Rm)
                for k,q in enumerate(D):
                    if np.hypot(*(q.mean(0)-t.P.mean(0)))>140:continue
                    e,th,g=pair(t.P,q);y=np.array([e,th]);m2=y@I@y+(g/25)**2
                    if m2<13:W[j,k]=m2;O[j,k]=y
            r,k=LSA(W);ok=W[r,k]<13;used=set()
            for j,q in zip(r[ok],k[ok]):
                t=T[j];y=O[j,q];used.add(q);G=t.C@H.T@np.linalg.inv(H@t.C@H.T+Rm);dx=G@y;t.x=t.x+dx;t.C=(np.eye(4)-G@H)@t.C;m,d,_=lin(t.P);n=np.array([-d[1],d[0]]);ca,sa=np.cos(dx[1]),np.sin(dx[1]);t.P=(t.P-m)@np.array([[ca,-sa],[sa,ca]]).T+m+n*dx[0];t.x[:2]=0;t.hit+=1;t.miss=0;t.seen.add(f)
                if t.hit<4:t.P=rt.res(.5*t.P+.5*(D[q] if lin(t.P)[1]@lin(D[q])[1]>0 else D[q][::-1]),NP) if pair(t.P,D[q])[2]==0 and np.hypot(*(D[q].mean(0)-t.P.mean(0)))<15 else t.P
            for j in set(range(len(T)))-set(r[ok]):T[j].miss+=1
            new=[Tk(D[q],f) for q in range(len(D)) if q not in used]
        else:new=[Tk(q,f) for q in D]
        for t in T:t.age+=1;t.h[f]=t.P
        mx=lambda t:(14 if through else 6) if t.hit>=4 else 1;done+=[t for t in T if t.miss>mx(t)];T=[t for t in T if t.miss<=mx(t)]+new;ms.append((time.perf_counter()-t0)*1e3)
    done+=T;return [t for t in done if t.hit>=4],sleep,ms
def segments(c):
    s=[];cur=[]
    for i,f in enumerate(FF[c]):
        if i and abs(S.H[f]-S.H[FF[c][i-1]])>FAST:
            if len(cur)>=4:s.append(cur)
            cur=[]
        cur.append(f)
    if len(cur)>=4:s.append(cur)
    return s
def strip(f,p):return S.strips(f,K.touv(f,S.resamp(p))[None])[0][0]
def recog(TA,fa,TB,fb):  # tracks alive at fa and fb: common movement (many starts), then one-to-one by card; order kept
    A=np.array([t.h[fa] for t in TA]);B=[t.h[fb] for t in TB];X=np.concatenate(B);dd=(X,np.concatenate([rt.dirs(q) for q in B]),np.repeat(np.arange(len(B)),NP),cKDTree(X));dh=S.H[fb]-S.H[fa];w=np.ones(len(A));Z=[np.array([s,e,l]) for s in range(-60,61,10) for e in((0,) if abs(dh)<25 else(-.4,-.2,0,.2,.4)) for l in((0,) if abs(dh)<25 else(-.6,-.3,0,.3,.6))]
    R=sorted([(rt.lay(A,dd,rt.mv(fa,fb,q),w,(20,14,9,6)),q) for q in Z],key=lambda r:-r[0][1]);(M,s),q=R[0];P=rt.ap(M,A);W=np.full((len(A),len(B)),1e3)
    for i,p in enumerate(P):
        for j,b in enumerate(B):
            if np.hypot(*(p.mean(0)-b.mean(0)))<90:e,th,g=pair(p,b);W[i,j]=(e/6)**2+(th/.2)**2+(g/20)**2
    r,k=LSA(W);return [(i,j) for i,j in zip(r,k) if W[i,j]<9],s
if __name__=="__main__":
    AL={};ms=[];N=["5-9","10-19","20+"];g={n:[] for n in N}
    for c in sorted(FF):
        TT,sl,m=run(c);AL[c]=TT;ms+=m;n=[len([t for t in TT if f in t.h]) for f in FF[c]];print("clip %d: %d tracks, median life %d frames, longest %d, matched %.2f of their frames | slow parts: %s"%(c+1,len(TT),np.median([len(t.h) for t in TT]),max(len(t.h) for t in TT),np.mean([len(t.seen)/len(t.h) for t in TT]),[len(s) for s in segments(c)]))
        for f in FF[c]:
            if not rt.hid[f].any():continue
            for nm,lo,hi in((N[0],5,10),(N[1],10,20),(N[2],20,999)):
                P=[t.h[f] for t in TT if f in t.h and lo<=sorted(t.h).index(f)+1<hi]
                if len(P)>=6:g[nm].append((rt.hidden(f,P),np.mean([rt.hidden(f,P,s) for s in rt.SH]),len(P)))
    print("time per frame: median %.0f ms, worst %.0f"%(np.median(ms),max(ms)))
    for nm in N:print("tracks followed for %s frames: hidden lines covered %.2f (sideways %.2f), %.0f tracks, %d frames"%(nm,*np.mean(g[nm],0),len(g[nm])))
    # does the same track stay on the same lash? picture strip, not used by the tracker
    print("\nsame lash? picture strip of a track now against the same track earlier / against its nearest other track earlier")
    for gap in(1,5,10,20):
        a=[];b=[]
        for c,TT in AL.items():
            for t in TT:
                fs=sorted(t.h)
                for i in range(0,len(fs)-gap,5):
                    f0,f1=fs[i],fs[i+gap];o=[u for u in TT if u is not t and f0 in u.h]
                    if not o:continue
                    n=min(o,key=lambda u:np.hypot(*(u.h[f0].mean(0)-t.h[f0].mean(0))));s1=strip(f1,t.h[f1]);a.append((s1*strip(f0,t.h[f0])).mean());b.append((s1*strip(f0,n.h[f0])).mean())
        a,b=np.array(a),np.array(b);print("  %2d frames apart: same %.2f, neighbour %.2f, same one wins %.2f (%d)"%(gap,a.mean(),b.mean(),(a>b).mean(),len(a)))
    print("\nrecognised after the fast part")
    for c in rt.LOW:
        sg=segments(c)
        for x in range(len(sg)):
            for y in range(x+1,len(sg)):
                fa,fb=min(((a,b) for a in sg[x][3:] or sg[x] for b in sg[y][3:] or sg[y]),key=lambda q:abs(S.H[q[0]]-S.H[q[1]])+.5*abs(rt.FF[c].index(q[0])-rt.FF[c].index(q[1])));TA=[t for t in AL[c] if fa in t.h];TB=[t for t in AL[c] if fb in t.h]
                if min(len(TA),len(TB))<6:continue
                L,s=recog(TA,fa,TB,fb);v=[]
                for i,j in L:
                    q=strip(fb,TB[j].h[fb]);o=min((u for u in range(len(TB)) if u!=j),key=lambda u:np.hypot(*(TB[u].h[fb].mean(0)-TB[j].h[fb].mean(0))));p=strip(fa,TA[i].h[fa]);v.append(((p*q).mean(),(p*strip(fb,TB[o].h[fb])).mean()))
                v=np.array(v).reshape(-1,2);print("  clip %d, slow part %d -> %d, lid %+.0f px, %d frames apart: %d of %d/%d tracks recognised | picture strip: matched %.2f, its neighbour %.2f, matched one wins %.2f"%(c+1,x+1,y+1,S.H[fb]-S.H[fa],FF[c].index(fb)-FF[c].index(fa),len(L),len(TA),len(TB),*(v.mean(0) if len(v) else (0,0)),np.mean(v[:,0]>v[:,1]) if len(v) else 0))
    pickle.dump({c:[dict(id=t.id,h=t.h,seen=t.seen) for t in TT] for c,TT in AL.items()},open(K.OUT+"rt2.pkl","wb"));print("RT2DONE")
