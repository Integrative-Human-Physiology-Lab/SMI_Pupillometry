"""CONSENSUS TRACE from N independent stacks (Valentin's combine-the-frames idea; same principle as consensus skeletons of repeated neuron reconstructions).
RULES FIXED BEFORE SCORING (2026-12-25): R 3 px and 25 deg = 'same place' (the metric's own coverage definition), majority = more than half of the stacks, look-ahead G 12 px.
 candidates : every curve of every stack, in f531 coordinates
 presence   : a stack supports a point if one of its curves passes within R in the same direction. Stacks where the point is masked (sparkle) do not vote
 join vote  : among stacks supporting BOTH points G px before and after s: FOR = one curve passes both; AGAINST = the curves there go on elsewhere; a curve that merely ENDS inside the
              window abstains (a break is not evidence for another path; changed after the known-answer test, before any scoring). A candidate is cut where presence is not a
              majority, or FOR <= AGAINST, or FOR < 25 % of the stacks that see both sides
 selection  : longest supported piece first; what is already covered by an accepted piece is removed from the others; pieces < 20 px dropped
 position   : mean perpendicular offset of the supporting curves, smoothed 9 px, two passes
usage as module: consensus(list of curve lists, masks or None) -> list of dict(P, n support, votes)"""
from gc_metric import *
from scipy.spatial import cKDTree
R_,COS,G_=3.,np.cos(np.radians(25)),12
class Stack:
    def __init__(s,curves,mask=None):
        s.P=np.concatenate(curves); s.T=np.concatenate([tang(c) for c in curves]); s.id=np.concatenate([np.full(len(c),i) for i,c in enumerate(curves)]); s.tr=cKDTree(s.P); s.mask=mask; s.n=len(curves); s.E=np.array([[c[0],c[-1]] for c in curves])
    def cover(s,P,t):
        """per point: dict curve id -> signed perpendicular offset of the nearest aligned point"""
        nb=s.tr.query_ball_point(P,R_+.5); L=[len(a) for a in nb]; i=np.repeat(np.arange(len(P)),L); j=np.concatenate([np.asarray(a,int) for a in nb]) if sum(L) else np.zeros(0,int); v=s.P[j]-P[i]; nn=np.stack([-t[:,1],t[:,0]],1); d=np.linalg.norm(v,axis=1); ok=(np.abs((s.T[j]*t[i]).sum(1))>COS)&(d<=R_); i,j,d,v=i[ok],j[ok],d[ok],v[ok]
        ids=np.unique(s.id[j]); D=np.full((len(ids),len(P)),np.nan); 
        if len(ids): k=np.searchsorted(ids,s.id[j]); o=np.argsort(-d); D[k[o],i[o]]=(v[o]*nn[i[o]]).sum(1)
        ok=np.ones(len(P),bool)
        if s.mask is not None: q=np.round(P).astype(int); ok=s.mask[q[:,1].clip(0,s.mask.shape[0]-1),q[:,0].clip(0,s.mask.shape[1]-1)]
        s.last=ids; return D,ok
def support(P,S):
    t=tang(P); n=len(P); g=min(G_,max(n//2-1,1)); pres=np.zeros(n); vote=np.zeros(n); both=np.zeros(n); one=np.zeros(n); ag=np.zeros(n); ix=np.arange(n); a=np.clip(np.arange(n)-g,0,n-1); b=np.clip(np.arange(n)+g,0,n-1); off=[]
    for s in S:
        D,ok=s.cover(P,t); c=~np.isnan(D); any_=c.any(0) if len(D) else np.zeros(n,bool); pres+=any_; vote+=ok|any_; bo=any_[a]&any_[b]; both+=bo; 
        if len(D):
            f=bo&(c[:,a]&c[:,b]).any(0); one+=f; w=np.zeros_like(c); de=np.linalg.norm(s.E[s.last][:,:,None]-P[None,None],axis=3); k_=de.argmin(2); dm=de.min(2)
            for e in (0,1): w|=(np.abs(ix[None]-k_[:,e:e+1])<=g+3)&(dm[:,e:e+1]<=R_+2)
            ag+=bo&~f&~((c[:,a]|c[:,b])&w).any(0)
        if len(D): k=c.sum(1).argsort()[::-1]; o=np.full(n,np.nan); [np.copyto(o,D[m],where=np.isnan(o)&c[m]) for m in k]; off.append(o)      # offset of the curve that follows P longest
    return pres,vote,one,both,ag,off
def consensus(sets,masks=None,minlen=20):
    S=[Stack(c,None if masks is None else m) for c,m in zip(sets,masks or [None]*len(sets))]; N=len(S); pieces=[]
    for cs in sets:
        for P in cs:
            if len(P)<minlen: continue
            p,v,o,b,g,_=support(P,S); ok=(p>v/2)&(((o>g)&(o>=.25*b))|(b==0)); e=np.flatnonzero(np.diff(np.r_[0,ok.astype(int),0]))
            for i,j in zip(e[::2],e[1::2]):
                if j-i>=minlen: pieces.append((j-i,P[i:j]))
    pieces.sort(key=lambda a:-a[0]); acc=[]; M=None
    for _,P in pieces:
        if acc:
            t=tang(P); d,k=M.query(P,k=min(6,M.n)); al=(np.abs((AT[k]*t[:,None]).sum(2))>COS)&(d<=R_); free=~al.any(1); e=np.flatnonzero(np.diff(np.r_[0,free.astype(int),0])); r=[(j-i,i,j) for i,j in zip(e[::2],e[1::2])]
            if not r: continue
            l,i,j=max(r)
            if l<minlen: continue
            P=P[i:j]
        acc.append(P); AP=np.concatenate(acc); AT=np.concatenate([tang(q) for q in acc]); M=cKDTree(AP)
    out=[]
    for P in acc:
        Q=P.copy(); ns=0
        for _ in range(2):
            p,v,o,b,g,off=support(Q,S); w=np.array(off); ns=(~np.isnan(w)).sum(0); m=np.where(ns>0,np.nansum(w,0)/np.maximum(ns,1),0.); m=cv2.blur(np.pad(m,4,mode="edge")[None].astype(np.float32),(9,1))[0][4:-4]; t=tang(Q); Q=resample(Q+m[:,None]*np.stack([-t[:,1],t[:,0]],1))
        out.append(dict(P=Q,n=float(np.median(ns)),N=N,presence=float(np.median(p/np.maximum(v,1)))))
    return out
