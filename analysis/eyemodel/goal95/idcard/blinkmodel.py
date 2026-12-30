"""lid motion model for the Kalman tracker in the fast lid part. leave one blink out.
learned: slide / log stretch / lean against lid height, closing and opening apart, from the GPU paths of the OTHER blinks (those paths are themselves only a guess, not truth).
measured: lean from the direction of the lines found in the two frames, by place along the lid; nothing learned."""
import rt3,rt2,rt,lash_strip as S,numpy as np,pickle
from concurrent.futures import ProcessPoolExecutor
K=S.K;FF=rt.FF;G={}
for c,t,d,V,log in pickle.load(open(K.OUT+"gpaths.pkl","rb")):G.setdefault(c,{}).update(V[0][1])
def par(M,a,f):
    pa,pb=rt.PL[a],rt.PL[f];c0=np.array([393.,np.polyval(pa,393.)]);u,v=rt.ap(M,np.array([c0,c0+[0,100]]));return np.array([u[0]-c0[0],np.log(np.clip((v[1]-np.polyval(pb,v[0])-(u[1]-np.polyval(pb,u[0])))/100,.4,2.5)),np.clip((v[0]-u[0])/100,-1.5,1.5)])
def data(c):
    t=rt.LOW[c];F=FF[c];return [(int(i>t),(S.H[f]-S.H[F[t]])/400,par(G[c][f]@np.linalg.inv(G[c][F[t]]),F[t],f)) for i,f in enumerate(F) if f in G[c] and i!=t]
def learn(cs):
    o={}
    for ph in(0,1):
        R=[r for c in cs for r in data(c) if r[0]==ph];x=np.array([r[1] for r in R]);Y=np.array([r[2] for r in R]);A=np.c_[x,x*x];W=np.ones(len(x))
        for _ in range(15):B=np.linalg.solve((A*W[:,None]).T@A+.02*np.eye(2),(A*W[:,None]).T@Y);e=np.abs((Y-A@B)/[15,.15,.15]).max(1);W=1/(1+e**2)
        o[ph]=B
    return o
LE={}
def lean(f):            # dx/dy of the found lines by place along the lid
    if f not in LE:
        r=[]
        for q in S.C[f]:
            p=np.asarray(q["pts"],float);d=p[-1]-p[0]
            if abs(d[1])>12:r.append((p[:,0].mean(),d[0]/d[1],np.hypot(*d)))
        r=np.array(r).reshape(-1,3);LE[f]=r
    return LE[f]
def dlean(a,f):
    A,B=lean(a),lean(f);v=[]
    for u in range(80,760,40):
        g=[]
        for R in(A,B):
            w=np.exp(-((R[:,0]-u)/60)**2/2)*R[:,2] if len(R) else np.zeros(0)
            if w.sum()<25:break
            o=np.argsort(R[:,1]);cw=np.cumsum(w[o]);g.append(R[o[np.searchsorted(cw,cw[-1]/2)],1])
        if len(g)==2:v.append(g[1]-g[0])
    return float(np.clip(np.median(v),-1,1)) if len(v)>3 else 0.
def maker(c,kind):
    L=learn([k for k in rt.LOW if k!=c]);t=rt.LOW[c];F=FF[c];low=F[t]
    def f_(a,f):
        ph=int(S.H[f]<S.H[a]);z=lambda g:np.array([(S.H[g]-S.H[low])/400,((S.H[g]-S.H[low])/400)**2])@L[ph];m=[]
        if "L" in kind:X=lambda g:rt.mv(low,g,z(g));m+=[X(f)@np.linalg.inv(X(a))]
        if "M" in kind:dl=dlean(a,f);m+=[rt.mv(a,f,np.array([u,0,dl])) for u in(-15,0,15)]
        if "L" in kind and "M" in kind:q=z(f)-z(a);m+=[rt.mv(a,f,np.array([q[0],q[1],dlean(a,f)]))]
        return m
    return f_
KD={"no lid model (now)":dict(),"learned":dict(k="L",grid=False),"measured lean":dict(k="M",grid=False),"learned + measured":dict(k="LM",grid=False),"all models + search":dict(k="LM",grid=True)}
def job(a):
    n,c=a;o=dict(KD[n]);k=o.pop("k",None);dr={f:{i for i,h in enumerate(rt.hid[f]) if h} for f in FF[c]};TT,ms=rt3.run(c,dr,models=maker(c,k) if k else None,**o);F=FF[c];h=[]
    for i,f in enumerate(F):
        if i and abs(S.H[f]-S.H[F[i-1]])>rt2.FAST and rt.hid[f].any():
            P=[x.h[f] for x in TT if f in x.h and i-F.index(min(x.h))>=3 and sum(g<=f and g>f-12 for g in x.seen)>=2]
            if len(P)>=5:h.append((rt.hidden(f,P),np.mean([rt.hidden(f,P,s) for s in rt.SH])))
    t=rt.LOW[c];q=[]
    for x in TT:
        b=[(abs(S.H[a]-S.H[e]),a,e) for a in x.seen if F.index(a)<t-3 for e in x.seen if F.index(e)>t+3 and abs(S.H[a]-S.H[e])<12 and S.H[F[t]]-S.H[a]>60]
        if not b:continue
        _,a_,e=min(b);o_=[y for y in TT if y is not x and a_ in y.h]
        if not o_:continue
        y=min(o_,key=lambda y:np.hypot(*(y.h[a_].mean(0)-x.h[a_].mean(0))));s=rt2.strip(e,x.h[e]);q.append((abs(rt3.pair(K.touv(a_,x.h[a_]),K.touv(e,x.h[e]))[0]),(s*rt2.strip(a_,x.h[a_])).mean(),(s*rt2.strip(a_,y.h[a_])).mean()))
    T2,_=rt3.run(c,models=maker(c,k) if k else None,**o);return n,c,np.array(h).reshape(-1,2),np.array(q).reshape(-1,3),[dict(id=x.id,h=x.h,seen=x.seen,maybe=x.old,back=x.back) for x in T2]
if __name__=="__main__":
    with ProcessPoolExecutor(8) as ex:R=list(ex.map(job,[(n,c) for n in KD for c in rt.LOW]))
    for n in KD:
        r=[x for x in R if x[0]==n];h=np.concatenate([x[2] for x in r]);q=np.concatenate([x[3] for x in r]);print("%-22s fast frames, hidden lines covered: "%n+" ".join("clip %d %.2f (%.2f)"%(x[1]+1,*x[2].mean(0)) if len(x[2]) else "clip %d -"%(x[1]+1) for x in r)+" | all %.2f (sideways %.2f) || seen both sides of the blink %d, back within 8 px %.2f, picture says itself not neighbour %.2f"%(*h.mean(0),len(q),np.mean(q[:,0]<8) if len(q) else 0,np.mean(q[:,1]>q[:,2]) if len(q) else 0))
    for c in rt.LOW:print("clip",c+1,"learned path against the held-out GPU path, median error slide %.0f px, stretch %.2f, lean %.2f"%tuple(np.median([np.abs(np.array([x,x*x])@learn([k for k in rt.LOW if k!=c])[p]-z) for p,x,z in data(c)],0)))
    pickle.dump({(n,c):T for n,c,_,_,T in R},open(K.OUT+"blinkmodel.pkl","wb"));print("BMDONE")
