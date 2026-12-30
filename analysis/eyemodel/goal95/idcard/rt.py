"""standard real-time tracker (Valentin: "tracking objects using Kalman filters...standard robotics application"). no pictures, only the lines the detector already found.
per frame: 1 PREDICT: shared movement (lid line + last slide/stretch/lean, a few motion models as starts), 2 MATCH: tracks laid on the found lines (scan matching: nearest line of similar direction, narrowing gate), the start with most agreement wins, 3 CORRECT: per track a Kalman filter on across + turn (along a line nothing can be measured: it only follows the others), 4 no match -> coast on the prediction.
fragments are pieces: a found line may be another part of the same lash, so distance is measured ACROSS the line only.
check: 30 % of the found lines of every frame are hidden from the tracker."""
import lash_strip as S,numpy as np,pickle,time,sys
from scipy.spatial import cKDTree
import os,json
K=S.K;LOW={0:30,1:21,2:49,4:35};ST={**LOW,3:40}
if os.path.exists('low.json'):LOW={int(k):v for k,v in json.load(open('low.json')).items()};LOW={k:v for k,v in LOW.items() if k not in json.load(open('exclude.json'))} if os.path.exists('exclude.json') else LOW;ST=dict(LOW)
FF={c:[f for q,f in S.FR if q==c] for c in ST};NP=8
PL={f:np.polyfit(np.arange(787),K.TOP[f][:787],1) for f in S.C}
def res(p,n):s=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))];t=np.linspace(0,s[-1],n);return np.c_[np.interp(t,s,p[:,0]),np.interp(t,s,p[:,1])]
def dirs(P):t=np.gradient(P,axis=-2);return t/(np.linalg.norm(t,axis=-1,keepdims=True)+1e-9)
hid={f:np.random.default_rng(f).random(len(S.C[f]))<.3 for f in S.C}
def found(f):
    L=[res(c["pts"],max(4,int(c["L"]/5))) for c,h in zip(S.C[f],hid[f]) if not h]
    if not L:return None
    return np.concatenate(L),np.concatenate([dirs(q) for q in L]),np.concatenate([np.full(len(q),i) for i,q in enumerate(L)])
def mv(a,b,z):          # slide, log stretch, lean: lid line of a on lid line of b
    pa,pb=PL[a],PL[b];M=np.array([[1-z[2]*pa[0],z[2],z[0]-z[2]*pa[1]],[0,0,0.],[0,0,1]]);y=np.exp(z[1]);M[1]=pb[0]*M[0]+np.array([-y*pa[0],y,-y*pa[1]+pb[1]]);return M
def ap(M,P):return P@M[:2,:2].T+M[:2,2]
def lay(P,D,M0,w,gates=(30,22,15,10,7,5)):
    X,T,_,kd=D;M=M0.copy();c=P.reshape(-1,2).mean(0);W=np.repeat(w,NP)
    for g in gates:
        Q=ap(M,P);t=dirs(Q).reshape(-1,2);q=Q.reshape(-1,2);d,i=kd.query(q,k=3);v=np.abs((T[i]*t[:,None]).sum(-1));cs=d+40*(1-v);j=cs.argmin(1);r=np.arange(len(q));i=i[r,j];v=v[r,j];n=np.c_[-T[i][:,1],T[i][:,0]];e=((X[i]-q)*n).sum(1);dd=d[r,j];k=(dd<g*1.6)&(np.abs(e)<g)&(v>(.8 if g>12 else .92))
        if k.sum()<20:return M,0.
        o=(q-q.mean(0))/100.;A=np.c_[n[:,:1]*o,n[:,:1],n[:,1:]*o,n[:,1:]][k];ww=np.sqrt(W[k]*np.exp(-e[k]**2/(2*(g*.6)**2)));R=np.diag([.6,.6,.12,.6,.6,.12])*2.;x=np.linalg.lstsq(np.r_[A*ww[:,None],R],np.r_[e[k]*ww,np.zeros(6)],rcond=None)[0];s=q.mean(0);L=np.array([[1+x[0]/100,x[1]/100],[x[3]/100,1+x[4]/100]]);I=np.eye(3);I[:2,:2]=L;I[:2,2]=s+x[[2,5]]-L@s;M=I@M
    Q=ap(M,P);t=dirs(Q).reshape(-1,2);q=Q.reshape(-1,2);d,i=kd.query(q);v=np.abs((T[i]*t).sum(1));return M,float((W*np.exp(-d**2/18)*(v>.92)).sum()/W.sum())
def track(seq):
    f0=seq[0];P=np.array([res(c["pts"],NP) for c,h in zip(S.C[f0],hid[f0]) if not h]);n=len(P);x=np.zeros((n,4));C=np.tile(np.diag([1,.02,1,.02])**2.,(n,1,1));F=np.eye(4);F[0,2]=F[1,3]=.7;F[2,2]=F[3,3]=.6;Q=np.diag([1.,.02,1.,.015])**2;H=np.eye(2,4);w=np.ones(n);out={f0:P};hit={f0:np.ones(n,bool)};z=np.zeros(3);sc={f0:1.};ms=[]
    for a,f in zip(seq,seq[1:]):
        D=found(f);t0=time.perf_counter();dh=S.H[f]-S.H[a]
        if D is None:D=(np.zeros((1,2)),np.array([[1.,0]]),np.zeros(1,int))
        D=(*D,cKDTree(D[0]));Z=[z,z*0,z*.5]            # constant speed | rides the lid line | half
        if abs(dh)>12:Z+=[np.array([s,-dh/400*e,l]) for s in(-25,0,25) for e in(0,1.) for l in(-.25,0,.25)]
        else:Z+=[np.array([s,0,0]) for s in(-9,9)]
        B=[(lambda r:(r[1]-.0006*np.hypot(*(r[0][:2,2]-mv(a,f,z)[:2,2]))*0-.0004*abs(q[0]-z[0]),r[0]))(lay(P,D,mv(a,f,q),w)) for q in Z];s,M=max(B,key=lambda q:q[0])
        if s<.12:M=mv(a,f,z*.7)
        else:                                           # read slide, stretch, lean back from the winner
            pa,pb=PL[a],PL[f];c=np.array([393.,np.polyval(pa,393.)]);d=np.array([393.,c[1]+100]);u,v=ap(M,np.array([c,d]));z=np.array([u[0]-c[0],np.log(np.clip((v[1]-np.polyval(pb,v[0])-(u[1]-np.polyval(pb,u[0])))/100,.4,2.5)),np.clip((v[0]-u[0])/100,-1,1)])
        P=ap(M,P);sc[f]=s;h=np.zeros(n,bool);X,T,I,kd=D;t=dirs(P);Pn=[]
        for i in range(n):
            xp=F@x[i];Cp=F@C[i]@F.T+Q;m=P[i].mean(0);th=np.arctan2(*(P[i][-1]-P[i][0])[::-1]);nn=np.array([-np.sin(th),np.cos(th)]);R=np.array([[np.cos(xp[1]),-np.sin(xp[1])],[np.sin(xp[1]),np.cos(xp[1])]]);q=(P[i]-m)@R.T+m+nn*xp[0];d,j=kd.query(q);v=np.abs((T[j]*dirs(q)).sum(1));e=((X[j]-q)@nn);k=(d<9)&(v>.93)&(np.abs(e)<3*np.sqrt(Cp[0,0]+2.))
            if k.sum()>=NP//2:
                k&=I[j]==np.bincount(I[j][k]).argmax();s_=((q-m)@np.array([np.cos(th),np.sin(th)]));o=0.,0.
                if k.sum()>=3:g=np.polyfit(s_[k],e[k],1) if np.ptp(s_[k])>12 else np.array([0,e[k].mean()]);y=np.array([g[1],np.arctan(g[0])]);G=Cp@H.T@np.linalg.inv(H@Cp@H.T+np.diag([1.5,.05])**2);dx=G@y;xp=xp+dx;Cp=(np.eye(4)-G@H)@Cp;h[i]=True;q=(q-m)@np.array([[np.cos(dx[1]),-np.sin(dx[1])],[np.sin(dx[1]),np.cos(dx[1])]]).T+m+nn*dx[0]
            Pn.append(q);x[i]=np.r_[0,0,xp[2:]];C[i]=Cp
        P=np.array(Pn);w=np.where(h,np.minimum(w+.3,1),np.maximum(w*.8,.15));out[f]=P;hit[f]=h;ms.append((time.perf_counter()-t0)*1e3)
    return out,hit,sc,ms
def hidden(f,P,sh=0):   # share of the hidden lines' length covered by the tracks
    L=[res(c["pts"],12) for c,h in zip(S.C[f],hid[f]) if h]
    if not L:return np.nan
    Q=np.concatenate([res(p,40) for p in P])+[sh,0];T=np.concatenate([dirs(res(p,40)) for p in P]);d,i=cKDTree(Q).query(np.concatenate(L));v=np.abs((T[i]*np.concatenate([dirs(q) for q in L])).sum(1));return ((d<5)&(v>.93)).mean()
SH=(-36,-28,-20,20,28,36);N=["1","2-3","4-6","7-10","11+"]
def tab(get,cl):
    g={}
    for c in cl:
        for i,f in enumerate(FF[c]):
            d=abs(i-ST[c])
            if d and hid[f].any():P=get(c,f);g.setdefault(0 if d<=1 else 1 if d<=3 else 2 if d<=6 else 3 if d<=10 else 4,{}).setdefault(c,[]).append((hidden(f,P),np.mean([hidden(f,P,s) for s in SH])))
    return " | ".join("%s: %.2f (%.2f)"%(N[b],*np.nanmean([np.nanmean(v,0) for v in g[b].values()],0)) for b in sorted(g))
def back(get):
    o=[]
    for c,t in LOW.items():
        F=FF[c]
        for a in F[:t-3]:
            for b in F[t+4:]:
                if abs(S.H[a]-S.H[b])<8 and S.H[F[t]]-S.H[a]>60:
                    (A,ha),(B,hb)=get(c,a),get(c,b);A,B=[np.array([K.touv(f,q) for q in P]) for f,P in((a,A),(b,B))];E=np.array([[np.hypot(*(x-y).T).mean() for y in A] for x in B]);o+=[(E[i,i]<10,E[i].argmin()==i) for i in np.where(ha&hb)[0]]
    return (len(o),*np.mean(o,0)) if o else (0,0,0)
if __name__=="__main__":
    R={};ms=[]
    for c,t in ST.items():
        A=track(FF[c][t:]);B=track(FF[c][t::-1]);R[c]={k:({**A[k],**B[k]}) for k in(0,1,2)};ms+=A[3]+B[3]
    pickle.dump(R,open(K.OUT+"rt.pkl","wb"));print("time per frame: median %.0f ms, worst %.0f ms (video gives 33 ms)"%(np.median(ms),max(ms)));f=[f for q in FF.values() for f in q];print("hidden lines covered by the tracks (tracks moved sideways), frames from the start")
    g=lambda c,f:R[c][0][f];print("  REAL-TIME, four blinks     ",tab(g,list(LOW)));[print("     clip %d"%(c+1),tab(g,[c]),"| matched per frame %.2f"%np.mean([R[c][1][f].mean() for f in FF[c]])) for c in ST]
    BP={q[0]:q[3] for q in pickle.load(open(K.OUT+"band.pkl","rb")) if q[2]};print("  picture search, one guess  ",tab(lambda c,f:np.array([K.toxy(f,q) for q in BP[c][f][0]]),list(LOW)));print("  the lines the tracker was given, same frame (ceiling) ",tab(lambda c,f:[res(k["pts"],NP) for k,h in zip(S.C[f],hid[f]) if not h],list(LOW)))
    print("through the blink, matched on both ends: %d cases, back in place %.2f, own place nearest %.2f"%back(lambda c,f:(R[c][0][f],R[c][1][f])));print("RTDONE")
