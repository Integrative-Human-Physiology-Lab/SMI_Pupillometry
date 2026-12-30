"""tracking with several versions kept alive (Valentin: "get the tracking and kalman filter working", "we should have several models to choose from", keep all versions). detection unchanged: fragments of strand_trace from the lowest-lid frame, moved as pieces, no roots assumed.
1 band: for every frame, candidate moves from each of the last 4 frames (several per pair, so a blurred frame can be skipped); a version of the whole path scores by how well its picture agrees with ALL last 4 frames; the best 14 versions stay alive; later frames decide.
2 fragment: Kalman filter (slide along, across, turn; position + speed) beside the band, measured by its picture strip; run forward, then smoothed backward (RTS).
the lines found in each frame are never used here: they are the check."""
import band as BD,lash_strip as S,numpy as np,cv2,pickle,sys
from concurrent.futures import ProcessPoolExecutor
K=S.K;LOW={0:30,1:21,2:49,4:35};FF={c:[f for q,f in S.FR if q==c] for c in(0,1,2,3,4)};q4=4;_s={}
H3=lambda M:np.vstack([M,[0,0,1]])
def small(f):
    if f not in _s:
        A,m,t=BD.band(f);s=(A.shape[1]//q4,A.shape[0]//q4);_s[f]=(cv2.resize(A,s,interpolation=cv2.INTER_AREA),cv2.resize(m,s,interpolation=cv2.INTER_NEAREST),np.polyfit(np.arange(787),t,1),t)
    return _s[f]
def agree(a,b,M):       # picture of a moved by M against b, quarter size
    A,ma,*_=small(a);B,mb,*_=small(b);W=M[:2].copy();W[:,2]=(M[:2,:2]@np.full(2,(q4-1)/2)+M[:2,2]-(q4-1)/2)/q4;s=A.shape[::-1];w=cv2.warpAffine(A,W,s,flags=cv2.INTER_LINEAR);m=(cv2.warpAffine(ma,W,s,flags=cv2.INTER_NEAREST)&mb)>0;n=m.sum()
    if n<2500:return -.2
    x=w[m];y=B[m];x=x-x.mean();y=y-y.mean();return float((x@y)/np.sqrt((x@x)*(y@y)+1e-9))
def cands(ab):          # several distinct moves a -> b
    a,b=ab;cv2.setNumThreads(1);A,ma,pa,ta=small(a);B,mb,pb,tb=small(b);g=abs(FI[b]-FI[a]);dh=abs(S.H[b]-S.H[a]);wide=30+min(dh,220)*.45;r=[]
    for dx in np.arange(-wide,wide+1,7):
        for sy in((.88,1.,1.14) if dh<15 else (.6,.72,.86,1.,1.17,1.38,1.62)):
            for sh in((-.12,0,.12) if dh<15 else (-.75,-.55,-.38,-.24,-.12,0,.12,.24,.38,.55,.75)):
                M=np.array([[1-sh*pa[0],sh,dx-sh*pa[1]],[0,0,0.]]);M[1]=pb[0]*M[0]+np.array([-sy*pa[0],sy,-sy*pa[1]+pb[1]]);r.append(M)
    v=np.array([agree(a,b,M) for M in r]);o=[];sg=np.array([[100.,850],[650.,750],[400.,900]])
    for i in np.argsort(-v)[:60]:
        p=sg@r[i][:,:2].T+r[i][:,2]
        if all(np.abs(p-q).max()>12 for *_,q in o):o.append((v[i],r[i],p))
        if len(o)>=8:break
    R=[]
    FA,_,_=BD.band(a);FB,mB,_=BD.band(b)
    for z,M,_ in o:
        try:
            W=cv2.findTransformECC(cv2.GaussianBlur(FB,(0,0),1.5),cv2.GaussianBlur(FA,(0,0),1.5),cv2.invertAffineTransform(M).astype(np.float32),cv2.MOTION_AFFINE,(3,40,1e-5),mB,5)[1];N=cv2.invertAffineTransform(W).astype(float);y=agree(a,b,N)
            if y>z:z,M=y,N
        except cv2.error:pass
        p=sg@M[:,:2].T+M[:,2]
        if all(np.abs(p-q).max()>6 for *_,q in R):R.append((z,M,p))
    return ab,[(z,M) for z,M,_ in sorted(R,key=lambda q:-q[0])[:5]]
FI={f:i for i,(c,f) in enumerate(S.FR)}
def linefit(f0,f,X):    # lash line of f0 moved by X against the lash line of f (px, jitter of ~5 allowed)
    t0,t=small(f0)[3],small(f)[3];x=np.arange(20,770,50);p=np.c_[x,t0[x]]@X[:2,:2].T+X[:2,2];k=(p[:,0]>0)&(p[:,0]<786);return np.median(np.abs(np.interp(p[k,0],np.arange(787),t)-p[k,1])) if k.sum()>3 else 60
def path(seq,C,beam=14,back=4):
    V=[(0.,{seq[0]:np.eye(3)})];log={}
    for i in range(1,len(seq)):
        f=seq[i];N=[]
        for sc,X in V:
            for a in seq[max(0,i-back):i]:
                for z,M in C.get((a,f),[]):N.append((sc,X,H3(M)@X[a],z))
        N.sort(key=lambda q:-(q[0]+q[3]));o=[]
        sg=np.array([[100.,850,1],[650.,750,1],[400.,900,1]]).T
        for sc,X,Y,z in N[:170]:
            fr=seq[max(0,i-back):i];g=np.mean([agree(a,f,Y@np.linalg.inv(X[a])) for a in fr]);far=seq[max(0,i-9)];g2=agree(far,f,Y@np.linalg.inv(X[far])) if i>back else g
            d=np.linalg.det(Y[:2,:2]);bad=.02*max(linefit(seq[0],f,Y)-6,0)+(1. if not .15<d<4 else 0);o.append((sc+.75*g+.25*max(g2,0)-bad,X,Y,g))
        o.sort(key=lambda q:-q[0]);k=[]
        for sc,X,Y,g in o:
            p=(Y@sg)[:2]
            if all(np.abs(p-q).max()>5 for *_,q in k):k.append((sc,X,Y,g,p))
            if len(k)>=beam:break
        V=[(sc,{**X,f:Y}) for sc,X,Y,g,p in k];log[f]=(k[0][3],len(k))
    return V,log
def flow(a,b,M):        # smooth leftover movement after M
    A,ma,_=BD.band(a);Bb,mb,_=BD.band(b);s=A.shape[::-1];w=cv2.warpAffine(A,M[:2],s);u=lambda v:np.clip(v*35+128,0,255).astype(np.uint8);f=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(u(w),u(Bb),None);m=(cv2.warpAffine(ma,M[:2],s)>0).astype(np.float32);k=cv2.GaussianBlur(m,(0,0),14)+1e-3
    return np.stack([cv2.GaussianBlur(np.clip(f[...,i],-16,16)*m,(0,0),14)/k for i in(0,1)],-1).astype(np.float32)
def fragments(seq,X,kal=True,smooth=True):
    f0=seq[0];P0=[S.resamp(c["pts"]) for c in S.C[f0]];n=len(P0);U0=[K.touv(f0,p) for p in P0]
    st=lambda f,p:S.strips(f,np.array([K.touv(f,q) for q in p]))[0]
    R=[st(f0,[p])[0] for p in P0];Fm=np.eye(6);Fm[0,3]=Fm[1,4]=Fm[2,5]=1;Fm[3:,3:]*=.7;Q=np.diag([1.2,.8,.02,1.,.6,.015])**2;x=np.zeros((n,6));Pk=np.tile(np.diag([.5,.5,.01,1,1,.02])**2,(n,1,1));out={f0:np.array(P0)};co={f0:np.ones(n)};his=[[(x[i].copy(),Pk[i].copy(),x[i].copy(),Pk[i].copy())] for i in range(n)];B={f0:np.array(P0)};rs=np.random.default_rng(0)
    def put(b,z):       # z = along the fragment, across, turn
        c=b.mean(0);t=b[-1]-b[0];t/=np.hypot(*t)+1e-6;nn=np.array([-t[1],t[0]]);a=z[...,2];ca,sa=np.cos(a)[...,None],np.sin(a)[...,None];d=b-c;return np.stack([c[0]+ca*d[:,0]-sa*d[:,1],c[1]+sa*d[:,0]+ca*d[:,1]],-1)+z[...,0][...,None,None]*t+z[...,1][...,None,None]*nn
    pv=f0
    for f in seq[1:]:
        M=X[f]@np.linalg.inv(X[pv]);fl=flow(pv,f,M);co[f]=np.zeros(n);b=np.array([(np.c_[q,np.ones(len(q))]@M.T)[:,:2] for q in B[pv]]);g=cv2.remap(fl,b[...,0].astype(np.float32),b[...,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);b=b+g;B[f]=b;o=[]
        for i in range(n):
            xp=Fm@x[i];Pp=Fm@Pk[i]@Fm.T+Q
            if not kal:o.append(b[i]);continue
            sd=np.minimum(np.sqrt(np.diag(Pp)[:3]),[7,5,.2]);z=xp[:3]+rs.normal(size=(140,3))*sd*1.6;z[0]=xp[:3];c=put(b[i],z);uv=np.array([K.touv(f,q) for q in c]);s,inn=S.strips(f,uv);v=S.ncc(s,R[i])*(inn>.7);l=v/.07-.5*(((z-xp[:3])/np.maximum(sd,1e-3))**2).sum(1);w=np.exp(l-l.max());w/=w.sum();m=w@z;V=(z-m).T@((z-m)*w[:,None])+np.diag([.8,.4,.01])**2;pk=v[l.argmax()];co[f][i]=pk
            if pk>.4:H=np.eye(3,6);G=Pp@H.T@np.linalg.inv(H@Pp@H.T+V/max(pk,.1));x[i]=xp+G@(m-xp[:3]);Pk[i]=(np.eye(6)-G@H)@Pp
            else:x[i]=xp;Pk[i]=Pp
            his[i].append((xp,Pp,x[i].copy(),Pk[i].copy()));q=put(b[i],x[i][:3]);o.append(q)
            if pk>.5:R[i]=.8*R[i]+.2*st(f,[q])[0]
        out[f]=np.array(o);pv=f
    if kal and smooth:
        for i in range(n):
            xs=his[i][-1][2]
            for j in range(len(seq)-2,0,-1):xp,Pp=his[i][j+1][:2];xf,Pf=his[i][j][2:];xs=xf+Pf@Fm.T@np.linalg.pinv(Pp)@(xs-xp);out[seq[j]][i]=put(B[seq[j]][i],xs[:3])
    return out,co
def job(a):
    c,t,d,C=a;cv2.setNumThreads(1);seq=FF[c][t:] if d>0 else FF[c][t::-1];V,log=path(seq,C);X=V[0][1];r={}
    for nm,k in(("band only",dict(kal=False)),("band + Kalman",dict(smooth=False)),("band + Kalman, smoothed",dict())):r[nm]=fragments(seq,X,**k)
    alt=[fragments(seq,v[1],kal=False)[0] for v in V[1:4]];return c,t,d,r,log,[v[0] for v in V],alt,X
SH=(-36,-28,-20,20,28,36)
if __name__=="__main__":
    ST={**LOW,3:40};J=[]
    for c,t in ST.items():
        for seq in(FF[c][t:],FF[c][t::-1]):J+=[(seq[j],seq[i]) for i in range(1,len(seq)) for j in range(max(0,i-4),i)]
    with ProcessPoolExecutor(11) as ex:
        C=dict(ex.map(cands,J,chunksize=4));pickle.dump(C,open(K.OUT+"cands.pkl","wb"));print("pairs",len(C),"moves kept per pair %.1f"%np.mean([len(v) for v in C.values()]),flush=True)
        RR=list(ex.map(job,[(c,t,d,C) for c,t in ST.items() for d in(1,-1)]))
    pickle.dump(RR,open(K.OUT+"track.pkl","wb"));N=["1","2-3","4-6","7-10","11+"]
    def tab(get,cl):
        g={}
        for c in cl:
            t=ST[c]
            for i,f in enumerate(FF[c]):
                d=abs(i-t)
                if d:U=[K.touv(f,q) for q in get(c,f)];g.setdefault(0 if d<=1 else 1 if d<=3 else 2 if d<=6 else 3 if d<=10 else 4,{}).setdefault(c,[]).append((S.online(f,U).mean(),np.mean([S.online(f,U,s).mean() for s in SH])))
        return " | ".join("%s: %.2f (%.2f)"%(N[b],*np.mean([np.mean(v,0) for v in g[b].values()],0)) for b in sorted(g))
    D={(c,nm):{} for c in ST for nm in("band only","band + Kalman","band + Kalman, smoothed")}
    for c,t,d,r,*_ in RR:
        for nm in r:D[c,nm].update(r[nm][0])
    for cl,ti in((list(LOW),"FOUR BLINKS, from the lowest lid"),([3],"clip 4, no blink")):
        print("\n"+ti)
        for nm in("band only","band + Kalman","band + Kalman, smoothed"):print("  %-26s"%nm,tab(lambda c,f:D[c,nm][f],cl))
    BP={q[0]:q[3] for q in pickle.load(open(K.OUT+"band.pkl","rb")) if q[2]};print("  %-26s"%"before (one guess)",tab(lambda c,f:[K.toxy(f,q) for q in BP[c][f][0]],list(LOW)),"[four blinks]")
    for nm in("band only","band + Kalman, smoothed"):
        bk=[]
        for c,t in LOW.items():
            F=FF[c]
            for a in F[:t-3]:
                for b in F[t+4:]:
                    if abs(S.H[a]-S.H[b])<8 and S.H[F[t]]-S.H[a]>60:
                        A,B=[np.array([K.touv(f,q) for q in D[c,nm][f]]) for f in(a,b)];E=np.array([[np.hypot(*(x-y).T).mean() for y in A] for x in B]);k=(S.online(a,A)>.6)&(S.online(b,B)>.6);bk+=[(c,E[i,i]<8,E[i].argmin()==i,E[i,i]) for i in np.where(k)[0]]
        q=np.array(bk,float).reshape(-1,4);print("through the blink [%s], both ends on a line: %d cases, back within 8 px %.2f, own place nearest %.2f, median miss %.0f px"%(nm,len(q),*(q[:,1:3].mean(0) if len(q) else (0,0)),np.median(q[:,3]) if len(q) else 0))
    for c,t,d,r,log,sc,alt,X in RR:print("clip",c+1,"forward" if d>0 else "back","picture agreement by frame"," ".join("%.2f"%log[f][0] for f in list(log)[:14]))
    print("TRACKDONE")
