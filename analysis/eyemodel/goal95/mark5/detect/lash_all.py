# #133: the K/T method on ALL lashes, no hand-placed points, any frame.
# 1 line up neighbour frames (page tracking field) and average picture + networks. 2 graph of every dark line. 3 a lash = start at an upper end and walk down; at every branch every continuation that does not turn sharply is another version; every branch point and end is a possible end; small gaps may be jumped if the direction fits. 4 a version is dropped only if the frames NOT used in the average do not show its last part.
import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2,views as V
from linegraph import ridge,hyst,skeletonize,remove_small_objects,label,convolve,sg
IX={f:i for i,(c,f) in enumerate(V.L)};CL={f:c for c,f in V.L};y_,x_=np.mgrid[0:1080,0:787].astype(np.float32);I={}
def rd(p):
    if p not in I:
        if len(I)>150:I.clear()
        I[p]=cv2.imread(p,0)[:,:787].astype(np.float32)
    return I[p]
def fld(f,h):
    if f==h:return x_,y_
    i,j=IX[f],IX[h]
    if not(V.G["state"][i] and V.G["state"][j]):return None
    a,b=V.field(2*i+1,x_+900,y_);u,v=V.field(2*j,a,b);return (u-900).astype(np.float32),v.astype(np.float32)
def see(f,h,m,n):return cv2.remap(rd(f"{n}/{h}.png"),m[0],m[1],1,borderMode=cv2.BORDER_REPLICATE)
def stack(f,off):
    o=[[],[],[]]
    for d in off:
        h=f+d
        if CL.get(h)!=CL[f]:continue
        m=fld(f,h)
        if m is None:continue
        for q,n in zip(o,("f","v/ucs","v/lashnet2")):q.append(see(f,h,m,n))
    return [np.mean(q,0) for q in o]+[len(o[0])] if o[0] else None
LB={}
def lidband(f):               # upper lid border of this frame, lower lid line of the clip
    c=CL[f]
    if c not in LB:
        from sd_final import lids,lower
        ids=[h for h in CL if CL[h]==c];q=[lids(rd(f"f/{h}.png").astype(np.uint8)) for h in ids];LB[c]=({h:cv2.GaussianBlur(np.minimum.reduce([a]).astype(np.float32)[None],(0,0),25)[0] for h,(a,_) in zip(ids,q)},lower(q)[0])
    return LB[c][0][f],LB[c][1]
def nrm(r,m):return np.clip(r/max(np.percentile(r[m],97),1e-3),0,1)
def evidence(f,off):
    s=stack(f,off)
    if s is None:s=[rd(f"f/{f}.png"),rd(f"v/ucs/{f}.png"),rd(f"v/lashnet2/{f}.png"),1]
    A,U,N,n=s;up,low=lidband(f);y=y_;gap=np.median((low-up)[350:]);lo=low-25 if gap>110 else np.maximum(low-25,up+330);zone=(y>up[None]-55)&(y<lo[None]);z=(((U>40)|(N>40))&zone).astype(np.uint8);k,L,S,_=cv2.connectedComponentsWithStats(cv2.dilate(z,np.ones((15,15))))
    if k<2:return None
    ok=np.zeros(k,bool);ok[1:]=S[1:,4]>1500;band=(cv2.dilate(ok[L].astype(np.uint8),np.ones((31,31)))>0)&zone;dk=(A<150)&~(cv2.dilate((A>215).astype(np.uint8),np.ones((9,9)))>0);m=band&dk
    if m.sum()<500:return None
    E=(nrm(ridge(A),m)+nrm(ridge(150-np.clip(U,0,255)*150/255),m)+nrm(ridge(150-np.clip(N*1.6,0,255)*150/255),m))/3
    return np.where(m,E,0).astype(np.float32),A,n,band
def pieces(e):
    m=remove_small_objects(hyst(cv2.GaussianBlur(e,(0,0),.7),.14,.32),40);sk=skeletonize(m);nb=convolve(sk.astype(int),np.ones((3,3)),mode="constant")*sk-sk;J=sk&(nb>=3);jl,nj=label(cv2.dilate(J.astype(np.uint8),np.ones((3,3)))&sk,np.ones((3,3)));lb,n=label(sk&(jl==0),np.ones((3,3)));Y,X=np.nonzero(jl);c={j:np.array([X[jl[Y,X]==j].mean(),Y[jl[Y,X]==j].mean()]) for j in range(1,nj+1)};S=[]
    Y,X=np.nonzero(lb);o=np.argsort(lb[Y,X],kind="stable");Y,X=Y[o],X[o];cut=np.searchsorted(lb[Y,X],np.arange(1,n+2))
    for i in range(n):
        P=np.c_[X[cut[i]:cut[i+1]],Y[cut[i]:cut[i+1]]]
        if len(P)<3:continue
        D=np.abs(P[:,None]-P[None]).max(2);d=(D==1).sum(1);s=int(np.where(d<=1)[0][0]) if (d<=1).any() else 0;q=[s];left=np.ones(len(P),bool);left[s]=0
        while left.any():
            r=np.hypot(*(P-P[q[-1]]).T);r[~left]=1e9;j=int(r.argmin())
            if r[j]>2.9:break
            q.append(j);left[j]=0
        Q=P[q].astype(float);en=[]
        for a in(Q[0],Q[-1]):y,x=int(a[1]),int(a[0]);w=jl[max(y-2,0):y+3,max(x-2,0):x+3];w=w[w>0];en.append(int(np.bincount(w).argmax()) if len(w) else 0)
        q=np.vstack(([c[en[0]][None]] if en[0] else [])+[Q]+([c[en[1]][None]] if en[1] else []));L=np.hypot(*np.diff(q,axis=0).T).sum()
        if L<8 and 0 in en:continue
        if len(q)>=9:k=min(11,len(q)//2*2-1);z=np.c_[sg(q[:,0],k,2),sg(q[:,1],k,2)];z[0]=q[0];z[-1]=q[-1];q=z
        S.append((q,en,L))
    return S,c
def dr(q,end,n=9):            # direction leaving through an end
    a=q[-1] if end else q[0];b=q[max(-1-n,-len(q))] if end else q[min(n,len(q)-1)];v=a-b;return v/(np.hypot(*v)+1e-6)
def walk(S,turn=42,gap=22,cap=60):
    N={};E=[]                 # E: directed pieces (i, forward)
    for i,(q,en,L) in enumerate(S):
        for w in(0,1):N.setdefault(en[w],[]).append((i,w)) if en[w] else None
    P=[(i,w) for i in range(len(S)) for w in(0,1)];start={k:S[k[0]][0][-1 if k[1] else 0] for k in P};nx={}
    for i,w in P:             # enter piece i through end w, leave through 1-w
        q,en,L=S[i];o=1-w;v=dr(q,o);a=q[-1 if o else 0];r=[]
        cand=[k for k in N.get(en[o],[]) if k[0]!=i] if en[o] else []
        if not en[o]:cand=[k for k in P if k[0]!=i and 0<np.hypot(*(start[k]-a))<gap and (start[k]-a)@v>.75*np.hypot(*(start[k]-a))]
        for k in cand:
            c=-dr(S[k[0]][0],k[1])@v
            if c>np.cos(np.radians(turn if S[k[0]][2]>10 else 65)):r.append(k)
        nx[i,w]=r
    H=[]
    for i,w in P:
        q,en,L=S[i];d=q[-1]-q[0] if w==0 else q[0]-q[-1]
        if d[1]<=.15*np.hypot(*d):continue                                   # walks downwards
        up=[k for k in P if (i,w) in nx[k]];up=[k for k in up if (S[k[0]][0][-1]-S[k[0]][0][0])[1]*(1 if k[1]==0 else -1)>0]
        if up:continue                                                         # not an upper end
        st=[[(i,w)]];n=0
        while st and n<cap:
            p=st.pop(0);n+=1;H.append(((i,w),p))
            for k in nx[p[-1]]:
                if k[0] not in [a for a,_ in p]:st.append(p+[k])
    return H
def line(S,p):
    q=np.vstack([S[i][0] if w==0 else S[i][0][::-1] for i,w in p]);L=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];k=np.r_[True,np.diff(L)>0];u=np.arange(0,L[-1],2.);z=np.c_[np.interp(u,L[k],q[k,0]),np.interp(u,L[k],q[k,1])];m=min(13,len(z)//2*2-1);return np.c_[sg(z[:,0],m,2),sg(z[:,1],m,2)] if m>=5 else z
def contrast(A,q,d=5):
    t=np.gradient(q,axis=0);n=np.c_[-t[:,1],t[:,0]]/(np.hypot(*t.T)[:,None]+1e-6);v=lambda s:cv2.remap(A,(q+n*s)[:,0].astype(np.float32)[None],(q+n*s)[:,1].astype(np.float32)[None],1,borderMode=1)[0];return 1-(v(-1)+v(0)+v(1))/3/np.minimum((v(-d)+v(-d-1))/2,(v(d)+v(d+1))/2).clip(5)
def versions(f,use=(-4,-2,0,2,4),test=(-3,-1,1,3),lim=.012):
    r=evidence(f,use)
    if r is None:return None
    E,A,n,band=r;S,c=pieces(E);H=walk(S);T=stack(f,test);T=cv2.GaussianBlur(T[0] if T is not None else rd(f"f/{f}.png"),(0,0),1.);O=[]
    for root,p in H:
        q=line(S,p)
        if len(q)<8:continue
        l=S[p[-1][0]][2];k=contrast(T,q)[-max(int(l/2),4):];O.append(dict(root=root[0],q=q,ok=bool(np.mean(k)>lim),c=float(np.mean(k)),n=len(p)))
    return O,A,E,S
def mask(O,w=5,ok=True):
    m=np.zeros((1080,787),np.uint8)
    for o in O:
        if o["ok"] or not ok:cv2.polylines(m,[np.round(o["q"]*16).astype(np.int32)],False,1,w,8,4)
    return m>0
if __name__=="__main__":
    from lash4 import img
    from sd_label2 import lines
    import lash3,time
    print("tracking field available per clip:",{c+1:sum(bool(V.G["state"][IX[f]]) for f in IX if CL[f]==c) for c in range(5)},flush=True);T=[];rng=np.random.default_rng(1)
    for f in(50010,42613,42620,42640,42975,42709,42721):
        t0=time.time();r=versions(f)
        if r is None:print(f,"nothing");continue
        O,A,E,S=r;R={}
        for o in O:R.setdefault(o["root"],[]).append(o["ok"])
        k=[sum(v) for v in R.values() if sum(v)];ms=mask(O);ref=None
        if str(f) in lash3.HV:
            ref=np.zeros((1080,787),np.uint8)
            for l in lash3.HV[str(f)].values():
                for p in l:cv2.polylines(ref,[np.round(np.array(p)[:,:2]-[900,0]).astype(np.int32)],False,1,1)
        elif CL[f]==4:ref=lines(f)
        big=cv2.dilate(ms.astype(np.uint8),np.ones((7,7)))>0;print("clip",CL[f]+1,f,"| lashes (upper ends) %d, versions %d, kept %d, lashes kept %d, combinations 10^%.0f"%(len(R),len(O),sum(o["ok"] for o in O),len(k),np.log10(k).sum() if k else 0),"| K/T or traced lines covered %.0f %%"%(100*big[ref>0].mean()) if ref is not None else "","| %.1f s"%(time.time()-t0),flush=True)
        g=cv2.cvtColor(np.clip((img(f).astype(float)-8)*1.7,0,255).astype(np.uint8),8);z=cv2.resize(g,None,fx=2,fy=2,interpolation=2);d=z.copy();a_,b_=lidband(f);[cv2.polylines(d,[np.c_[np.arange(787)*2,q*2].astype(np.int32)],False,(200,120,255),1,16) for q in(a_,b_)];y0=int(np.clip(np.median(a_[250:600])*2-160,0,1380));C={r_:tuple(int(v) for v in cv2.cvtColor(np.uint8([[[rng.integers(180),190,255]]]),cv2.COLOR_HSV2BGR)[0,0]) for r_ in R}
        for o in O:
            if o["ok"]:cv2.polylines(d,[np.round(o["q"]*32).astype(np.int32)],False,C[o["root"]],2,16,4)
        cv2.putText(d,"clip %d frame %d"%(CL[f]+1,f),(10,y0+640),0,1.2,(80,255,255),2);T.append(np.hstack([z,d])[y0:y0+780])
    cv2.imwrite("nets/chk.png",cv2.resize(np.vstack(T),None,fx=.55,fy=.55,interpolation=3))
