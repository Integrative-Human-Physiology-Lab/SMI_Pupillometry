# Xu et al. 2014 (Dynamic Hair Capture), section 4.1, on our video: per slice (row at a fixed distance below the lid, x against frame) direction by 1-D block matching, confidence = Gabor kernel turned to that direction (sigma 2, lambda 4 in THEIR pixels; ours: lash width decides), trace with recentring, threshold .3.
# ours on top: slices follow the lid (lid motion out); DENSE slices every 2 px; paths of neighbouring slices are linked into one strand when they stay together through ALL shared frames (their strand model came from 21 cameras, we have one)
import numpy as np,cv2,pickle,sys
from scipy.ndimage import map_coordinates,gaussian_filter1d
D=pickle.load(open("detect/layer_data.pkl","rb"));X=np.arange(787);cl=cv2.createCLAHE(3.,(8,8));x0,x1,S=250,740,2;S_=2;OFF=np.arange(16,150,2)
def volume(nm,fr):
    z=np.load(f"nets/{nm}.npz");F=list(z["frames"]);q=min(D,key=lambda f:abs(f-fr));t0=F.index(q);k=z["fb"]<1.;T=z["tr"][:,k].astype(float);P=T[t0];lid=cv2.GaussianBlur(D[q]["lid"].astype(np.float32)[None],(0,0),12)[0];dd=P[:,1]-np.interp(P[:,0],X,lid);s=(dd>-15)&(dd<150)&(P[:,0]<740);T=T[:,s];P=T[t0];B=np.c_[P-P.mean(0),np.ones(len(P))];xs=np.arange(x0,x1,1/S);V=np.zeros((len(OFF),len(F),len(xs)),np.float32);C=[]
    for t,f in enumerate(F):
        I=cl.apply(cv2.imread(f"f/{f}.png",0)).astype(np.float32);w=np.ones(len(P))
        for _ in range(5):c=np.linalg.lstsq(B*w[:,None],T[t]*w[:,None],rcond=None)[0];w=1/np.maximum(1,np.hypot(*(T[t]-B@c).T)/1.5)
        C.append(c);gx=np.tile(xs,(len(OFF),1));gy=np.interp(xs,X,lid)[None]+OFF[:,None];h=np.stack([gx-P[:,0].mean(),gy-P[:,1].mean(),np.ones_like(gx)],-1)@c;V[:,t]=map_coordinates(I,[h[...,1],h[...,0]],order=1)
    return V,xs,lid,F,t0
def slice_paths(A,r=16,mx=6):
    """A (frames, x), dark lines. returns conf (T,X) 0..1, shift to the next frame (T,X). widths for our lashes: 4-14 px in the picture = 8-28 samples; reflections cut out"""
    A=A.copy();H,W=A.shape;med=gaussian_filter1d(np.median(A,0),20.);gl=A>np.minimum(med[None]+75,215);gl=cv2.dilate(gl.astype(np.uint8),np.ones((3,17),np.uint8))>0
    for x in np.flatnonzero(gl.any(0)):
        g=~gl[:,x]
        if g.any():A[~g,x]=np.interp(np.flatnonzero(~g),np.flatnonzero(g),A[g,x])
    N=gaussian_filter1d(A,1.5,axis=1);N=N-gaussian_filter1d(N,22.,axis=1);sh=np.arange(-mx,mx+1);dirn=np.zeros((H,W));loc=cv2.blur((N**2).astype(np.float32),(65,H|1))+4.
    for t in range(H-1):
        e=np.stack([cv2.blur(((N[t]-np.roll(N[t+1],-s))**2)[None],(2*r+1,1))[0]+.03*s*s*loc[t] for s in sh]);j=e.argmin(0).clip(1,len(sh)-2);i=np.arange(W);a,b,c=e[j-1,i],e[j,i],e[j+1,i];dirn[t]=sh[j]+np.clip(.5*(a-c)/np.maximum(a-2*b+c,1e-9),-.5,.5)
    dirn[-1]=dirn[-2];dirn=cv2.GaussianBlur(cv2.medianBlur(dirn.astype(np.float32),5),(0,0),sigmaX=5,sigmaY=.8);best=np.zeros((H,W))
    for sg in(3.5,5.5,8.):
        k=np.arange(-int(3*sg),int(3*sg)+1);G=(1-(k/sg)**2)*np.exp(-.5*(k/sg)**2);G-=G.mean();G/=np.abs(G).sum()/2;prof=-np.stack([np.convolve(A[t],G,"same") for t in range(H)]);R=np.zeros((H,W));n=0*R
        for dt,wt in((-2,.4),(-1,.8),(0,1.),(1,.8),(2,.4)):
            for t in range(H):
                if 0<=t+dt<H:R[t]+=wt*np.interp(np.arange(W)+dirn[t]*dt,np.arange(W),prof[t+dt]);n[t]+=wt
        best=np.maximum(best,R/n)
    best[:,:6]=0;best[:,-6:]=0;return np.clip(best/22.,0,1),dirn      # 22 grey steps (after CLAHE) of line contrast = full confidence
def trace(conf,dirn,thr=.3):
    H,W=conf.shape;used=np.zeros((H,W),bool);P=[]
    pk=(conf>thr)&(conf>=np.roll(conf,1,1))&(conf>np.roll(conf,-1,1));pk[:,:3]=pk[:,-3:]=False
    for t in range(H-1):
        for x in np.flatnonzero(pk[t]&~used[t]):
            p=[(t,x)];xx=float(x);u=t
            while u<H-1:
                y=xx+dirn[u,int(round(xx))];a,b=int(max(0,round(y)-3)),int(min(W,round(y)+4))
                if b-a<3:break
                j=a+int(conf[u+1,a:b].argmax())
                if conf[u+1,j]<thr:break
                u+=1;xx=float(j);p.append((u,j))
            for q in p:used[q[0],max(0,q[1]-1):q[1]+2]=True
            if len(p)>=max(6,.5*H):P.append(np.array(p,float))
    P.sort(key=lambda q:-len(q));K=[]
    for p in P:
        if not any(np.mean([abs(p[i,1]-dict(zip(q[:,0],q[:,1])).get(p[i,0],1e3))<5 for i in range(len(p))])>.35 for q in K):K.append(p)
    return K
def run(nm,fr):
    V,xs,lid,F,t0=volume(nm,fr);H=len(F);L=[];Cn=[]
    for d in range(len(OFF)):c,di=slice_paths(V[d]);Cn.append(c);v=np.full((0,H),np.nan);ps=trace(c,di,.22);v=np.full((len(ps),H),np.nan);[v[i].__setitem__(p[:,0].astype(int),p[:,1]/S+x0) for i,p in enumerate(ps)];L.append(v)
    return dict(V=V,xs=xs,lid=lid,F=F,t0=t0,L=L,conf=np.stack(Cn))

def link(r,gap=6,need=.6):
    """paths of neighbouring slices -> strands. two paths join when, over the frames they share, one runs on from the other: same step sideways per px down in every frame (spread small). best partners first, one to one; a slice may be skipped (gap px)"""
    L=r["L"];H=len(r["F"]);N=[(d,i) for d in range(len(L)) for i in range(len(L[d]))];ed=[]
    for d in range(len(L)):
        for g in range(1,gap//2+1):
            if d+g>=len(L):break
            for i,u in enumerate(L[d]):
                for j,v in enumerate(L[d+g]):
                    q=v-u;k=np.isfinite(q)
                    if k.sum()<need*H*.6:continue
                    m,sd=np.median(q[k]),np.std(q[k])
                    x_=np.nanmedian(u[k]);ls=np.interp(x_,X,np.gradient(r['lid']));st=m/(2*g);sl=st/max(1+st*ls,.15)
                    if -.7<sl<1.5 and abs(m)<9*g and sd<1.6:ed.append((sd+.5*abs(sl-.55)+.6*(g-1),(d,i),(d+g,j)))
    dn,up={},{}
    for c,a,b in sorted(ed):
        if a not in dn and b not in up:dn[a]=b;up[b]=a
    S=[]
    for a in N:
        if a in up:continue
        c=[a]
        while c[-1] in dn:c.append(dn[c[-1]])
        if OFF[c[-1][0]]-OFF[c[0][0]]>=18:S.append(c)
    def info(c):
        P=np.array([L[d][i] for d,i in c]);y=OFF[[d for d,_ in c]].astype(float);return P,y
    while True:
        E=[]
        for a in range(len(S)):
            Pa,ya=info(S[a]);n=min(8,len(ya));fa=np.array([np.polyfit(ya[-n:],Pa[-n:,t],1) if np.isfinite(Pa[-n:,t]).all() else [np.nan]*2 for t in range(H)])
            for b in range(len(S)):
                if a==b:continue
                Pb,yb=info(S[b]);g=yb[0]-ya[-1]
                if not 0<g<=26:continue
                m=min(8,len(yb));fb=np.array([np.polyfit(yb[:m],Pb[:m,t],1) if np.isfinite(Pb[:m,t]).all() else [np.nan]*2 for t in range(H)]);mid=(ya[-1]+yb[0])/2;e=fa[:,0]*mid+fa[:,1]-fb[:,0]*mid-fb[:,1];k=np.isfinite(e)
                if k.sum()<.5*H:continue
                if abs(np.median(e[k]))<2+.12*g and np.std(e[k])<2. and abs(np.nanmedian(fa[k,0])-np.nanmedian(fb[k,0]))<.6:E.append((abs(np.median(e[k]))+np.std(e[k])+.05*g,a,b))
        if not E:break
        _,a,b=min(E);S[a]=S[a]+S[b];del S[b]
    return S
if __name__=="__main__":
    R={};o=[];w=[]
    for nm,fr in(("mt4a",50006),("mt4",50040)):
        R[nm]=r=run(nm,fr);r["S"]=ST=link(r);print(nm,"paths per slice: median %d"%np.median([len(v) for v in r["L"]]),"| frames per path: median %d of %d"%(np.median([np.isfinite(q).sum() for v in r["L"] for q in v]),len(r["F"])),"| strands",len(ST),"lengths",sorted([int(OFF[c[-1][0]]-OFF[c[0][0]]) for c in ST],reverse=True))
        im=cl.apply(cv2.imread(f"f/{r['F'][r['t0']]}.png",0));y0=int(r["lid"][x0:x1].min())-60;y1=int(r["lid"][x0:x1].max())+165;Z=3;g=cv2.cvtColor(cv2.resize(im[y0:y1,x0:x1],None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);h=g.copy();col=lambda n:tuple(int(q) for q in cv2.cvtColor(np.uint8([[[(n*47)%180,210,255]]]),cv2.COLOR_HSV2BGR)[0,0])
        for n,c in enumerate(ST):
            p=[]
            for d,i in c:
                x=r["L"][d][i];x=x[r["t0"]] if np.isfinite(x[r["t0"]]) else np.nanmedian(x);p.append((x,np.interp(x,X,r["lid"])+OFF[d]))
            p=((np.array(p)-[x0,y0])*Z).astype(np.int32);cv2.polylines(h,[p],False,(0,0,0),6,cv2.LINE_AA);cv2.polylines(h,[p],False,col(n),3,cv2.LINE_AA)
        w.append(np.vstack([g,h]))
        for d in (10,22,34,46):
            a=r["V"][d];b=cv2.GaussianBlur(a,(0,0),sigmaX=28,sigmaY=.01);a=np.clip(128+(a-b)*1.6,0,255).astype(np.uint8);k=8;a=cv2.cvtColor(cv2.resize(a,(a.shape[1]*2,a.shape[0]*k)),cv2.COLOR_GRAY2BGR)
            for i,v in enumerate(r["L"][d]):t=np.flatnonzero(np.isfinite(v));cv2.polylines(a,[np.c_[(v[t]-x0)*S_*2,(t+.5)*k].astype(np.int32)],False,col(i),2,cv2.LINE_AA)
            o+=[a,np.full((8,a.shape[1],3),255,np.uint8)]
    pickle.dump(R,open("detect/motion_paths.pkl","wb"));cv2.imwrite("nets/motion_paths.png",np.vstack(o));m=max(q.shape[0] for q in w);cv2.imwrite("nets/video_strands.png",np.hstack([cv2.copyMakeBorder(q,0,m-q.shape[0],0,12,cv2.BORDER_CONSTANT) for q in w]))
