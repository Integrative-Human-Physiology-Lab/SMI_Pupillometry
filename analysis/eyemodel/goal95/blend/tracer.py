"""the line follower of the lash memory (tr1) and the judge; no torch, so it can run in many processes"""
import numpy as np,cv2;from scipy.spatial import cKDTree
cv2.setNumThreads(1);NB=12;Z=.6
def rs(x,n=2.):d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))];q=np.arange(0,d[-1],n);return np.c_[np.interp(q,d,x[:,0]),np.interp(q,d,x[:,1])]
def tang(x):t=np.gradient(x,axis=0);return t/np.maximum(np.hypot(*t.T),1e-6)[:,None]
def trace(p,hi=.6,lo=.3,mn=10):  # p 12 x H x W, 0..1 : same tracer as the lash memory (tr1); lines in frame px, with mean value
    _,H,W=p.shape;Pm=p.max(0);used=np.zeros((H,W),bool);o=[];yx=np.argwhere(Pm>hi);yx=yx[np.argsort(-Pm[yx[:,0],yx[:,1]])];tt=np.deg2rad(np.arange(-12,12.1,3))
    def val(c,t):
        b=((t%np.pi)/np.pi*NB)%NB;b0=np.floor(b).astype(int);fb=b-b0;x=np.clip(c[:,0],0,W-1.01);y=np.clip(c[:,1],0,H-1.01);xi=x.astype(int);yi=y.astype(int);fx=x-xi;fy=y-yi;g=lambda q:p[q,yi,xi]*(1-fx)*(1-fy)+p[q,yi,xi+1]*fx*(1-fy)+p[q,yi+1,xi]*(1-fx)*fy+p[q,yi+1,xi+1]*fx*fy;return g(b0%NB)*(1-fb)+g((b0+1)%NB)*fb
    def go(q,th):
        R=[q];gap=0
        for _ in range(260):
            t=th+tt;c=q+1.5*np.stack([np.cos(t),np.sin(t)],1);v=val(c,t)-.12*np.abs(tt)/tt.max();k=int(v.argmax())
            if v[k]<lo:gap+=1;q=q+1.5*np.array([np.cos(th),np.sin(th)])
            else:
                gap=0;th=th+.6*tt[k];n=np.array([-np.sin(th),np.cos(th)]);e=np.arange(-1,1.1,.5);w=val(c[k]+e[:,None]*n,np.full(5,th));q=c[k]+n*(w*e).sum()/max(w.sum(),1e-6)*.7
            R.append(q)
            if gap>4 or not(4<q[0]<W-5 and 4<q[1]<H-5):break
        return R[:len(R)-gap] if gap else R
    for y,x in yx:
        if used[y,x]:continue
        th=int(p[:,y,x].argmax())*np.pi/NB;q=np.array([x,y],float);X=np.array(go(q,th+np.pi)[::-1]+go(q,th)[1:]);m=np.zeros((H,W),np.uint8)
        if len(X)<mn:used[max(0,y-1):y+2,max(0,x-1):x+2]=1;continue
        ins=used[X[:,1].round().astype(int).clip(0,H-1),X[:,0].round().astype(int).clip(0,W-1)].mean();cv2.polylines(m,[X.round().astype(np.int32)],False,1,3);used|=m>0
        if ins<.4:o.append((X+.5)/Z-.5)
    return o
def on(P,A,k,x,a,r=4.):return np.array([any(abs((A[j]-a[t]+np.pi/2)%np.pi-np.pi/2)<np.radians(20) for j in J) for t,J in enumerate(k.query_ball_point(x,r))],bool)
an=lambda x:np.arctan2(*tang(x).T[::-1])
def judge(T_,Ls):
    P=np.concatenate(T_);A=np.concatenate([an(x) for x in T_]);h=cv2.convexHull(P.astype(np.float32));Ls=[rs(l) for l in Ls if len(l)>3]
    if not Ls:return 0,0,0,0,0
    ins=[np.array([cv2.pointPolygonTest(h,(float(a),float(b)),True)>-12 for a,b in l]) for l in Ls];kt=cKDTree(P);q=np.concatenate(Ls);qa=np.concatenate([an(l) for l in Ls]);I=np.concatenate(ins);right=on(P,A,kt,q[I],qa[I]).mean() if I.any() else 0;kq=cKDTree(q);cov=on(q,qa,kq,P,A).mean();w=np.mean([max([on(l,an(l),cKDTree(l),x,an(x)).mean() for l in Ls if np.abs(l.mean(0)-x.mean(0)).max()<160] or [0])>=.7 for x in T_]);return cov,right,w,(~I).sum()*2,len(Ls)
def one(a):
    L,o,T=a;p=1/(1+np.exp(-(L-o)));p[:,:,int(787*Z)-3:]=0;l=trace(p);return judge(T,l),l
