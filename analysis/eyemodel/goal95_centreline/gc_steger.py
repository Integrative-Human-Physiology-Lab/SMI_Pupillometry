"""Steger 1998 unbiased curvilinear detector (dark lines), plain numpy: Gaussian derivatives at sigma, sub-pixel ridge point from the second-order
Taylor expansion along the normal, linking by position + direction with hysteresis."""
import numpy as np, cv2
def gder(I,s):
    r=int(np.ceil(4*s)); x=np.arange(-r,r+1,dtype=np.float64); g=np.exp(-x*x/2/s/s); g/=g.sum(); g1=-x/s**2*g; g2=(x*x/s**4-1/s**2)*g; g2-=g2.mean()
    f=lambda kx,ky: cv2.sepFilter2D(I.astype(np.float64),cv2.CV_64F,kx[::-1],ky[::-1],borderType=cv2.BORDER_REPLICATE)
    return f(g1,g),f(g,g1),f(g2,g),f(g1,g1),f(g,g2)
def ridge(I,s):
    gx,gy,xx,xy,yy=gder(I,s); tr=(xx+yy)/2; df=np.sqrt(((xx-yy)/2)**2+xy**2); lam=tr+df                    # largest eigenvalue: dark line -> positive curvature
    th=0.5*np.arctan2(2*xy,xx-yy); nx,ny=np.cos(th),np.sin(th)
    den=xx*nx*nx+2*xy*nx*ny+yy*ny*ny; t=-(gx*nx+gy*ny)/np.where(np.abs(den)<1e-9,1e-9,den); px,py=t*nx,t*ny
    is_=(np.abs(px)<=.6)&(np.abs(py)<=.6)&(lam>0)&(lam>np.abs(tr-df)*1.0)
    return dict(ok=is_,lam=lam*s*s,nx=nx,ny=ny,px=px,py=py)
def link(R,mask,hi,lo,maxturn=35,minlen=12):
    ok=R["ok"]&mask&(R["lam"]>lo); H,W=ok.shape; used=np.zeros_like(ok); lam=R["lam"]; ys,xs=np.where(ok&(lam>hi)); o=np.argsort(-lam[ys,xs]); out=[]
    X=np.arange(W)[None]+R["px"]; Y=np.arange(H)[:,None]+R["py"]; tx,ty=-R["ny"],R["nx"]
    def go(y,x,dx,dy):
        P=[]
        while True:
            best=None
            for ddy in (-1,0,1):
                for ddx in (-1,0,1):
                    if (ddx==0 and ddy==0) or ddx*dx+ddy*dy<0.3: continue
                    a,b=y+ddy,x+ddx
                    if not(0<=a<H and 0<=b<W) or not ok[a,b] or used[a,b]: continue
                    c=tx[a,b]*dx+ty[a,b]*dy; ang=np.arccos(min(1,abs(c)))
                    if ang>np.radians(maxturn): continue
                    d=np.hypot(X[a,b]-X[y,x],Y[a,b]-Y[y,x])+ang
                    if best is None or d<best[0]: best=(d,a,b,np.sign(c) or 1)
            if best is None: return P
            _,y,x,s=best; ndx,ndy=tx[y,x]*s,ty[y,x]*s; dx,dy=.6*dx+.4*ndx,.6*dy+.4*ndy; n=np.hypot(dx,dy); dx/=n; dy/=n
            P.append((y,x)); used[y,x]=True
    for y,x in zip(ys[o],xs[o]):
        if used[y,x]: continue
        used[y,x]=True; a=go(y,x,tx[y,x],ty[y,x]); b=go(y,x,-tx[y,x],-ty[y,x]); S=b[::-1]+[(y,x)]+a
        i=np.array(S); Q=np.stack([X[i[:,0],i[:,1]],Y[i[:,0],i[:,1]]],1)
        for yy,xx in S:                                                           # suppress parallel duplicates (same line, neighbouring pixel)
            for ddy in (-1,0,1):
                for ddx in (-1,0,1):
                    if 0<=yy+ddy<H and 0<=xx+ddx<W and abs(tx[yy,xx]*tx[yy+ddy,xx+ddx]+ty[yy,xx]*ty[yy+ddy,xx+ddx])>.85: used[yy+ddy,xx+ddx]=True
        if len(Q)>3 and np.linalg.norm(np.diff(Q,axis=0),axis=1).sum()>=minlen: out.append(dict(P=Q,lam=lam[i[:,0],i[:,1]]))
    return out
def resample(P,step=1.):
    P=np.asarray(P,float); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; k=np.r_[True,np.diff(d)>1e-6]; P,d=P[k],d[k]; n=max(2,int(round(d[-1]/step))+1); s=np.linspace(0,d[-1],n)
    return np.stack([np.interp(s,d,P[:,0]),np.interp(s,d,P[:,1])],1)
