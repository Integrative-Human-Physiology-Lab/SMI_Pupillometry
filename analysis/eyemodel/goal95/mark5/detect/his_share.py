# share of the streak pattern explained by Valentin's hand fit (K + trident, heights untouched), scored like the clump fits: same band, same share formula; only one strength >=0 per clump is fitted. frame 14 (tuned) and the other open clip 5 frames; same shadows slid sideways as control
import sys,json,glob;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2;from scipy.optimize import nnls
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/histest.py").read();exec(s[:s.index('for n in("18"')])
NM=("K","18","?","19");DXS=[0]+[d for d in range(-120,121,10) if abs(d)>=30]
def bp(I):return cv2.GaussianBlur(I,(0,0),1.2)-cv2.GaussianBlur(I,(0,0),4.3)
def draw(n,f,dx):
    c=line(n,f)-[900,0];c=c[np.isfinite(c).all(1)]+[dx,0]
    if n!="K" and len(c)>1:
        d=np.r_[0,np.cumsum(np.hypot(*np.diff(c,axis=0).T))];t=np.linspace(0,d[-1],200);c=np.c_[np.interp(t,d,c[:,0]),np.interp(t,d,c[:,1])]
    I=np.zeros((270,197),np.float32);i=np.round(c/4).astype(int);g=(i[:,0]>=0)&(i[:,0]<197)&(i[:,1]>=0)&(i[:,1]<270);np.add.at(I,(i[g,1],i[g,0]),1.);return bp(I)
def load(f):
    D,ok=B.S[f];D=np.asarray(D,np.float32);ok=np.asarray(ok)>0;d=cv2.GaussianBlur(cv2.resize(np.clip(np.nan_to_num(D),-15,15),(197,270),interpolation=cv2.INTER_AREA),(0,0),1.);return d,cv2.resize(ok.astype(np.uint8),(197,270),interpolation=cv2.INTER_NEAREST)>0
f14=42713;FR=[f for f in B.FR];print("frames",[f-42699 for f in FR],"tuned frame in list",f14 in FR,"D shape",B.S[f14][0].shape)
def data(f,dx,near):
    d,ok=load(f);T=[draw(n,f,dx) for n in NM]
    if near:   # only within 40 px of his own (unmoved) shadows
        u=sum(cv2.GaussianBlur(np.abs(draw(n,f,0)),(0,0),1.) for n in NM)>0;q=np.zeros((270,197),np.uint8)
        for n in NM:
            c=np.round((line(n,f)-[900,0])/4);c=c[np.isfinite(c).all(1)].astype(int)
            for x,y in c[::3]:cv2.circle(q,(int(x),int(y)),10,1,-1)
        ok=ok&(q>0)
    y=d[ok]-d[ok].mean();y=y/np.linalg.norm(y);X=np.stack([t[ok]-t[ok].mean() for t in T],1);return y,X
for near in(0,1):
    r14=[];roth=[];rself=[]
    for dx in DXS:
        dt={f:data(f,dx,near) for f in FR};y,XX=dt[f14];kk,_=nnls(XX,y);r14.append(1-((y-XX@kk)**2).sum());e=[]
        for f in FR:
            if f==f14:continue
            far=[g for g in FR if abs(g-f)>3];k2,_=nnls(np.vstack([dt[g][1] for g in far]),np.concatenate([dt[g][0] for g in far]));y,XX=dt[f];e.append(1-((y-XX@k2)**2).sum())
        roth.append(np.mean(e))
    for nm,r in(("tuned frame 14 (strengths fitted on it)",r14),("other open frames (strengths from frames >3 away)",roth)):
        w=np.array(r[1:]);print("near his shadows" if near else "whole clear white","|",nm,"| explains %.3f | same shadows slid: median %.3f best %.3f, as good %d of %d"%(r[0],np.median(w),w.max(),(w>=r[0]).sum(),len(w)))
# picture of the tuned frame: measured | his shadows with fitted strengths
y0=130;d,ok=load(f14);T=[draw(n,f14,0) for n in NM];XX=np.stack([t[ok]-t[ok].mean() for t in T],1);yy=d[ok]-d[ok].mean();kk,_=nnls(XX,yy);P=np.zeros_like(d);P[ok]=XX@kk;M=np.where(ok,d-d[ok].mean(),np.nan);row=[]
r=np.where(ok.any(1))[0];c=np.where(ok.any(0))[0]
for V in(M,np.where(ok,P,np.nan)):g=np.where(np.isfinite(V),np.clip(150-np.nan_to_num(V)*14,0,255),60).astype(np.uint8)[r[0]:r[-1],c[0]:c[-1]];row.append(cv2.resize(g,None,fx=5,fy=5,interpolation=cv2.INTER_CUBIC))
cv2.imwrite("nets/his_share.png",np.hstack(row));print("strengths",dict(zip(NM,kk.round(2))),"clear pixels",int(ok.sum()))
