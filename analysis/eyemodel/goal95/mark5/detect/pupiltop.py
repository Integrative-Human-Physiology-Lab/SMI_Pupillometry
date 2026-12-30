# pupil radius by angle, clip 2, frames 5-17, two edge rules (steepest gradient, half-way intensity); centre+scale matched on the LOWER arc only; upper arc compared with frame 16 (fully visible)
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2
from scipy.ndimage import map_coordinates as mc
from scipy.optimize import least_squares as LS
Z=np.load("../phone_map/full.npz")["42609"];im=lambda n:Z[n-1].astype(np.float32);TH=np.deg2rad(np.arange(0,360,4))   # 0 = image right, 90 = up
def c0(a):
    b=(cv2.GaussianBlur(a[:,230:1450],(0,0),4)<32).astype(np.uint8);b=cv2.morphologyEx(b,cv2.MORPH_OPEN,np.ones((25,25)));n,l,s,c=cv2.connectedComponentsWithStats(b);i=[k for k in range(1,n)];i=max(i,key=lambda k:s[k,4]);return c[i]+[230,0],np.sqrt(s[i,4]/np.pi)
def edge(a,c,R):
    g=cv2.GaussianBlur(a,(0,0),2);r=np.arange(.6*R,1.3*R,.5);x=c[0]+np.outer(np.cos(TH),r);y=c[1]-np.outer(np.sin(TH),r);p=mc(g,[y,x],order=1);d=np.gradient(p,axis=1);G=r[d.argmax(1)];I=np.full(len(TH),np.nan)
    for k in range(len(TH)):
        lo=np.median(p[k][:20]);j=d[k].argmax();hi=np.median(p[k][min(j+16,len(r)-10):min(j+40,len(r))]);w=np.where(p[k]>(lo+hi)/2)[0]
        if hi-lo>12 and len(w):I[k]=r[w[0]]
    G[(d.max(1)<1.2)]=np.nan;return G,I
E_={}
for n in(5,6,8,10,11,13,14,15,16,17):
    a=im(n);c,R=c0(a)
    for _ in range(3):
        G,I=edge(a,c,R);low=(np.degrees(TH)>200)&(np.degrees(TH)<340)&np.isfinite(G);P=np.c_[c[0]+G*np.cos(TH),c[1]-G*np.sin(TH)][low]
        s=LS(lambda q:np.hypot(P[:,0]-q[0],P[:,1]-q[1])-q[2],[*c,np.nanmedian(G[low])],loss="soft_l1");c,R=s.x[:2],s.x[2]
    E_[n]=(c,R,*edge(a,c,R));print("frame",n,"centre",c.round(1).tolist(),"R %.1f"%R)
ref=E_[16];deg=np.degrees(TH)
def al(n,k):   # match a frame to 16 on the lower arc: shift + scale; return upper differences px
    c,R,*e=E_[n];e=e[k];P=np.c_[e*np.cos(TH),-e*np.sin(TH)];Q=ref[2+k];lowm=(deg>195)&(deg<345)
    def rad(q):
        X=P*q[2]+q[:2];t=np.degrees(np.arctan2(-X[:,1],X[:,0]))%360;ok=np.isfinite(Q);return np.hypot(*X.T)-np.interp(t,deg[ok],Q[ok],period=360),t
    s=LS(lambda q:np.nan_to_num(rad(q)[0][lowm&np.isfinite(e)]),[0,0,1.],loss="soft_l1");d,t=rad(s.x);return d,t,s.x[2]
for k,nm in((0,"gradient"),(1,"half-way")):
    print("\n",nm,"- radius minus frame 16, px, median (90th pct of |.|)");
    for n in E_:
        d,t,s=al(n,k);o=[]
        for a,b in((200,340),(150,200),(120,150),(60,120),(30,60),(-20,30)):
            m=((t>=a)&(t<b)|(t-360>=a)&(t-360<b))&np.isfinite(d);o.append("%+.1f (%.1f) n%d"%(np.median(d[m]),np.percentile(abs(d[m]),90),m.sum()) if m.sum()>2 else "none")
        print("  frame",n,"scale %.3f"%s,dict(zip(("bottom","left","up-left","top","up-right","right"),o)))
z=[]
for n in(8,11,16):
    a=im(n);u=cv2.cvtColor(cv2.createCLAHE(2,(6,6)).apply(np.minimum(a,190).astype(np.uint8)),8);c,R,G,I=E_[n]
    for e,col in((G,(80,255,120)),(I,(80,160,255))):
        for t,r in zip(TH,e):
            if np.isfinite(r):cv2.circle(u,(int(round(c[0]+r*np.cos(t))),int(round(c[1]-r*np.sin(t)))),3,col,-1)
    x,y=int(c[0]),int(c[1]);w=u[max(0,y-330):max(0,y-330)+640,x-330:x+330].copy();cv2.putText(w,"clip 2 frame %d  green gradient, orange half-way"%n,(8,26),0,.7,(80,255,255),2);z.append(w)
cv2.imwrite("nets/chk.png",np.hstack(z))
