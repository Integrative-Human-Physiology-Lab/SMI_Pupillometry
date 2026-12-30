# how far does a shadow on the iris move the pupil edge? Clean lower edge of real frames (truth = same method without shadow); planted shadows with a soft border lying ALONG the edge (worst case) at different distances. Shift in full-resolution px, + = pupil too big.
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from sd_iris2 import *
n=np.arange(-12,14,.05)
def rays(g,t,an):return mc(cv2.GaussianBlur(g,(0,0),.6),[t[1]+np.sin(an)[:,None]*(t[2]+n),t[0]+np.cos(an)[:,None]*(t[2]+n)],order=1,mode="nearest")
def cross(v,l):
    c=len(n)//2;k=np.where((v[:-1]<l)&(v[1:]>=l))[0];return n[k[np.abs(k-c).argmin()]] if len(k) else np.nan
def methods(V,fixed):
    o=[]
    for v in V:
        s=cv2.GaussianBlur(v[None],(0,0),12)[0];d=np.gradient(s);m=(n>-6)&(n<9);e=n[m][d[m].argmax()];lo=np.median(v[n<-7]);hi=np.median(v[(n>e+2)&(n<e+4.5)]);o.append((cross(s,fixed),e,cross(s,(lo+hi)/2)))
    return np.array(o)*4
R={}
for f in(42620,42622,42624,42626):
    g=np.asarray(Q[f]).astype(np.float32);t=edge(g,P[f]/4)
    if not t:continue
    L,k=lit(f,t,OP[f])
    if L is None:continue
    an=np.radians(np.arange(35,146,4));V=rays(g,t,an);lo=np.median(V[:,n<-7]);fx=lo+.5*(np.median(V[:,(n>3)&(n<6)])-lo);b=methods(V,fx);r=np.hypot(XX-t[0],YY-t[1])
    for a in(.1,.2,.4,.6):
        for off in(0,2,4):          # shadow covers the ring from the pupil edge out to `off` quarter px, soft border 1.5 quarter px
            sh=1-a/(1+np.exp((r-t[2]-off)/.8));h=np.round(g*sh);W=rays(h,t,an);m=methods(W,fx);d0,z,_,_=left(h,L,t);lm=np.clip(cv2.GaussianBlur(np.where(r>t[2]+1,h,0),(0,0),.8)/np.maximum(cv2.GaussianBlur(np.where(r>t[2]+1,L,0),(0,0),.8),2),.2,1.3);lm/=np.median(lm[z&(r>t[2]+12)&(YY>t[1]+20)]);x=np.where(r>t[2]+1,h/lm,h);c=methods(rays(x.astype(np.float32),t,an),fx)
            for i,q in enumerate(("fixed level","steepest","local half level")):R.setdefault((a,off,q),[]).append(np.nanmedian(m[:,i]-b[:,i]))
print("shift of the edge, full px, median over rays, mean of %d frames"%len(next(iter(R.values()))));print("dark  reach(px) | fixed  steepest  local half level")
for a in(.1,.2,.4,.6):
    for off in(0,2,4):print("%3d %%   %2d       | %5.2f   %5.2f     %5.2f"%(100*a,off*4,*[np.mean(R[a,off,q]) for q in("fixed level","steepest","local half level")]))
