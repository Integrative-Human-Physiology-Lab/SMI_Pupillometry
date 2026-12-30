# how sharp is lash 66 along its length, frame by frame? cross profiles averaged over a stretch, width = sigma of a fitted dark ridge (with sloping background); also lid speed and a direction check
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from feat import *
from scipy.ndimage import map_coordinates as mc,gaussian_filter1d as gf
from scipy.optimize import least_squares as LS
C={42609:json.load(open("detect/f1c.json")),42610:json.load(open("detect/f2c.json"))["42610"],**{int(k):v for k,v in json.load(open("detect/f3c.json")).items()}};k=np.arange(-14,14.1,.5)
def wid(f,n,lo,hi):
    q=np.array(C[f][n],float);s=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];t=np.arange(lo*s[-1],hi*s[-1],1.5);p=np.c_[np.interp(t,s,q[:,0]),np.interp(t,s,q[:,1])];d=np.gradient(p,axis=0);d/=np.linalg.norm(d,axis=1)[:,None];m=np.c_[-d[:,1],d[:,0]];l=np.log(np.minimum(im(f),200).astype(np.float32)+8)
    V=np.stack([mc(l,[p[:,1]+m[:,1]*j,p[:,0]+m[:,0]*j],order=1,mode="nearest") for j in k],1);r=V.mean(0)
    fn=lambda z:(z[0]+z[1]*k/10+z[4]*k**2/200-z[2]*np.exp(-(k-z[3])**2/2/z[5]**2)-r);b=min((LS(fn,[r.max(),0,.2,c,0,w],bounds=([-9,-1,0,-6,-2,.8],[9,1,2,6,2,9])) for c in(-3,0,3) for w in(2,4)),key=lambda s:s.cost);return b.x[5],b.x[2],float(np.sqrt(2*b.cost/len(k)))
print("lash 66: width px (depth of the dark line) by part of its length");P=[(.05,.25),(.25,.45),(.45,.65),(.65,.85),(.85,1)]
prev=None
for f in range(42609,42620):
    c=np.vstack([C[f][n] for n in("65","66","67")]).mean(0);v=0 if prev is None else np.hypot(*(c-prev));prev=c;print("frame %2d moved %3.0f px "%(f-42608,v),"  ".join("%.1f (%.2f)"%wid(f,"66",*p)[:2] for p in P))
R=[];z=3
for f in(42611,42612,42613,42615,42618):
    q=np.array(C[f]["66"]);t=q[-1];x0,y0=int(t[0]-130),int(t[1]-75);u=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(f),170)),8)[y0:y0+110,x0:x0+200],None,fx=z,fy=z,interpolation=2);cv2.putText(u,"frame %d"%(f-42608),(6,24),0,.7,(80,255,255),2);e=u.copy();cv2.polylines(e,[((q-[x0,y0]+.5)*z).astype(np.int32)],0,(80,255,120),1,16);R.append(np.hstack([u,e]))
cv2.imwrite("nets/chk.png",np.vstack(R))
