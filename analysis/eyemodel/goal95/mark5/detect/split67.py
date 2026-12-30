# 67 is two lashes (Valentin): 67 bends into 66, 73 protrudes to its own tip. Guide points read off the zoom, then settled on image darkness + network
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from feat import *
from scipy.ndimage import map_coordinates as mc,gaussian_filter1d as gf
f=42609;a=cv2.GaussianBlur(np.log(np.minimum(im(f),170).astype(np.float32)+8),(0,0),1.3);N=cv2.GaussianBlur(cv2.imread(f"v/lashnet/{f}.png",0).astype(np.float32)/255,(0,0),1);cost=a-.8*N
G={"67":[(572,852),(583,875),(597,896),(611,914),(622,930),(633,944),(648,957),(668,968)],"73":[(572,852),(584,874),(600,893),(615,906),(629,919),(645,931),(665,943),(686,957)]}
J=json.load(open("detect/f1c.json"));o={}
for n,q in G.items():
    q=np.array(q,float);s=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];t=np.arange(0,s[-1]+1,2.);p=gf(np.c_[np.interp(t,s,q[:,0]),np.interp(t,s,q[:,1])],3,axis=0,mode="nearest");d=np.gradient(p,axis=0);d/=np.linalg.norm(d,axis=1)[:,None];m=np.c_[-d[:,1],d[:,0]];k=np.arange(-4,4.1,.5)
    X=gf(np.stack([mc(cost,[p[:,1]+m[:,1]*j,p[:,0]+m[:,0]*j],order=1) for j in k],1),3,axis=0,mode="nearest")+.006*k**2;h=gf(k[X.argmin(1)],4,mode="nearest");o[n]=p+m*h[:,None]
    w=[mc(a,[o[n][:,1]+m[:,1]*j,o[n][:,0]+m[:,0]*j],order=1) for j in(-7,0,7)];c=(w[0]+w[2])/2-w[1];print(n,"moved",h.round(1)[::8],"contrast along it",c.round(2)[::8])
J.update({n:p[::3].round(2).tolist() for n,p in o.items()});json.dump(J,open("detect/f1c.json","w"))
X=(500,790,787,990);z=4;R=[]
for p in(cv2.createCLAHE(4,(8,8)).apply(np.minimum(im(f),170)),np.clip(255*(cv2.imread(f"v/lashnet/{f}.png",0)/255.)**.6,0,255).astype(np.uint8)):
    u=cv2.resize(cv2.cvtColor(p,8)[X[1]:X[3],X[0]:X[2]],None,fx=z,fy=z,interpolation=2)
    for n,c in(("66",(255,170,40)),("67",(80,220,255)),("73",(200,90,255))):
        k=((np.array(J[n])-X[:2]+.5)*z).astype(np.int32);cv2.polylines(u,[k],0,c,1,16);cv2.putText(u,n,tuple(int(v) for v in k[-1]+[4,4]),0,.7,c,2,16)
    R.append(u)
cv2.imwrite("nets/chk.png",np.vstack(R))
