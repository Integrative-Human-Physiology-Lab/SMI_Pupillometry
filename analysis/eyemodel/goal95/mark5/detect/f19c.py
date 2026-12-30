# smooth the frame 19 lines, settle them on the dark centre (max 6 px sideways), write lines_new.json (numbers 31+, shown in that frame only)
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from feat import *
from scipy.ndimage import map_coordinates as mc,gaussian_filter1d as gf
f=42627;O=[np.array(q) for q in json.load(open("detect/f42627.json"))];a=cv2.GaussianBlur(np.log(np.minimum(im(f),170).astype(np.float32)+8),(0,0),2);out=[];rep=[]
for n in(1,2,3,4,9,11,14,16,18,20,22):
    q=O[n-1]
    if n==9:q=q[2:]
    s=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];t=np.arange(0,s[-1],2.);p=np.c_[np.interp(t,s,q[:,0]),np.interp(t,s,q[:,1])];p=gf(p,5,axis=0,mode="nearest");d=np.gradient(p,axis=0);d/=np.linalg.norm(d,axis=1)[:,None]+1e-9;m=np.c_[-d[:,1],d[:,0]];k=np.arange(-6,6.1,.5)
    V=np.stack([mc(a,[p[:,1]+m[:,1]*j,p[:,0]+m[:,0]*j],order=1) for j in k],1);V=gf(V,4,axis=0,mode="nearest")+.0015*k**2;o=gf(k[V.argmin(1)],5,mode="nearest");p2=p+m*o[:,None];w=lambda z:np.mean([mc(a,[z[:,1]+m[:,1]*j,z[:,0]+m[:,0]*j],order=1).mean() for j in(-9,9)])-mc(a,[z[:,1],z[:,0]],order=1).mean()
    rep.append((n,round(float(w(p)),3),round(float(w(p2)),3),round(float(o.mean()),1)));out.append((n,p2[::4]))
print("old no, contrast before/after, sideways move:",rep)
L=json.load(open("lines.json"));L["lines"]=[q for q in L["lines"] if q["view"]!="clip2_f19"];O2=[]
for i,(n,p) in enumerate(out):no=31+i;O2.append((no,p));L["lines"].append(dict(line=no,n=str(no),view="clip2_f19",frame=f,only=1,pts=(p+[900,0]).round(1).tolist()))
L["version"]=str(int(L["version"])+1);json.dump(L,open("lines_new.json","w"));z=2.6;X=(230,555,787,860)
u=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(f),170)),8)[X[1]:X[3],X[0]:X[2]],None,fx=z,fy=z,interpolation=2);e=u.copy()
for no,p in O2:
    k=((p-X[:2]+.5)*z).astype(np.int32);c=tuple(int(v) for v in cv2.cvtColor(np.uint8([[[no*47%180,200,255]]]),cv2.COLOR_HSV2BGR)[0,0]);cv2.polylines(e,[k],0,c,2,16);cv2.putText(e,str(no),tuple(int(v) for v in k[-1]+[3,16]),0,.7,c,2,16)
cv2.imwrite("nets/chk.png",np.vstack([u,e]))
