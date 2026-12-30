# lines from the lash network in clip 2 frame 19 (42627): thin the ridges, cut at junctions, join pieces that continue straight
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from feat import *
from skimage.morphology import skeletonize
from scipy.ndimage import convolve,map_coordinates
f=int(sys.argv[1]) if len(sys.argv)>1 else 42627
n=cv2.imread(f"v/lashnet/{f}.png",0).astype(np.float32);print(n.shape,n.max())
g=cv2.GaussianBlur(n,(0,0),1.2);bg=cv2.GaussianBlur(n,(0,0),7)
S=skeletonize((g>bg*1.05)&(g>.18*n.max()));K=np.ones((3,3));nb=convolve(S.astype(int),K,mode="constant")-1
J_=S&(nb>2);T=S&~cv2.dilate(J_.astype(np.uint8),np.ones((3,3))).astype(bool)
c,Lb=cv2.connectedComponents(T.astype(np.uint8),connectivity=8);P=[]
for i in range(1,c):
    y,x=np.nonzero(Lb==i)
    if len(y)<9:continue
    q=np.c_[x,y].astype(float);u=np.linalg.svd(q-q.mean(0),full_matrices=False)[2][0];u=u if u[1]>0 else -u;q=q[np.argsort(q@u)];P.append(q)
def dr(q,e,k=12):
    z=q[-k:] if e else q[:k];v=z[-1]-z[0];return v/(np.linalg.norm(v)+1e-9)
while True:
    b=None
    for i,a in enumerate(P):
        for j,d in enumerate(P):
            if i==j:continue
            v=d[0]-a[-1];r=np.linalg.norm(v)
            if r>22:continue
            m=dr(a,1);w=dr(d,0);v=v/(r+1e-9);co=min(m@w,(m@v) if r>4 else 1,(w@v) if r>4 else 1)
            if co<.86:continue
            s=r*(1.5-co)
            if b is None or s<b[0]:b=(s,i,j)
    if b is None:break
    _,i,j=b;q=np.vstack([P[i],P[j]]);P=[p for k,p in enumerate(P) if k not in(i,j)]+[q]
O=[]
for q in P:
    s=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))]
    if s[-1]<38:continue
    t=np.linspace(0,s[-1],max(6,int(s[-1]/8)));q=np.c_[np.interp(t,s,cv2.GaussianBlur(q[:,:1].astype(np.float32),(1,9),2)[:,0]),np.interp(t,s,cv2.GaussianBlur(q[:,1:].astype(np.float32),(1,9),2)[:,0])];O.append(q)
O.sort(key=lambda q:q[0,0]);print(len(P),"pieces ->",len(O),"lines");json.dump([q.round(2).tolist() for q in O],open(f"detect/f{f}.json","w"))
a=cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(f),170)),8);A=np.vstack(O);X=(max(int(A[:,0].min())-40,0),int(A[:,1].min())-40,int(A[:,0].max())+30,int(A[:,1].max())+30);z=2.4
u=cv2.resize(a[X[1]:X[3],X[0]:X[2]],None,fx=z,fy=z,interpolation=2);e=u.copy();rng=np.random.default_rng(1)
for i,q in enumerate(O):
    k=((q-X[:2]+.5)*z).astype(np.int32);co=tuple(int(v) for v in cv2.cvtColor(np.uint8([[[i*37%180,200,255]]]),cv2.COLOR_HSV2BGR)[0,0]);cv2.polylines(e,[k],0,co,2,16);cv2.putText(e,str(i+1),tuple(int(v) for v in k[-1]+[2,14]),0,.6,co,2,16)
cv2.imwrite("nets/chk.png",np.vstack([u,e]))
