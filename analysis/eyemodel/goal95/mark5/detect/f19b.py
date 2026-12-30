# carry the frame 19 lashes back to the shadow frames, two ways: (A) the page's lid motion; (B) direct affine search on the lash-network picture from 42627. Score = network response under the lines
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from feat import *
from scipy.optimize import differential_evolution as DE
from scipy.ndimage import map_coordinates as mc
O=[np.array(q) for q in json.load(open("detect/f42627.json"))];keep=[1,2,3,4,9,11,13,14,16,18,20,22];U=[O[i-1] for i in keep];C=np.vstack(U).mean(0);print("centre",C.round())
def net(f):n=cv2.imread(f"v/lashnet/{f}.png",0).astype(np.float32)/255;return cv2.GaussianBlur(n,(0,0),1.5)
def sc(N,L):
    A=np.vstack(L);v=mc(N,[A[:,1],A[:,0]],order=1,mode="constant");return v.mean()
def aff(p,L):
    dx,dy,r,sx,sy,k=p;R=np.array([[np.cos(r),-np.sin(r)],[np.sin(r),np.cos(r)]])@np.array([[sx,k],[0,sy]]);return[(q-C)@R.T+C+[dx,dy] for q in L]
def search(f,L,B,x0=None,seed=0):
    N=net(f);b=cv2.GaussianBlur(N,(0,0),9);N=N-b
    fn=lambda p:-sc(N,aff(p,L));r=DE(fn,B,maxiter=90,popsize=14,seed=seed,x0=x0,tol=1e-6);return r.x,-r.fun
wide=[(-160,160),(-260,120),(-.7,.7),(.7,1.4),(.3,1.4),(-.6,.6)];mir=[np.c_[2*C[0]-q[:,0],q[:,1]] for q in U];R=[]
print("frame 19 itself %.3f"%sc(net(42627)-cv2.GaussianBlur(net(42627),(0,0),9),U))
for f in(42626,42625,42621):
    a=[search(f,U,wide,seed=s) for s in range(3)];m=[search(f,mir,wide,seed=s)[1] for s in range(2)];a.sort(key=lambda t:-t[1]);print(f,"real",[round(t[1],3) for t in a],"mirrored",np.round(m,3),"| best",a[0][0].round(2),"| 2nd",a[1][0].round(2))
    z=1.6;pic=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(f),170)),8)[300:720,240:787],None,fx=z,fy=z,interpolation=2);e=pic.copy()
    for i,q in zip(keep,aff(a[0][0],U)):
        k=((q-[240,300]+.5)*z).astype(np.int32);co=tuple(int(v) for v in cv2.cvtColor(np.uint8([[[i*37%180,200,255]]]),cv2.COLOR_HSV2BGR)[0,0]);cv2.polylines(e,[k],0,co,1,16);cv2.putText(e,str(i),tuple(int(v) for v in k[-1]),0,.5,co,1,16)
    cv2.putText(pic,"frame %d"%(f-42608),(8,26),0,.8,(255,255,255),2);R.append(np.hstack([pic,e]))
cv2.imwrite("nets/chk.png",np.vstack(R))
