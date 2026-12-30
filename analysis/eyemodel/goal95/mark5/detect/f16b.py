# place the 3D clump (shape fixed from joint3d) in frames 12..18: only 6 numbers per frame, searched on lash network + curve network. Controls: the clump flipped left-right, same search. Agreement between starts = is the answer unique?
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from joint3d2 import *
from feat import im
import cv2
from scipy.ndimage import map_coordinates as mc
from scipy.optimize import differential_evolution as DE
S=json.load(open("detect/joint3d_v2.json"));h=np.array(S["h"]);X=[P3(h[i],i) for i in range(7)];m11=np.array(S["M"]["11"]);cx=np.vstack(X)[:,0].mean();XF=[np.c_[2*cx-x[:,0],x[:,1:]] for x in X]
def ev(f):
    o=0
    for k,w in(("lashnet",.5),("ucs",.5)):n=cv2.imread(f"v/{k}/{42608+f}.png",0).astype(np.float32)/255;n=cv2.GaussianBlur(n,(0,0),2);o=o+w*(n-cv2.GaussianBlur(n,(0,0),12))
    return o
def sc(E,Y,m):
    P=[place(y,m) for y in Y];v=[mc(E,[p[:,1],p[:,0]],order=1,mode="constant",cval=-.2).mean() for p in P];return np.mean(v)
def search(f,Y,s):
    E=ev(f);B=[(m11[0]-.1,m11[0]+.55),(m11[1]-.25,m11[1]+.25),(m11[2]-.3,m11[2]+.3),(m11[3]-1.5,m11[3]+1.5),(m11[4]-1.5,m11[4]+1.5),(m11[5]-1.5,m11[5]+1.5)]
    r=DE(lambda m:-sc(E,Y,m)+.004*np.sum((m[3:]-m11[3:])**2),B,maxiter=120,popsize=12,seed=s,tol=1e-6);return r.x,sc(E,Y,r.x)
if __name__=="__main__":
    R=[]
    for f in(11,13,16):
        a=[search(f,X,s) for s in range(3)];b=[search(f,XF,s)[1] for s in range(2)];a.sort(key=lambda t:-t[1]);p0=np.vstack([place(x,a[0][0]) for x in X]);print("frame",f,"real",[round(float(t[1]),3) for t in a],"flipped",np.round(b,3),"starts apart px",[round(float(np.hypot(*(np.vstack([place(x,t[0]) for x in X])-p0).T).mean()),1) for t in a[1:]],"" if f!=11 else "distance to the traced lashes %.1f px"%np.mean([er(place(X[i],a[0][0]),11,i) for i in range(7)]),flush=True)
        y0=380 if f==11 else 330;z=1.7;T=[]
        for im_ in(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(42608+f),170)),cv2.imread(f"v/ucs/{42608+f}.png",0)):
            u=cv2.resize(cv2.cvtColor(im_,8)[y0:y0+370,300:787],None,fx=z,fy=z,interpolation=2)
            for i,x in enumerate(X):q=place(x,a[0][0]);k=((q-[300,y0]+.5)*z).astype(np.int32);c=(255,150,60) if nm[i] in("68","71","72") else (80,220,255);cv2.polylines(u,[k],0,c,1,16);cv2.putText(u,nm[i],tuple(int(v) for v in k[-1]),0,.45,c,1,16)
            T.append(u)
        cv2.putText(T[0],"frame %d"%f,(8,26),0,.8,(80,255,255),2);R.append(np.hstack(T))
    cv2.imwrite("nets/chk.png",np.vstack(R))
