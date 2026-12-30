# follow the frame 3 lashes into the shadow frames in small steps: 42611 -> 12 -> 13 -> 14 -> 15, each step one affine move of the whole clump, started from the previous one. Control: the same chain with the clump mirrored
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from feat import *
from scipy.optimize import differential_evolution as DE
from scipy.ndimage import map_coordinates as mc
O=[np.array(q) for q in json.load(open("detect/f42611.json"))];U=[q for q in O if q[:,1].min()>480 and q[0,0]>240];print(len(O),"->",len(U))
def net(f):
    n=cv2.imread(f"v/lashnet/{f}.png",0).astype(np.float32)/255;n=cv2.GaussianBlur(n,(0,0),1.5);return n-cv2.GaussianBlur(n,(0,0),9)
sc=lambda N,L:(lambda A:mc(N,[A[:,1],A[:,0]],order=1).mean())(np.vstack(L))
def mv(p,L):
    C=np.vstack(L).mean(0);dx,dy,r,sx,sy,k=p;R=np.array([[np.cos(r),-np.sin(r)],[np.sin(r),np.cos(r)]])@np.array([[sx,k],[0,sy]]);return[(q-C)@R.T+C+[dx,dy] for q in L]
def chain(L,seed):
    o=[(42611,L,sc(net(42611),L))]
    for f in(42612,42613,42614,42615):
        big=f==42612;B=[(-110,110),(-200,60),(-.6,.6),(.75,1.3),(.4,1.25),(-.5,.5)] if big else [(-50,50),(-50,50),(-.25,.25),(.85,1.18),(.75,1.25),(-.25,.25)]
        N=net(f);r=DE(lambda p:-sc(N,mv(p,L)),B,maxiter=100,popsize=14,seed=seed,tol=1e-6);L=mv(r.x,L);o.append((f,L,-r.fun));o[-1]+=(r.x.round(2).tolist(),)
    return o
c=np.vstack(U).mean(0)[0];M=[np.c_[2*c-q[:,0],q[:,1]] for q in U];A=[chain(U,s) for s in range(4)];Z=[chain(M,s) for s in range(3)]
for n,X in(("real",A),("mirror",Z)):
    for x in X:print(n,[round(float(t[2]),3) for t in x],x[1][3])
e=[np.hypot(*(np.vstack(a[-1][1])-np.vstack(b[-1][1])).T).mean() for i,a in enumerate(A) for b in A[:i]];print("where the 4 starts put the lashes in frame 7, differences px:",np.round(e,1))
b=max(A,key=lambda x:x[1][2]);R=[];z=1.5;json.dump([[t[0],[q.tolist() for q in t[1]]] for t in b],open("detect/chain.json","w"))
for t in b:
    y0=300 if t[0]>42611 else 440;p=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(t[0]),170)),8)[y0:y0+400,180:787],None,fx=z,fy=z,interpolation=2);g=p.copy()
    for i,q in enumerate(t[1]):
        k=((q-[180,y0]+.5)*z).astype(np.int32);co=tuple(int(v) for v in cv2.cvtColor(np.uint8([[[i*37%180,200,255]]]),cv2.COLOR_HSV2BGR)[0,0]);cv2.polylines(g,[k],0,co,1,16);cv2.putText(g,str(i+1),tuple(int(v) for v in k[-1]),0,.5,co,1,16)
    cv2.putText(p,"frame %d"%(t[0]-42608),(8,26),0,.8,(80,255,255),2);R.append(np.hstack([p,g]))
cv2.imwrite("nets/chk.png",np.vstack(R[:3]));cv2.imwrite("nets/chk2.png",np.vstack(R[3:]))
