# the good frame 3 lashes, smoothed, followed 42610..42626. Check: go forward to 42626 and come back to 42611 (round trip), and mirrored control
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from feat import *
from scipy.optimize import differential_evolution as DE
from scipy.ndimage import map_coordinates as mc,gaussian_filter1d as gf
O=[np.array(q) for q in json.load(open("detect/f42611.json"))];KEEP=[2,5,8,10,12,13,14];U=[]
for n in KEEP:
    q=O[n-1];q=q[2:] if n==12 else q;s=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];t=np.arange(0,s[-1],2.);U.append(gf(np.c_[np.interp(t,s,q[:,0]),np.interp(t,s,q[:,1])],5,axis=0,mode="nearest"))
NC={}
def net(f):
    if f not in NC:n=cv2.imread(f"v/lashnet/{f}.png",0).astype(np.float32)/255;n=cv2.GaussianBlur(n,(0,0),1.5);NC[f]=n-cv2.GaussianBlur(n,(0,0),9)
    return NC[f]
sc=lambda N,L:(lambda A:float(mc(N,[A[:,1],A[:,0]],order=1).mean()))(np.vstack(L))
def mv(p,L,C):
    dx,dy,r,sx,sy,k=p;R=np.array([[np.cos(r),-np.sin(r)],[np.sin(r),np.cos(r)]])@np.array([[sx,k],[0,sy]]);return[(q-C)@R.T+C+[dx,dy] for q in L]
BIG=[(-110,110),(-200,200),(-.6,.6),(.75,1.3),(.6,1.6),(-.5,.5)];SM=[(-50,50),(-50,50),(-.25,.25),(.85,1.18),(.75,1.3),(-.25,.25)]
def step(L,g,big,seed):
    N=net(g);C=np.vstack(L).mean(0);r=DE(lambda p:-sc(N,mv(p,L,C)),BIG if big else SM,maxiter=100,popsize=14,seed=seed,tol=1e-6);return mv(r.x,L,C),-r.fun
def run(L,F,seed,a=42611):
    o={a:(L,sc(net(a),L))};p=a
    for g in F:L,s=step(L,g,{p,g}=={42611,42612} or 42610 in(p,g),seed);o[g]=(L,s);p=g
    return o
if __name__=="__main__":
    S=[run(U,range(42612,42627),s) for s in(0,1,2)];B=run(U,[42610],0);c=np.vstack(U).mean(0)[0];M=run([np.c_[2*c-q[:,0],q[:,1]] for q in U],range(42612,42627),0)
    d=lambda a,b:np.hypot(*(np.vstack(a)-np.vstack(b)).T).mean()
    print("frame 2: score %.3f"%B[42610][1])
    for f in range(42611,42627):print("frame %2d score %.3f  mirrored %.3f  starts agree within %.1f px"%(f-42608,S[0][f][1],M[f][1],max(d(S[0][f][0],S[k][f][0]) for k in(1,2))))
    K=run(S[0][42626][0],range(42625,42610,-1),5,a=42626);print("round trip 3 -> 18 -> 3: off by",{f-42608:round(float(d(K[f][0],S[0][f][0])),1) for f in(42625,42621,42618,42615,42612,42611)})
    A={**S[0],**{42610:B[42610]}};json.dump({str(f):[q[::4].round(2).tolist() for q in A[f][0]] for f in A},open("detect/chain2.json","w"));R=[];z=1.3
    for f in(42610,42612,42615,42618,42621,42623,42625,42626):
        y0=550 if f==42610 else 300;p=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(f),170)),8)[y0:y0+390,230:787],None,fx=z,fy=z,interpolation=2);g=p.copy()
        for i,(n,q) in enumerate(zip(KEEP,A[f][0])):
            k=((q-[230,y0]+.5)*z).astype(np.int32);co=tuple(int(v) for v in cv2.cvtColor(np.uint8([[[i*25,220,255]]]),cv2.COLOR_HSV2BGR)[0,0]);cv2.polylines(g,[k],0,co,1,16);cv2.putText(g,str(51+i),tuple(int(v) for v in k[-1]),0,.5,co,1,16)
        cv2.putText(p,"frame %d"%(f-42608),(8,26),0,.8,(80,255,255),2);R.append(np.hstack([p,g]))
    cv2.imwrite("nets/chk.png",np.vstack(R[:4]));cv2.imwrite("nets/chk2.png",np.vstack(R[4:]))
