"""lash ID cards, after WhiskEras 2.0 (parametrization.cpp), GPL-3 idea rebuilt, no code copied.
base line = followed lash line (theirs: straight snout line). every line of our WhiskEras version in every SINGLE frame -> card: position on the lash line (px), angle to it, bend (parabola y = b x^2 in the lash's own axes), length.
output cards.pkl {frame: [dict(p,a,b,L,xm,D,fit,pts,uv)]}"""
import os,sys,json,pickle,numpy as np,cv2
import os,sys;sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))));import lashdata as LD
G95=LD.DATA;M=G95+"centreline/mark5/";os.chdir(M);sys.path[:0]=[LD.CODE+"mark5/detect",LD.CODE+"mark5",LD.CODE+"blend",LD.CODE+"idcard"]
import strand_trace as S
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
from concurrent.futures import ProcessPoolExecutor
OUT=G95+"idcard/";AMIN=float(os.environ.get("CARD_ANGLE","5"));NAME=os.environ.get("CARDS","cards.pkl")   # CARD_ANGLE=0: no angle rule (Valentin 2026-12-30), write under another CARDS name
FR=json.load(open("frames.json"));T=np.load(G95+"blend/top.npz");TOP={int(f):t for f,t in zip(T["f"],T["top"])}
def base(f):
    y=cv2.GaussianBlur(TOP[f][:787].astype(np.float32)[None],(0,0),10)[0].astype(float);x=np.arange(787.);u=np.r_[0,np.cumsum(np.hypot(1,np.diff(y)))];u-=np.interp(393,x,u);t=np.gradient(y);h=np.hypot(1,t);return np.c_[x,y],u,np.c_[1/h,t/h]
def touv(f,P,B=None):
    L,u,t=B or base(f);d,i=cKDTree(L).query(P);q=P-L[i];return np.c_[u[i]+(q*t[i]).sum(1),t[i,0]*q[:,1]-t[i,1]*q[:,0]]
def toxy(f,Q,B=None):
    L,u,t=B or base(f);x=np.interp(Q[:,0],u,L[:,0]);y=np.interp(Q[:,0],u,L[:,1]);tx=np.interp(Q[:,0],u,t[:,0]);ty=np.interp(Q[:,0],u,t[:,1]);return np.c_[x-ty*Q[:,1],y+tx*Q[:,1]]
def card(Q):
    """Q: points in (along, below) of the lash line, root first"""
    D=max(Q[:,1].min(),0);X=Q[:,0];Y=Q[:,1]-Q[:,1].min();n=min(10,len(Q)//3);v=Q[-n:].mean(0)-Q[:n].mean(0);a=np.arctan2(v[1],v[0]);m=(Q[0]+Q[-1])/2;m=np.array([m[0],m[1]-Q[:,1].min()]);p=m[0]-m[1]/np.tan(a) if abs(np.sin(a))>.05 else m[0]
    ax=lambda q:(np.cos(q[1])*(X-q[0])+np.sin(q[1])*Y,-np.sin(q[1])*(X-q[0])+np.cos(q[1])*Y)
    def r(q):s,h=ax(q);return q[2]*100*0+q[2]*s*s/100-h
    o=least_squares(r,[p,a,0.],loss="soft_l1",f_scale=1.5,x_scale=[10,.1,.1]);p,a,b=o.x;s,h=ax(o.x);xm=np.abs(s).max();b/=100;z=np.linspace(0,xm,60);L=np.trapezoid(np.sqrt(1+(2*b*z)**2),z);y0=Q[:,1].min()
    return dict(p=p-y0/np.tan(a) if abs(np.sin(a))>.05 else p,a=a,b=b,L=L+max(y0,0),xm=xm,D=y0,fit=float(np.median(np.abs(r([p,a,b*100])))))
def curve(c,n=30):      # card -> points (along, below)
    s=np.linspace(0,c["xm"],n);h=c["b"]*s*s;p0=c["p"]+(c["D"]/np.tan(c["a"]) if abs(np.sin(c["a"]))>.05 else 0);return np.c_[p0+np.cos(c["a"])*s-np.sin(c["a"])*h,c["D"]+np.sin(c["a"])*s+np.cos(c["a"])*h]
def frame(f):
    B=base(f);G=dict(lid=B[0][:,1],m=np.zeros(2),C=[np.array([[1.,0],[0,1],[0,0]])]);o=[]
    for c in S.frame_strands(cv2.imread(f"f/{f}.png",0),G,0,5,782):
        if len(c)<8 or np.hypot(*(c[-1]-c[0]))<25:continue
        Q=touv(f,c,B);Q=Q if Q[0,1]<=Q[-1,1] else Q[::-1]
        try:k=card(Q)
        except Exception:continue
        if AMIN and not(np.radians(AMIN)<k["a"]<np.radians(180-AMIN)) or abs(k["b"])>.02 or k["fit"]>4:continue
        o.append({**k,"pts":c,"uv":Q})
    return f,sorted(o,key=lambda k:k["p"])
if __name__=="__main__":
    with ProcessPoolExecutor(10) as ex:C=dict(ex.map(frame,[f for c,f in FR],chunksize=4))
    pickle.dump(C,open(OUT+NAME,"wb"))
    for c in range(5):
        F=[f for k,f in FR if k==c];print("clip",c,"cards per frame",[len(C[f]) for f in F])
    A=[k for v in C.values() for k in v];print("cards",len(A),"median misfit of the card to its own line %.2f px, 90 %% below %.2f"%(np.median([k["fit"] for k in A]),np.percentile([k["fit"] for k in A],90)))
    print("position %d..%d px, angle %d..%d deg, bend %.4f..%.4f, length %d..%d px"%(*np.percentile([k["p"] for k in A],[5,95]),*np.degrees(np.percentile([k["a"] for k in A],[5,95])),*np.percentile([k["b"] for k in A],[5,95]),*np.percentile([k["L"] for k in A],[5,95])))
    if not os.path.exists("f/42992.png"):print("CARDSDONE");sys.exit()
    f=42992;im=cv2.cvtColor(cv2.createCLAHE(2.,(8,8)).apply(cv2.imread(f"f/{f}.png",0)),8);Z=2;y0=690;a=cv2.resize(im[y0:1072,:787],None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC);b=a.copy()
    for i,k in enumerate(C[f]):
        col=tuple(int(v) for v in cv2.cvtColor(np.uint8([[[(i*47)%180,190,255]]]),cv2.COLOR_HSV2BGR)[0,0]);q=((toxy(f,curve(k))-[0,y0])*Z).astype(np.int32);cv2.polylines(b,[q],False,col,2,cv2.LINE_AA)
    cv2.imwrite(OUT+"cards_42992.png",np.vstack([a,b]));print("CARDSDONE")
