# boosted picture, version 2: every frame is evened out on its own first (divided by its smooth brightness, lashes masked), then averaged with soft edges, only with neighbours where the lid moved < MV px against this frame
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2,lash_all as L
from faint_look import fill
from multiprocessing import Pool
MV=16
def one(h):
    g=cv2.medianBlur(L.rd(f"f/{h}.png").astype(np.uint8),3).astype(np.float32);l=((L.rd(f"v/lashnet2/{h}.png")>50)|(L.rd(f"v/ucs/{h}.png")>50)|(g>170)|(g<30)).astype(np.uint8);b=cv2.dilate(l,np.ones((9,9)))>0;q=np.where(b,1,g/np.maximum(fill(g,b,30),1)).astype(np.float32);w=np.clip(cv2.distanceTransform((~b).astype(np.uint8),2,3)/8,0,1).astype(np.float32);return q,w,b
def frames(f,half=4):
    o=[]
    for d in sorted(range(-half,half+1),key=abs):
        h=f+d
        if L.CL.get(h)!=L.CL[f]:continue
        m=L.fld(f,h)
        if m is None:continue
        mv=0 if d==0 else float(np.median(np.hypot(m[0]-L.x_,m[1]-L.y_)[380:760,150:700]))
        if mv<=MV:o.append((d,m,mv))
    return o[:7]
def make(f,parts=False):
    P=[];F=frames(f) or [(0,(L.x_,L.y_),0)]
    for d,m,mv in F:
        q,w,b=one(f+d)
        if d:q=cv2.remap(q,m[0],m[1],1,borderMode=cv2.BORDER_REPLICATE);w=cv2.remap(w,m[0],m[1],1,borderValue=0)
        P.append((d,q,w))
    own=one(f)[2]
    def avg(S):
        W=sum(w for _,_,w in S);n=sum(q*w for _,q,w in S)/np.maximum(W,1e-3);bad=(W<.25*len(S));return np.where(bad,1,n).astype(np.float32),bad
    g,bad=avg(P);r=dict(g=g,b=bad|own,n=len(P))
    if len(P)>=4:A,ba=avg(P[::2]);B,bb=avg(P[1::2]);r["db"]=ba|bb|own;r["d"]=np.where(r["db"],0,(A-B)/2).astype(np.float32)
    return r
def pic(f):
    r=make(f);k=(~r["b"]).astype(np.float32);s=1.3 if r["n"]>3 else 1.8 if r["n"]>1 else 2.6;g=cv2.GaussianBlur(np.where(r["b"],1,r["g"])*k,(0,0),s)/np.maximum(cv2.GaussianBlur(k,(0,0),s),.05);e=np.clip(128-(1-g)*1024,0,255);e[r["b"]]=60;im=np.zeros((1080,960),np.uint8);im[:,:787]=e;cv2.imwrite(f"v/shadowboost/{f}.png",im);return f,r["n"]
if __name__=="__main__":
    import os,time;os.makedirs("v/shadowboost",exist_ok=True);t=time.time();cv2.setNumThreads(1)
    with Pool(10) as p:N=dict(p.map(pic,[f for c,f in L.V.L],chunksize=4))
    print("286 frames %.0f s"%(time.time()-t));[print("clip",c+1,"frames averaged: median",np.median([n for f,n in N.items() if L.CL[f]==c]),"| single frame only",sum(n==1 for f,n in N.items() if L.CL[f]==c)) for c in range(5)]
    h=lambda v,f:cv2.imread(f"v/{v}/{f}.png",0)[380:860,:787];T=[np.hstack([h("shadowboost",f),h("shadowboost2",f)]) for f in(42613,42620,42623,42985,42709,42721)];cv2.imwrite("nets/chk.png",cv2.resize(np.vstack(T),None,fx=.75,fy=.75,interpolation=3))
