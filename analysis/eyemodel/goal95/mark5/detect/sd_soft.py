# shadow detector, rule 1: edge width (how many px the brightness needs to fall) and darkness, on the traced lashes of the page against the moving dark that is far from every traced lash
import sys,json,os;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from sd_move2 import *
def soft(g,w=19):
    m=cv2.medianBlur(g.astype(np.uint8),5).astype(np.float32);s=cv2.GaussianBlur(m,(0,0),1.2);l=np.log(np.maximum(s,6));gx,gy=cv2.Sobel(l,5,1,0,ksize=3)/8,cv2.Sobel(l,5,0,1,ksize=3)/8;G1=cv2.dilate(np.hypot(gx,gy),np.ones((w,w)));e=cv2.getStructuringElement(2,(w,w));dep=cv2.dilate(l,e)-cv2.erode(l,e);return dep/np.maximum(G1,1e-3),dep
def traced(f):
    P=[]
    for n in(f"_test/k_{f}.json",f"_test/t_{f}.json"):
        if not os.path.exists(n):continue
        j=json.load(open(n))
        for h in(j.get("g",[]) if "g" in j else j.get("old",[])+j.get("now",[])):
            if h and len(h.get("p",[]))>1:P.append(np.array(h["p"],float)[:,:2])
    return P
if __name__=="__main__":
    AL,AS=[],[]
    for f in FR:
        P=traced(f);r=run(f,G)
        if not P or r is None:continue
        q=np.concatenate(P);
        if q[:,0].min()>850:P=[p-[900,0] for p in P]
        c=np.zeros((1080,787),np.uint8);[cv2.polylines(c,[np.round(p).astype(np.int32)],False,1,1) for p in P]
        d,sh,th,ref=r;W,dep=soft(G[f]);dist=cv2.distanceTransform(1-c,cv2.DIST_L2,5);z=np.nan_to_num(d);L=(dist<2)&(z>.05);S=(dist>25)&(z>.05)&~th;S[:, 330:]=0;S[:600]=0
        AL.append(np.c_[W[L],z[L]]);AS.append(np.c_[W[S],z[S]]);print("frame %2d lines %d | traced lash: width %.1f px, dark %.2f (n %d) | far moving dark, left: width %.1f, dark %.2f (n %d)"%(f-42699,len(P),np.median(W[L]) if L.any() else np.nan,np.median(z[L]) if L.any() else np.nan,L.sum(),np.median(W[S]) if S.any() else np.nan,np.median(z[S]) if S.any() else np.nan,S.sum()))
    if AL:
        a,b=np.concatenate(AL),np.concatenate(AS)
        for k,n in((0,"width"),(1,"lightness")):
            u,v=a[:,k]*(1 if k==0 else -1),b[:,k]*(1 if k==0 else -1);r=np.random.default_rng(0);print(n,"tells them apart: AUC %.2f"%np.mean(r.choice(v,20000)>r.choice(u,20000)))
