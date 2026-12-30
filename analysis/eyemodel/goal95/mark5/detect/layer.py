# HAIR LAYER (generic, no traces, no clumps): every lash pixel of a frame is lifted h = 1.36 + a*d + b*d^2 mm above the eyeball (d = distance from the lid edge, mm), its shadow cast by a lamp and compared with the dark streaks on the clear white of the same frame
import sys,json,os,pickle,time;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2
from multiprocessing import Pool
G=json.load(open("geom.json"));POS,FW,RT,UP=(np.array(G[k],float) for k in("pos","fwd","rt","up"));W,H,F=G["W"],G["H"],G["F"];CACHE="detect/layer_data.pkl"
ZP=np.load("../../../fullrec/frames.npz",allow_pickle=True)["pupil_full"];CL={f:c for c,f in json.load(open("frames.json"))}
def ball(f):T=np.array(G["T"][CL[f]] if not isinstance(G["T"],dict) else G["T"][str(CL[f])],float);return T+[-2.78,0,0]
def prep(f):
    import boost2 as Bo
    r=Bo.make(f);b=r["b"][:,:787];w=(~b).astype(np.float32);a=np.where(b,0,r["g"][:,:787]).astype(np.float32);B=lambda s:cv2.GaussianBlur(a,(0,0),s)/np.maximum(cv2.GaussianBlur(w,(0,0),s),.05);D=np.clip(np.where(b,0,100*(B(16)-B(2))),-10,10).astype(np.float32)
    n=np.maximum(cv2.imread(f"v/lashnet2/{f}.png",0),cv2.imread(f"v/ucs/{f}.png",0))[:,:787].astype(np.float32)/255
    m=(n>.3).astype(np.uint8);yy,xx=np.mgrid[:1080,:787];p=ZP[f]
    # lid edge: upper border of the main lash band, per column (largest vertical run after closing), then a smooth curve
    q=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((25,41),np.uint8));q[760:]=0;k,L,st,_=cv2.connectedComponentsWithStats(q)
    if k<2:return f,None
    c=1+st[1:,4].argmax();band=L==c;xs=np.flatnonzero(band.any(0));top=np.array([np.flatnonzero(band[:,x]&(n[:,x]>.3))[:1].sum() if (band[:,x]&(n[:,x]>.3)).any() else np.nan for x in xs],float);g=np.isfinite(top);xs,top=xs[g],top[g]
    if len(xs)<150:return f,None
    co=np.polyfit((xs-390)/390,top,2)
    for _ in range(6):e=top-np.polyval(co,(xs-390)/390);j=(e<12)&(e>-25);co=np.polyfit((xs[j]-390)/390,top[j],2) if j.sum()>80 else co
    lid=np.polyval(co,(np.arange(787)-390)/390);d=(yy-lid[None])/np.sqrt(1+np.gradient(lid)**2)[None];l=(n>.2)&(d>-8)&(d<330)&cv2.dilate(band.astype(np.uint8),np.ones((5,5))).astype(bool)
    y,x=np.nonzero(l);bot=np.array([np.flatnonzero(l[:,i])[-1] if l[:,i].any() else 0 for i in range(787)]);ok=~b&(d>30)&(yy<800);iris=np.hypot(xx+900-p[0],yy-p[1])<415 if np.isfinite(p[0]) else np.zeros_like(ok)
    lo=cv2.imread(f"v/lashnet2/{f}.png",0)[:,:787]>90;lo[:760]&=False
    first=np.array([np.flatnonzero(lo[:,i])[0] if lo[:,i].any() else 800 for i in range(787)]);first=cv2.erode(first.astype(np.float32)[None],np.ones((1,121)))[0];ok&=yy<first[None]-40;ok&=~iris;ok&=d<420
    return f,dict(D=D[::2,::2].astype(np.float16),ok=ok[::2,::2],iris=iris[::2,::2],xy=np.c_[x,y][::3].astype(np.float32),w=n[y,x][::3],d=np.maximum(d[y,x][::3],0)/66.,lid=lid,ball=ball(f),pup=p)
def lift(P,h,C):
    sx=W-1-(P[:,0]+900-235);sy=H-P[:,1];v=FW+RT*((sx-W/2)/F)[:,None]+UP*((sy-H/2)/F)[:,None];v/=np.linalg.norm(v,axis=1)[:,None];c=POS-C;q=v@c;r=12+h;return POS+v*(-q-np.sqrt(np.maximum(q*q-(c@c)+r*r,1e-3)))[:,None]
def proj(X):c=X-POS;z=c@FW;return np.stack([W-1-(W/2+F*(c@RT)/z)+235-900,H-(H/2+F*(c@UP)/z)],-1)
def cast(X,L,C):v=X-L;v/=np.linalg.norm(v,axis=1)[:,None];c=L-C;q=v@c;D=q*q-c@c+144;o=proj(L+v*(-q-np.sqrt(np.maximum(D,0)))[:,None]);o[D<=0]=np.nan;return o
def shade(d,a,b,L,dx=0,flip=False):
    P=d["xy"].copy();P[:,0]+=dx
    if flip:P[:,0]=2*np.median(P[:,0])-P[:,0]
    X=lift(P,np.maximum(1.36+a*d["d"]+b*d["d"]**2,.1),d["ball"]);q=cast(X,np.asarray(L,float),d["ball"]);g=np.isfinite(q).all(1);i=np.round(q[g]/2).astype(int);u=(i[:,0]>=-20)&(i[:,0]<414)&(i[:,1]>=0)&(i[:,1]<540);S=np.bincount((i[u,1])*434+i[u,0]+20,d["w"][g][u],540*434).reshape(540,434).astype(np.float32);return 1-np.exp(-cv2.GaussianBlur(S,(0,0),1.5)*1.2)
def ncc(d,S):
    k=d["ok"];s=(cv2.GaussianBlur(S,(0,0),1)-cv2.GaussianBlur(S,(0,0),8))[:,20:414][k];v=d["D"][k].astype(np.float32)
    if s.std()<.004 or k.sum()<2000:return 0.
    s=s-s.mean();v=v-v.mean();return float((s*v).sum()/np.sqrt((s*s).sum()*(v*v).sum()+1e-9))
def light(az,el,r):a,e=np.radians([az,el]);return r*np.array([-np.sin(a)*np.cos(e),np.sin(e),-np.cos(a)*np.cos(e)])
def ini():
    global Dt;cv2.setNumThreads(1);Dt=pickle.load(open(CACHE,"rb"))
def job(a):
    f,HY=a;d=Dt[f];return f,[ncc(d,shade(d,h[0],h[1],h[2],*h[3:])) for h in HY]
if __name__=="__main__":
    t=time.time()
    if not os.path.exists(CACHE):
        with Pool(3) as P:D=dict(P.map(prep,sorted(CL),chunksize=6))
        D={f:v for f,v in D.items() if v is not None and v["ok"].sum()>3000};pickle.dump(D,open(CACHE,"wb"))
    ini();print({c+1:sum(CL[f]==c for f in Dt) for c in range(5)},"usable frames, %.0f s"%(time.time()-t));W_=[]
    for f in(50001,42617,42955,63460,42712,42718):
        if f not in Dt:print(f,"unusable");continue
        d=Dt[f];im=cv2.cvtColor(np.clip(128-d["D"].astype(np.float32)*12,0,255).astype(np.uint8),8);im[~d["ok"]]//=3;im=cv2.resize(im,(787,1080));[cv2.circle(im,(int(x),int(y)),1,(80,220,255),-1) for x,y in d["xy"][::4]];cv2.polylines(im,[np.c_[np.arange(787),d["lid"]].astype(np.int32)],False,(80,80,255),2);cv2.putText(im,str(f),(8,40),0,1.3,(80,255,80),3);W_.append(im[250:900])
    cv2.imwrite("nets/chk.png",cv2.resize(np.vstack([np.hstack(W_[:3]),np.hstack(W_[3:6])]) if len(W_)>=6 else np.hstack(W_),None,fx=.75,fy=.75))
