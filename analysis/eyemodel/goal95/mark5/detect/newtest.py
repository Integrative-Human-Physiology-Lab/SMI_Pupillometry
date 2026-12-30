# LOCKED TEST on new moments: near lamp, h = 1.36 + .9 d + .2 d^2, nothing refitted. Rules in OPEN_QUESTIONS (written before this ran). One picture at a time (no averaging over frames), EyelashNet only
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from caster_slope import *
import newtrack as NT
from faint_look import fill
CN="detect/newtest_data.pkl";AB=(.9,.2);TB=np.median([np.array(t,float) for t in (G["T"] if not isinstance(G["T"],dict) else G["T"].values())],0)+[-2.78,0,0]
def prep1(a):
    f,p,new=a;fp,np_=(f"new/f/{f}.png",f"new/net/{f}.png") if new else (f"f/{f}.png",f"v/lashnet2/{f}.png");raw=cv2.imread(fp,0)[:,:787];net=cv2.imread(np_,0)[:,:787]
    g=cv2.medianBlur(raw,3).astype(np.float32);l=((net>50)|(g>170)|(g<30)).astype(np.uint8);b=cv2.dilate(l,np.ones((9,9)))>0;q=np.where(b,1,g/np.maximum(fill(g,b,30),1)).astype(np.float32);w=(~b).astype(np.float32);B=lambda s:cv2.GaussianBlur(np.where(b,0,q),(0,0),s)/np.maximum(cv2.GaussianBlur(w,(0,0),s),.05);D=np.clip(np.where(b,0,100*(B(16)-B(2))),-10,10).astype(np.float32)
    n=net.astype(np.float32)/255;m=(n>.3).astype(np.uint8);yy,xx=np.mgrid[:1080,:787];z=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((25,41),np.uint8));z[760:]=0;k,L_,st,_=cv2.connectedComponentsWithStats(z)
    if k<2:return f,None
    band=L_==1+st[1:,4].argmax();t=band&(n>.3);xs=np.flatnonzero(t.any(0));top=t[:,xs].argmax(0).astype(float)
    if len(xs)<150:return f,None
    co=np.polyfit((xs-390)/390,top,2)
    for _ in range(6):e=top-np.polyval(co,(xs-390)/390);j=(e<12)&(e>-25);co=np.polyfit((xs[j]-390)/390,top[j],2) if j.sum()>80 else co
    lid=np.polyval(co,(np.arange(787)-390)/390);d=(yy-lid[None])/np.sqrt(1+np.gradient(lid)**2)[None];l=(n>.2)&(d>-8)&(d<330)&cv2.dilate(band.astype(np.uint8),np.ones((5,5))).astype(bool);y,x=np.nonzero(l);iris=np.hypot(xx+900-p[0],yy-p[1])<415;lo=net>90;lo[:760]=False;first=np.where(lo.any(0),lo.argmax(0),800);first=cv2.erode(first.astype(np.float32)[None],np.ones((1,121)))[0];ok=~b&(d>30)&(d<420)&(yy<800)&(yy<first[None]-40)&~iris
    ly=yy-lid[None];lk=((ly>5)&(ly<330)&(raw<170)).astype(np.float32);nn=n.copy();nn[(ly<-5)|(ly>330)]=0
    return f,dict(D=D[::2,::2].astype(np.float16),ok=ok[::2,::2],xy=np.c_[x,y][::3].astype(np.float32),lid=lid,hp=NT.hp(raw)[::1,::1].astype(np.float16),n=cv2.resize(nn*lk,(394,540),interpolation=3).astype(np.float16),nk=cv2.resize(lk,(394,540),interpolation=3)>.5)
def clipd(a):
    """one clip -> frames kept, moves, dark maps, masks, lash picture. No shadow or lash match is looked at here"""
    name,fr,new=a;P=np.array([ZP[f] for f in fr],float);g=np.isfinite(P[:,0])
    if g.sum()<10:return name,None,"no pupil"
    P=np.c_[[np.interp(np.arange(len(fr)),np.flatnonzero(g),P[g,k]) for k in(0,1)]].T;R=dict(prep1((f,p,new)) for f,p in zip(fr,P));k=[f for f in fr if R[f] is not None and R[f]["ok"].sum()>3000]
    if len(k)<20:return name,None,"only %d frames with clear white"%len(k)
    m=np.median([np.median(R[f]["lid"][300:700]) for f in k]);i0=int(np.argmin([abs(np.median(R[f]["lid"][300:700])-m) for f in k]));U,s=NT.follow([R[f]["hp"].astype(np.float32) for f in k],R[k[i0]]["lid"],i0);q=[i for i in range(len(k)) if s[i]>.35]
    if len(q)<=25:return name,None,"lid followed in only %d frames"%len(q)
    f0=k[i0];return name,dict(fr=[k[i] for i in q],U=U[q],D=[R[k[i]]["D"].astype(np.float32) for i in q],ok=[R[k[i]]["ok"] for i in q],xy=[R[k[i]]["xy"] for i in q],n=[R[k[i]]["n"].astype(np.float32) for i in q],nk=[R[k[i]]["nk"].astype(np.float32) for i in q],lid=R[f0]["lid"],ref=R[f0]["xy"][::60],f0=f0),"ok, %d frames, lid moves y %.0f px"%(len(q),np.ptp(U[q][:,1]))
def masks(d,far):
    K=[]
    for ok,xy in zip(d["ok"],d["xy"]):m=np.ones((540,394),np.uint8);x,y=np.clip(xy.astype(int)//2,0,[393,539]).T;m[y,x]=0;q=cv2.distanceTransform(cv2.erode(m,np.ones((3,3))),2,5)*2;K.append(((ok>0)&(q>far)).astype(np.float32))
    return K
def lashpic(d,U):
    s=0;w=0
    for n,k,u in zip(d["n"],d["nk"],U):
        if np.hypot(*u)>40:continue
        s=s+sh(n,-u[0],-u[1]);w=w+sh(k,-u[0],-u[1])
    a=s/np.maximum(w,1);k=(w>.6*w.max()).astype(np.float32);A=np.zeros((940,600),np.float32);Q=A.copy();A[200:740,100:494]=bp(a);Q[200:740,100:494]=k;return A,Q
def ini2():
    global DN;cv2.setNumThreads(1);DN=pickle.load(open(CN,"rb"))
SS=(-4,0,4)
def match_(a):
    name,kind,seed=a;d=DN[name];rng=np.random.default_rng(1000+seed);K=masks(d,12);D=d["D"];U=d["U"];n=len(U)
    if kind=="scrambled lid":U=U[rng.permutation(n)]
    if kind=="slid pattern":dx,dy=rng.choice([-1,1])*rng.uniform(30,80),rng.uniform(-20,20);D=[cv2.warpAffine(z,np.float32([[1,0,dx],[0,1,dy]]),(394,540),borderMode=cv2.BORDER_REFLECT) for z in D]
    cd=cand(K,poses(U,d["ref"],TB),LI["near"],TB,d["lid"]);S,w=learn(D,pick(cd,*AB),range(n));W=w>.3*np.percentile(w[w>.5],90) if (w>.5).any() else w>9e9;A,KA=lashpic(d,d["U"]);B=bp(S,.8);r=range(-48,49,4) if kind=="real" else SS;return name,kind,seed,np.array([[cor(B,W,A,KA,x,y) for x in r] for y in r])
def predict_(name):
    d=DN[name];K=masks(d,30);D=d["D"];n=len(D);fa=np.array(d["fr"]);bl=np.arange(n)*4//n;o={}
    for kind in("real","scr"):
        v=[]
        for q in range(1 if kind=="real" else 3):
            U=d["U"] if kind=="real" else d["U"][np.random.default_rng(q).permutation(n)];m=pick(cand(K,poses(U,d["ref"],TB),LI["near"],TB,d["lid"]),*AB)
            for k in range(4):
                b=np.flatnonzero(bl==k);t=[i for i in range(n) if abs(fa[b]-fa[i]).min()>2]
                if len(t)>5 and len(b):v.append(score(D,m,b,learn(D,m,t)[0]))
        o[kind]=float(np.nanmean(v)) if v else np.nan
    return name,o
if __name__=="__main__":
    F={}
    for k,f in json.load(open("new/frames.json")):F.setdefault(k,[]).append(f)
    J=[("new %.1f min"%(v[0]/1800),v,True) for v in F.values()]+[("old clip %d"%(c+1),sorted(f for f in CL if CL[f]==c),False) for c in(0,1,4)]
    if not os.path.exists(CN):
        with Pool(3) as P:R=P.map(clipd,J,chunksize=1)
        for n,d,t in R:print("%-14s"%n,t)
        pickle.dump({n:d for n,d,_ in R if d is not None},open(CN,"wb"))
    print(len(pickle.load(open(CN,"rb"))),"clips kept")
