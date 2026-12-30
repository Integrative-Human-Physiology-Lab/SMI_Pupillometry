# as k5_fit.py, but only the band Valentin's saved fit follows; every fit starts near his heights or anywhere, shadow mass outside the band counts against it. clump K, clip 5: page sliders (lamp, top, bottom, bulge, tilt, up) fitted to the darkness in frame 22 only; checked on other frames; control = clump moved sideways / mirrored
import sys,json,numpy as np,cv2,warnings;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect");warnings.filterwarnings("ignore")
import shadow_engine as SE
from outline_single import dark
from multiprocessing import Pool
SE.T_=np.array(SE.G["T"][4]);FR=[42713,42715,42717,42718,42719,42720,42721,42722,42723];D={f:json.load(open(f"_test/k_{f}.json")) for f in FR};S=3;X0,X1,Y0,Y1=60,560,470,740;LO=np.array([0,0,-3,-5,-10.]);HI=np.array([8,8,5,5,25.])
KL={f:[(np.array(q["p"],float),np.array(q["uv"],float)) for q in D[f]["g"]] for f in FR};O={}
def th(f,k,lamp,dx=0,mir=0):
    L=SE.LAMP[lamp]+[0,k[4],0];c=np.vstack([p for p,_ in KL[f]])[:,0].mean();o=[]
    for p,u in KL[f]:
        q=p+[dx,0]
        if mir:q=np.c_[2*c-p[:,0]+dx,p[:,1]]
        o.append(SE.cast(q,np.maximum(0,k[0]+(k[1]-k[0])*u[:,1]+4*u[:,1]*(1-u[:,1])*k[2]+(u[:,0]-.5)*k[3]),L))
    return o
def ob(f):
    g=cv2.imread(f"f/{f}.png",0).astype(np.float32);s,d=dark(g);g=g[:,:787];sm=cv2.GaussianBlur(g,(0,0),1);b=cv2.GaussianBlur(g,(0,0),9);bad=((b-sm)>7).astype(np.uint8)       # thin dark = lashes themselves
    bad=cv2.dilate(bad,np.ones((7,7),np.uint8));bad|=cv2.dilate((g>150).astype(np.uint8),np.ones((15,15),np.uint8))
    for p,_ in KL[f]:cv2.polylines(bad,[(p-[900,0]).astype(np.int32)],False,1,11)
    k=np.vstack([p for p,_ in KL[f]])-[900,0];x=np.arange(787);lx=np.zeros(787)
    for a,y in zip(k[:,0].astype(int),k[:,1]):lx[a]=max(lx[a],y)
    j=np.where(lx>0)[0];env=np.interp(x,j,lx[j]);Y=np.arange(1080)[:,None];ok=(bad==0)&(Y>np.minimum(env,lx.max()-25)[None]+4);ok=ok[Y0:Y1,X0:X1].astype(np.uint8)
    o=cv2.resize(ok,None,fx=1/S,fy=1/S,interpolation=0)>0;d=cv2.resize(d[Y0:Y1,X0:X1].astype(np.float32),None,fx=1/S,fy=1/S,interpolation=3);w=o.astype(np.float32);W=cv2.GaussianBlur(w,(0,0),14)+1e-6;return dict(ok=o,w=w,W=W,y=(d-cv2.GaussianBlur(d*w,(0,0),14)/W)[o],d=d)
for f in FR:O[f]=ob(f)
YY,XX=np.mgrid[:90,:167];XW,YW=XX*S+X0,YY*S+Y0;BAND=(XW>120)&(XW<330)&(YW>520)&(YW<680)&~((XW<190)&(YW<575))
def mp(f,L):
    m=np.zeros(O[f]["ok"].shape,np.uint8)
    for q in L:
        q=q[np.isfinite(q).all(1)]
        if len(q)>1:cv2.polylines(m,[np.round((q-[900+X0,Y0])/S*16).astype(np.int32)],False,255,2,cv2.LINE_AA,4)
    return cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),1.8)
def sc(f,L):
    A=O[f];m=mp(f,L);b=BAND&A["ok"];tot=m[A["ok"]].sum()
    if (m[b]>.02).sum()<250 or m[b].sum()<.75*tot:return -1.      # at least 75 % of the visible shadow inside the band
    x=(m-cv2.GaussianBlur(m*A["w"],(0,0),14)/A["W"])[b];y=A["d"]-cv2.GaussianBlur(A["d"]*A["w"],(0,0),14)/A["W"];y=y[b];x=x-x.mean();y=y-y.mean();return float((x*y).sum()/np.sqrt((x*x).sum()*(y*y).sum()+1e-12))
def fit(job):
    lamp,dx,mir,seed=job;r=np.random.default_rng(seed);f=42721;C=[]
    for i_ in range(5000):k=LO+(HI-LO)*r.random(5) if i_%2 else np.clip(np.array([2.4,6,-1.2,.4,-1])+np.array([1.5,1.5,1.5,2,5])*r.normal(size=5),LO,HI);C.append((sc(f,th(f,k,lamp,dx,mir)),k))
    C.sort(key=lambda q:-q[0]);R=[]
    for v,k in C[:12]:
        st=np.array([1,1,1,1,3.])
        for i in range(260):
            q=np.clip(k+st*r.normal(size=5),LO,HI);w=sc(f,th(f,q,lamp,dx,mir))
            if w>v:v,k=w,q
            if i%65==64:st=st*.5
        R.append((v,np.round(k,1).tolist()))
    R.sort(key=lambda q:-q[0]);k=R[0][1];return lamp,dx,mir,R[:5],{g:round(sc(g,th(g,k,lamp,dx,mir)),2) for g in FR}
if __name__=="__main__":
    d=[np.abs(a-np.array(b)).max() for a,b in zip(th(42721,[0,3.7,-2,-3.1,18],"near"),D[42721]["his"]) if len(a)==len(b)];print("same as the page, max px off:",round(max(d),2))
    for n,l,k in(("now on the page","near",[0,3.7,-2,-3.1,18]),("his saved fit of frame 19","near",[2.4,6,-1.2,.4,-1])):print(n,{g:round(sc(g,th(g,k,l)),2) for g in FR})
    J=[(l,0,0,s) for l in("near","far","temporal") for s in(0,1)]+[(l,dx,0,0) for l in("near","far") for dx in(60,-60,110,-110)]+[(l,0,1,0) for l in("near","far")]
    with Pool(6) as P:R=P.map(fit,J,chunksize=1)
    for l,dx,m,b,t in R:print("%-9s shift %4d mirror %d | best %.2f %s | other frames %s"%(l,dx,m,b[0][0],b[0][1],t),flush=True)
    json.dump([(l,dx,m,b,t) for l,dx,m,b,t in R],open("detect/k5_band.json","w"))
    B={l:max((r for r in R if r[0]==l and r[1]==0 and r[2]==0),key=lambda r:r[3][0][0]) for l in("near","far","temporal")};g=cv2.imread("f/42721.png",0)[:,:787].astype(float);z=2;x0,y0,x1,y1=60,400,480,720;c=cv2.resize(cv2.cvtColor(np.clip((g-8)*1.7,0,255).astype(np.uint8),8)[y0:y1,x0:x1],None,fx=z,fy=z,interpolation=2);T=[]
    for n,l,k in(("picture",None,None),("his saved setting, near","near",[2.4,6,-1.2,.4,-1]),("best near","near",B["near"][3][0][1]),("best far","far",B["far"][3][0][1])):
        e=c.copy()
        if l:
            for q in th(42721,k,l):q=q[np.isfinite(q).all(1)];cv2.polylines(e,[np.round((q-[900+x0,y0])*z).astype(np.int32)],False,(255,220,60),1,16)
        cv2.putText(e,n,(8,24),0,.7,(0,0,0),4,16);cv2.putText(e,n,(8,24),0,.7,(80,255,255),2,16);T.append(e)
    cv2.imwrite("nets/chk.png",np.vstack([np.hstack(T[:2]),np.hstack(T[2:])]))
