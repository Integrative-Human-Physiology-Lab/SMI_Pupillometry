import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox"]
from focus import *
A=json.load(open("detect/trident.json"));K=json.load(open("detect/ktip.json"));raw={}
def report(nm,fr,get):
    R={}
    for f in fr:
        im=load("raw",f)
        for k,q in get(f).items():R.setdefault(k,[]).append(width(im,q))
    for k,v in R.items():
        v=np.array(v);good=v[...,3]>.06;s=np.where(good,v[...,2],np.nan);a=np.nanmedian(s,0);print(nm,k,"sigma along line (start to tip):",np.round(a,1).tolist(),"| dip",np.round(np.median(v[...,3],0),2).tolist(),"| n",good.sum(0).tolist())
        m=np.nanmedian(a);lo,hi=np.nanpercentile(np.nanmedian(s,1),[10,90]);e=to_depth(m);print("     typical %.1f px (frames %.1f to %.1f) -> defocus %.1f px, distance %.1f or %.1f mm"%(m,lo,hi,*e))
fr=[str(42608+n) for n in(31,32,33,34,35,36,37,38,39)]
def get(f):
    d={"trident "+k:v for k,v in A[f].items()};k=np.array(K[str(int(f)-42608)]);x=k[:,0]-900;d["K edge before crossing"]=k[(x>640)&(x<705)];d["K tip after crossing"]=k[(x>735)&(x<766)];return d
report("AFTER",fr,get)
B=json.load(open("toolbox/test_before.json"));L=[str(42608+n) for n in(7,8,9,10,11)]
report("BEFORE",L,lambda f:{k:B[f][k] for k in("65","66","67","68","71","72")})
# occlusion: light let through next to and at the crossing, on the lined-up average
at=lambda im,p:float(cv2.remap(cv2.GaussianBlur(im,(0,0),1),np.float32([[p[0]]]),np.float32([[p[1]]]),1)[0,0])
O=[]
for f in fr:
    im=np.log(Yl(load("raw",f))).astype(np.float32);k=np.array(K[str(int(f)-42608)])-[900,0];d=rs(A[f]["?"])-[900,0];t=rs(A[f]["end"])-[900,0];ex=np.vstack([d[-8:],np.linspace(d[-1],t[0],30),t[:8]]);D=np.hypot(*(ex[:,None]-k[None]).transpose(2,0,1));i,j=np.unravel_index(D.argmin(),D.shape);x=k[j]
    on=lambda q,a,b:np.min([at(im,p) for p in q if a<=np.hypot(*(p-x))<=b] or [np.nan]);med=lambda q,a,b:np.median([at(im,p) for p in q if a<=np.hypot(*(p-x))<=b] or [np.nan])
    O.append([med(k[:j],14,30),med(k[j:],14,30),med(ex[:i],14,30),med(t,14,30),med(k,0,4),at(im,x+[-14,16]),at(im,x+[26,-16])])
O=np.array(O);print("crossing, log light (median over frames, +- spread):");[print("  %-22s %.2f +- %.2f"%(n,np.nanmedian(O[:,i]),np.nanstd(O[:,i]))) for i,n in enumerate(("K before crossing","K after crossing","lash before (above K)","piece below K","AT the crossing","open eye lower left","gap upper right"))]
