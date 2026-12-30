# X crossings found directly: two dark lines go straight through one point (all four arms dark, gaps between arms bright). Followed through the clip; in front = the line whose own darkness the centre keeps. Two separate frame sets must agree. Checks: planted crossings with known order in real pictures
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import json,numpy as np,cv2,pickle
from multiprocessing import Pool
import lash_all as LA
from scipy.ndimage import map_coordinates as mc
CL={f:c for c,f in json.load(open("frames.json"))};TH=np.arange(0,180,10);RR=np.arange(9,20,2.)
def pic(f):return np.log(cv2.GaussianBlur(np.minimum(cv2.medianBlur(cv2.imread(f"f/{f}.png",0)[:,:787],3),190).astype(np.float32),(0,0),1)+4)
def arms(g,x,y):
    """darkness of the 36 arms around (x, y) against the ring mean"""
    a=np.radians(np.arange(0,360,10));X=x+RR[:,None]*np.cos(a);Y=y+RR[:,None]*np.sin(a);v=mc(g,[Y,X],order=1);return v.mean(0),v.std(0)
def junc(g,x,y):
    v,_=arms(g,x,y);thr=np.median(v);w=np.maximum(v[:18],v[18:])   # both arms of a line must be dark: take the brighter arm
    o=[]
    for i in np.argsort(w):
        if w[i]>thr-.06:break
        if w[i]<=min(w[(i-1)%18],w[(i+1)%18]) and all(min(abs(i-j),18-abs(i-j))>=3 for j in o):o.append(i)
        if len(o)==2:break
    if len(o)<2:return None
    i,j=sorted(o);m1=(i+j)/2;gaps=[v[int(round(m1+k*9+ (0)))%36] for k in range(4)]
    if min(gaps)<max(w[i],w[j])+.05:return None
    c=mc(g,[np.array([y-1,y,y+1,y,y]),np.array([x,x,x,x-1,x+1])],order=1).mean();A=(v[i]+v[i+18])/2;B=(v[j]+v[j+18])/2;return i*10,j*10,float(A),float(B),float(c),float(thr)
def find(f):
    g=pic(f);n=cv2.imread(f"v/lashnet2/{f}.png",0)[:,:787];dk=cv2.GaussianBlur(g,(0,0),8)-g;loc=(dk>=cv2.dilate(dk,np.ones((7,7)))-1e-6)&(n>60)&(dk>.1);loc[:25]=loc[-25:]=False;loc[:,:25]=loc[:,-25:]=False;loc[700:]=False;o=[]
    for y,x in zip(*np.nonzero(loc)):
        r=junc(g,x,y)
        if r:o.append((x,y,*r))
    return o
def follow(a):
    f0,x,y=a;r0=junc(pic(f0),x,y);V=[]
    for h in [q for q in CL if CL[q]==CL[f0]]:
        m=LA.fld(f0,h)
        if m is None:continue
        u,v=m[0][y,x],m[1][y,x]
        if not(30<u<755 and 30<v<1040):continue
        g=pic(h);b=None
        for dy in range(-6,7,2):
            for dx in range(-6,7,2):
                r=junc(g,u+dx,v+dy)
                if r is None:continue
                e=[min(abs(r[k]-r0[k]),180-abs(r[k]-r0[k])) for k in(0,1)]
                if max(e)<=30 and (b is None or r[4]<b[4]):b=r
        if b:V.append((h,*b))
    return f0,x,y,V
def judge(V):
    V=np.array(sorted(V));bl=(np.arange(len(V))//2)%2;o=[]
    for q in(0,1):z=V[bl==q];A,B,c=np.median(z[:,3]),np.median(z[:,4]),np.median(z[:,5]);o.append((A-B,(c-A)/(B-A) if abs(B-A)>.02 else np.nan,c-min(A,B)))
    return o
def plant(seed):
    rng=np.random.default_rng(seed);f=int(rng.choice(list(CL)));I=cv2.imread(f"f/{f}.png",0)[:,:787].astype(np.float32);ok=0
    for _ in range(200):
        x,y=int(rng.integers(300,720)),int(rng.integers(500,720));p=I[y-26:y+27,x-26:x+27]
        if p.std()<9 and p.mean()>60:ok=1;break
    if not ok:return None
    t=rng.uniform(0,np.pi);d=rng.uniform(.6,1.57);yy,xx=np.mgrid[-26:27,-26:27];W=rng.uniform(1.8,3);al=[rng.uniform(.35,.65),0];al[1]=al[0]*rng.uniform(.4,.75);mode=int(rng.integers(3));L_=[np.exp(-((xx*np.sin(q)-yy*np.cos(q))/W)**4) for q in(t,t+d)];q=p.copy()
    col=[p.mean()*(1-a) for a in al];order=(1,0) if mode==0 else (0,1)
    if mode<2:
        for k in order:q=q*(1-L_[k])+col[k]*L_[k]           # opaque, last one in front
    else:q=q*(1-al[0]*L_[0])*(1-al[1]*L_[1])                # see-through: both add up
    J=I.copy();J[y-26:y+27,x-26:x+27]=cv2.GaussianBlur(q,(0,0),1.3)+rng.normal(0,2,q.shape);g=np.log(cv2.GaussianBlur(np.minimum(J,190),(0,0),1)+4);r=junc(g,x,y);return None if r is None else (mode,(r[4]-min(r[2],r[3]))/abs(r[2]-r[3]) if abs(r[2]-r[3])>.02 else np.nan)
if __name__=="__main__":
    with Pool(3) as P:
        S=[s for s in P.map(plant,range(600)) if s];print("planted (index 0 = darker line in front, 1 = paler in front, below 0 = add up):",{n:("n %d"%sum(s[0]==k for s in S),np.nanpercentile([s[1] for s in S if s[0]==k],[10,50,90]).round(2).tolist()) for k,n in enumerate(("dark in front","pale in front","add up"))})
        fs=sorted(CL)[::4];F=P.map(find,fs);C={}
        for f,o in zip(fs,F):
            for q in o:C.setdefault(CL[f],[]).append((f,*q))
        print("crossing candidates per clip",{c+1:len(v) for c,v in C.items()});seeds=[]
        for c,v in C.items():
            best=sorted(set(q[0] for q in v),key=lambda f:-sum(q[0]==f for q in v))[:3];seeds+=[(q[0],q[1],q[2]) for q in v if q[0] in best]
        R=P.map(follow,seeds,chunksize=2)
    K=[r for r in R if len(r[3])>=8];pickle.dump((S,K),open("detect/xjunc.pkl","wb"));G=[(r,judge(r[3])) for r in K];print(len(seeds),"followed,",len(K),"seen in 8+ frames")
    U=[(r,j) for r,j in G if min(abs(j[0][0]),abs(j[1][0]))>.08 and j[0][0]*j[1][0]>0];ix=lambda j:[z[2]/abs(z[0]) for z in j];q=np.array([ix(j) for _,j in U]) if U else np.zeros((0,2));print("lines different enough:",len(U))
    if len(U)>4:lab=lambda v:np.where(v<-.3,2,np.where(v<.5,0,1));a,b=lab(q[:,0]),lab(q[:,1]);print("index of the two sets: corr %.2f | same answer %d of %d | darker in front %d, paler in front %d, add up %d"%(np.corrcoef(q.clip(-3,3).T)[0,1],(a==b).sum(),len(a),((a==b)&(a==0)).sum(),((a==b)&(a==1)).sum(),((a==b)&(a==2)).sum()))
