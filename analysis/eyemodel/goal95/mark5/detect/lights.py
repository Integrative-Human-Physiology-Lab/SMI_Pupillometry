# Which light(s)? 6 lashes x 6 stripes x all light directions. For each: best height along the lash (3 knots, SAME in both lid positions) -> px between stripe and thrown shadow. Then assign lashes to stripes with 1, 2, 3 lights.
import sys,json,itertools,warnings,time;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect");warnings.filterwarnings("ignore")
import numpy as np,cv2
from multiprocessing import Pool
from shadow_engine import cast,T_,LAMP,U
HR=json.load(open("detect/hairs.json"));FR={"low":"42617","high":"42623"}
WP={"low":dict(k1=[(325,525),(318,570),(309,608)],k2=[(367,518),(350,565),(341,603),(331,623)],k3=[(397,542),(388,575),(380,625),(350,652)],s1=[(460,582),(457,620),(450,660),(447,690)],s2=[(513,628),(508,670),(505,715)],s3=[(578,645),(580,690),(581,720)]),
"high":dict(k1=[(306,400),(300,440),(295,485)],k2=[(350,428),(330,455),(313,483)],k3=[(402,425),(372,460),(352,500)],s1=[(449,480),(440,530),(438,570),(429,603)],s2=[(499,518),(496,565),(494,612)],s3=[(560,545),(564,590),(566,630)])}
def rs(q,n):q=np.array(q,float);L=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];u=np.linspace(0,L[-1],n);return np.c_[np.interp(u,L,q[:,0]),np.interp(u,L,q[:,1])]
def snap(n,q,w=7):
    H=np.load(f"detect/stripe_{n}.npz")["H"];g=cv2.GaussianBlur(H,(0,0),2.5);p=rs(q,14);o=[]
    for x,y in p:v=[g[int(y),int(x)+d]-.0012*abs(d) for d in range(-w,w+1)];o.append(int(np.argmax(v))-w)
    o=cv2.GaussianBlur(np.array(o,np.float32)[:,None],(1,5),0)[:,0];p[:,0]+=o;t=[g[int(y),int(x)]-max(0,0)-.5*(g[int(y),int(x)-14]+g[int(y),int(x)+14]) for x,y in p];return p,float(np.mean(t))
ST={n:{k:snap(n,q) for k,q in d.items()} for n,d in WP.items()};SN=list(WP["low"]);LS="ABCDEF"
HZ=np.array([.3,.8,1.3,1.8,2.4,3,3.7,4.5,5.4,6.4,7.5]);KN=np.array([(a,b,c) for a in HZ for b in HZ for c in HZ if abs(a-2*b+c)<=3.0])
def Ld(az,el,d=90):a,e=np.radians(az),np.radians(el);return T_+d*np.array([np.sin(a)*np.cos(e),np.sin(e),-np.cos(a)*np.cos(e)])
NP=30;u=np.linspace(0,1,NP);B=np.c_[np.clip(1-2*u,0,None),1-np.abs(2*u-1),np.clip(2*u-1,0,None)];HP=KN@B.T
def table(q,L):  # shadow of every lash point at every height
    return np.stack([cast(q,np.full(len(q),h),L)-[900,0] for h in HZ],1)
def pairres(a):
    kind,arg=a;L=Ld(*arg) if kind=="dir" else LAMP[arg];out=np.full((6,6,2),np.nan);bh=np.zeros((6,6,3))
    i=np.clip(np.searchsorted(HZ,HP)-1,0,len(HZ)-2);w=(HP-HZ[i])/(HZ[i+1]-HZ[i]);J=np.arange(NP)
    for li,l in enumerate(LS):
        D=np.zeros((2,6,len(KN)))
        for ni,n in enumerate(("low","high")):
            q=rs(HR[FR[n]][l][3 if l!="F" else 1],NP);t=table(q,L);X=t[J[None],i]*(1-w[...,None])+t[J[None],i+1]*w[...,None]      # hyp x NP x 2
            X=np.where(np.isfinite(X),X,1e4);M=(X[:,1:]+X[:,:-1])/2;X=np.concatenate([X,M],1).astype(np.float32)
            for si,s in enumerate(SN):
                p=ST[n][s][0][::2].astype(np.float32);d=((X[:,None]-p[None,:,None])**2).sum(-1);D[ni,si]=np.minimum(np.sqrt(d.min(2)),40).mean(1)
        for si in range(6):
            z=D[:,si].mean(0)+.15*np.abs(KN[:,0]-2*KN[:,1]+KN[:,2]);j=int(z.argmin());out[li,si]=D[:,si,j];bh[li,si]=KN[j]
    return kind,arg,out,bh
if __name__=="__main__":
    print("stripe darkness (log contrast):",{n:{k:round(v[1],3) for k,v in d.items()} for n,d in ST.items()})
    G=[("dir",(az,el)) for az in range(-85,86,5) for el in range(-40,61,5)]+[("lamp",k) for k in LAMP];t=time.time()
    with Pool(3) as P_:R=P_.map(pairres,G,chunksize=8)
    print(len(G),"lights in %.0f s"%(time.time()-t))
    np.savez_compressed("detect/lights.npz",arg=np.array([r[1] if r[0]=="dir" else (999,list(LAMP).index(r[1])) for r in R]),res=np.array([r[2] for r in R]),h=np.array([r[3] for r in R]))
