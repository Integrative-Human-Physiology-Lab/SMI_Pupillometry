# rule 1, measured fairly: profile ACROSS the stripe averaged ALONG it (+-14 px), Gaussian fit -> sigma and depth. Calibrated on planted stripes of known sigma at the shadow's own depth.
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from sd_soft import *
from scipy.ndimage import map_coordinates as mc
from scipy.optimize import curve_fit
def ori(l,s=7):
    gx,gy=cv2.Sobel(l,5,1,0)/8,cv2.Sobel(l,5,0,1)/8;b=lambda a:cv2.GaussianBlur(a,(0,0),s);return .5*np.arctan2(2*b(gx*gy),b(gx*gx)-b(gy*gy))      # across direction
def prof(l,x,y,t):
    n=np.arange(-26,27.);a=np.arange(-14,15,2.)[:,None];X=x+n*np.cos(t)-a*np.sin(t);Y=y+n*np.sin(t)+a*np.cos(t);p=np.median(mc(l,[Y,X],order=1,mode="nearest"),0)
    f=lambda n,A,m,s,c,k:c+k*n-A*np.exp(-(n-m)**2/2/s**2)
    try:q,_=curve_fit(f,n,p,(.1,0,6,p.max(),0),bounds=([.02,-8,1,0,-.05],[2,8,22,9,.05]),maxfev=400)
    except Exception:return None
    e=np.std(p-f(n,*q));return (q[2],q[0],e) if q[0]>3*e and q[2]<21 else None
def logim(g):return np.log(np.maximum(cv2.GaussianBlur(cv2.medianBlur(g.astype(np.uint8),5).astype(np.float32),(0,0),.8),6))
def meas(l,t,pts):r=[prof(l,x,y,t[int(y),int(x)]) for x,y in pts];return np.array([k for k in r if k]).reshape(-1,3),len(pts)
if __name__=="__main__":
    rng=np.random.default_rng(0);B=G[42721].astype(np.float32);y,x=np.mgrid[:1080,:787].astype(np.float32)
    for s in(4,8,12,16):
        for a in(.08,.15):
            o=[]
            for _ in range(10):
                x0,y0=rng.uniform(300,520),rng.uniform(700,740);H=np.clip(B*(1-a*np.exp(-((x-x0-(y-y0)*.4)/1.077)**2/2/s**2)),0,255);l=logim(H);m,_=meas(l,ori(l),[(x0+(dy*.4),y0+dy) for dy in(-15,0,15)]);o+=list(m[:,0])
            print("planted sigma %2d, %2.0f %% dark: measured %.1f (quarter range %.1f-%.1f), fitted %d of 30"%(s,100*a,*(np.percentile(o,[50,25,75]) if o else [np.nan]*3),len(o)))
    LA,SA=[],[]
    for f in(42709,42711,42713,42715,42718,42721):
        P=traced(f);r=run(f,G);
        if not P or r is None:continue
        if np.concatenate(P)[:,0].min()>850:P=[p-[900,0] for p in P]
        c=np.zeros((1080,787),np.uint8);[cv2.polylines(c,[np.round(p).astype(np.int32)],False,1,1) for p in P];D=cv2.distanceTransform(1-c,cv2.DIST_L2,5);z=np.nan_to_num(r[0]);l=logim(G[f]);t=ori(l)
        rd=(cv2.GaussianBlur(z,(0,0),3)>=cv2.dilate(cv2.GaussianBlur(z,(0,0),3),np.ones((9,9)))-.004)
        for M,A in(((D<2)&(z>.05),LA),((D>25)&(z>.05)&~r[2]&rd&(x<330)&(y>600),SA)):
            q=np.argwhere(M)[:,::-1]
            if len(q)<5:continue
            q=q[rng.choice(len(q),min(150,len(q)),False)];m,n=meas(l,t,q);A.append(np.c_[m,np.full(len(m),f)])
            print("frame %2d %-14s fitted %3d of %3d: sigma %.1f px (%.1f-%.1f), dark %.2f"%(f-42699,"traced lash" if A is LA else "moving dark",len(m),n,*(np.percentile(m[:,0],[50,25,75]) if len(m) else [np.nan]*3),np.median(m[:,1]) if len(m) else np.nan))
    a,b=np.concatenate(LA),np.concatenate(SA);auc=lambda u,v:np.mean(rng.choice(v,20000)>rng.choice(u,20000));print("AUC width %.2f, weakness %.2f"%(auc(a[:,0],b[:,0]),auc(-a[:,1],-b[:,1])))
    print("per frame AUC width:",{int(f)-42699:round(float(auc(a[a[:,3]==f,0],b[b[:,3]==f,0])),2) for f in np.unique(b[:,3]) if (a[:,3]==f).any()})
