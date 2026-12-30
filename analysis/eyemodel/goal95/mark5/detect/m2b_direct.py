# M2b. place of a lash straight from the video: strip along the lash (offsets -8..8, .25 px) from every frame of the opening in common coordinates, background taken out, averaged; best line (offset + tilt) within 2.5 px of the joint place, below 1 px. planted lines (3, 5, 8 grey, with frame jitter .35 px) in the same real strips at free spots. halves of an opening compared
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/m2_error.py").read();exec(s.split('\nif __name__=="__main__":')[0])
import cv2,os
from scipy.ndimage import map_coordinates as mc,gaussian_filter1d as g1
QF=np.arange(-8,8.01,.25);SH=np.arange(-2.5,2.51,.1);TI=np.arange(-1.5,1.51,.25)
def affs():
    O=pickle.load(open("detect/strand_all.pkl","rb"));Cc=np.concatenate([np.asarray(c,float) for c in O["C"]]);co={}
    for f,o in O["OUT"].items():
        X=np.concatenate([np.asarray(x,float) for x in o["X"]]);A=np.c_[Cc,np.ones(len(Cc))];w=np.ones(len(X))   # common -> frame
        for _ in range(6):c=np.linalg.lstsq(A*w[:,None],X*w[:,None],rcond=None)[0];w=1/np.sqrt(np.maximum(1,np.hypot(*(X-A@c).T)/.7))
        co[int(f)]=c
    return co
def strips(e,Yj,AF):   # frames x lash: list of (points x offsets)
    o=[]
    for f in H[ep==e]:
        f=int(f)
        if f not in AF:continue
        p=("fresh2/" if f>=56000 else "fresh/")+f"{f}.png";I=cv2.imread(p if os.path.exists(p) else f"f/{f}.png",0)
        if I is None:continue
        I=cv2.GaussianBlur(I.astype(np.float32),(0,0),.5);r=[]
        for i in range(N):
            P=Yj[i][:,None]+QF[None,:,None]*NO[i];q=np.c_[P.reshape(-1,2),np.ones(P.shape[0]*len(QF))]@AF[f];r.append(mc(I,[q[:,1],q[:,0]],order=1,mode="nearest").reshape(P.shape[:2]))
        o.append(r)
    return o
KW=np.exp(-.5*(np.arange(-4,4.01,.25)/1.1)**2);KW-=KW.mean();KW/=np.abs(KW).sum()
def line(Q,c0=0.,wide=2.5):   # Q averaged strip -> offset, tilt, strength
    Q=Q-g1(Q,16,axis=1);Q=g1(Q,3,axis=0);R=-np.apply_along_axis(lambda v:np.convolve(v,KW,"same"),1,Q);n=len(R);u=np.linspace(-1,1,n);b=(-1e9,0,0)
    R=np.clip(R,-1e9,np.quantile(R,.97));
    for t in TI:
        x=(c0+SH[None]+t*u[:,None]-QF[0])/.25;v=mc(R,[np.repeat(np.arange(n)[:,None],len(SH),1),x],order=1).mean(0)-.02*np.abs(SH)-.03*abs(t);k=v.argmax()
        if v[k]>b[0]:
            d=0.
            if 0<k<len(SH)-1:d=.05*(v[k-1]-v[k+1])/(v[k-1]-2*v[k]+v[k+1]+1e-9)
            b=(v[k],c0+SH[k]+np.clip(d,-.1,.1),t)
    return b
def job2(e):
    AF=affs();T=dens(np.nonzero(ep==e)[0]);Uc,S_=cost(T,.012);z,m=solve(Uc,.02,.4);Yj=[list(moves(al[i]))[z[i]][1] for i in range(N)];st=strips(e,Yj,AF);h=len(st)//2;r=np.random.default_rng(int(e));o=[];pl=[]
    if h<2:return e,len(st),None,None
    av=lambda S,i:np.mean([q[i] for q in S],0)
    for i in range(N):
        a,b,c=(line(av(S,i)) for S in(st,st[:h],st[h:]));o.append((a[1],b[1],c[1],a[2],b[2],c[2],a[0],m[i],S_[i,z[i]]))
        n=len(Yj[i]);u=np.linspace(-1,1,n)
        for amp in(3,5,8):
            true=r.uniform(-1.5,1.5);tl=r.uniform(-.8,.8);sp=r.choice([-4.,4.]);S=[]
            for q in st:x=QF[None]-(sp+true+tl*u[:,None]+r.normal(0,.35));S.append([q[i]-amp*np.exp(-.5*(x/1.1)**2)])
            y=[line(np.mean([w[0] for w in v],0),sp,2.) if 0 else line(np.mean([w[0] for w in v],0),sp) for v in(S,S[:h],S[h:])];pl.append((amp,y[0][1]-sp-true,y[1][1]-y[2][1]))
    return e,len(st),np.array(o),np.array(pl)
if __name__=="__main__":
    with ProcessPoolExecutor(8) as ex:R=[r for r in ex.map(job2,Lg) if r[2] is not None]
    print("openings, frames",[(int(r[0]),r[1]) for r in R]);P=np.concatenate([r[3] for r in R]);O_=np.concatenate([r[2] for r in R])
    for a in(3,5,8):k=P[:,0]==a;e=np.abs(P[k,1]);d=np.abs(P[k,2]);print("PLANTED %d grey: error mean/median %.2f/%.2f px, off by > 1 px %.2f | halves differ %.2f/%.2f"%(a,e.mean(),np.median(e),(e>1).mean(),d.mean(),np.median(d)))
    d=np.abs(O_[:,1]-O_[:,2]);r=np.random.default_rng(0);ch=np.abs(O_[:,1]-r.permutation(O_[:,2]))
    print("REAL halves differ, mean/median px: all %.2f/%.2f | chance (other lash) %.2f/%.2f"%(d.mean(),np.median(d),ch.mean(),np.median(ch)))
    for nm,c in(("strength in the video",6),("margin of the joint place",7),("match on traced lines",8)):
        for q in(.5,.75):k=O_[:,c]>=np.quantile(O_[:,c],q);print("   best %.0f %% by %-26s %.2f/%.2f, within .3 px %.2f"%(100*(1-q),nm,d[k].mean(),np.median(d[k]),(d[k]<.3).mean()))
    pickle.dump(R,open("detect/m2b_direct.pkl","wb"));print("DIRECTDONE")
