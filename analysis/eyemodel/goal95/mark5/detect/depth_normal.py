# depth from motion using ONLY the movement across each lash (movement along a smooth hair is not observable: aperture problem). n_i . (x_it - A_t P_i - b_t - c_t Z_i) = noise, solved by alternation.
# judged on: same Z in two stretches tracked separately (before / after the blink) against 14 wrong matches; and the same on PLANTED depths (each motion strand its own height 1.4-4 mm, lid turn 4.7 deg per 100 px, noise as measured, sliding along the lash as measured)
import pickle,numpy as np,cv2
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
D=pickle.load(open("detect/layer_data.pkl","rb"));X=np.arange(787);lidat=lambda f:D[min(D,key=lambda q:abs(q-f))]["lid"]
def load(nm,fr):
    z=np.load(f"nets/{nm}.npz");F=list(z["frames"]);k=z["fb"]<1.;T=z["tr"][:,k].astype(float);q=min(D,key=lambda f:abs(f-fr));t0=F.index(q);P=T[t0];dd=P[:,1]-np.interp(P[:,0],X,D[q]["lid"]);s=(dd>-15)&(dd<200)&(P[:,0]<740);T=T[:,s];_,u=np.unique((T[t0]/2).round(),axis=0,return_index=True);T=T[:,u];P=T[t0]
    g=cv2.imread(f"f/{q}.png",0).astype(np.float32);g=cv2.GaussianBlur(np.log(g+4),(0,0),1.5);gx,gy=cv2.Sobel(g,5,1,0),cv2.Sobel(g,5,0,1);J=[cv2.GaussianBlur(a,(0,0),4.) for a in(gx*gx,gy*gy,gx*gy)];x,y=P.round().astype(int).T;a,b,c=(j[y,x] for j in J);th=.5*np.arctan2(2*c,a-b);n=np.c_[np.cos(th),np.sin(th)];co=np.sqrt((a-b)**2+4*c*c)/(a+b+1e-12);return dict(T=T,P=P,n=n,co=co,t0=t0,F=F,f=q)
def solve(d,T,it=60):
    P,n,t0=d["P"],d["n"],d["t0"];k=d["co"]>.5;Pc=(P-P.mean(0))/50;B=np.c_[Pc,np.ones(len(P))];Y=np.einsum("tij,ij->ti",T-P,n);H=len(T);rng=np.random.default_rng(0);best=None
    for s in range(6):
        Z=rng.standard_normal(len(P)) if s else np.linalg.svd((Y-Y.mean(0)),full_matrices=False)[2][0]*len(P)**.5;W=np.ones_like(Y)*k
        for _ in range(it):
            Z=Z-B@np.linalg.lstsq(B[k],Z[k],rcond=None)[0];Z/=Z[k].std();M=np.concatenate([B[:,:,None]*n[:,None,:],Z[:,None,None]*n[:,None,:]],1).reshape(len(P),-1);C=np.stack([np.linalg.lstsq(M*W[t][:,None]**.5,Y[t]*W[t]**.5,rcond=None)[0] for t in range(H)]);c=C[:,6:];base=C[:,:6]@M[:,:6].T;q=c@n.T;R=Y-base;Z=(W*q*R).sum(0)/((W*q*q).sum(0)+1e-3*(q*q).sum(0).mean());r=R-q*Z;m=np.median(np.abs(r[:,k]))+1e-9;W=k/np.maximum(1,np.abs(r)/(2*m))
        L=np.abs(r[:,k]).mean()
        if best is None or L<best[0]:best=(L,Z.copy(),np.abs(R[:,k]).mean(),(W*q*q).sum(0))
    return best
def rob(P,v):
    B=np.c_[P-P.mean(0),np.ones(len(P))];w=np.ones(len(v))
    for _ in range(8):C=np.linalg.lstsq(B*w[:,None],v*w,rcond=None)[0];r=v-B@C;w=1/np.maximum(1,np.abs(r)/(1.5*np.median(np.abs(r))+1e-9))
    return r
U,V=load("mt4a",50006),load("mt4",50040);c_=lambda d:np.c_[d["P"][:,0],d["P"][:,1]-np.interp(d["P"][:,0],X,lidat(d["f"]))]
Pu,Pv=c_(U),c_(V);Tu=cKDTree(Pu);best=min((Tu.query(Pv+[a,b])[0].clip(0,6).mean(),a,b) for a in range(-12,13,2) for b in range(-12,13,2));sh=np.array(best[1:])
def compare(zu,zv,lab):
    def r(e):
        i=np.array([j for j in range(len(Pv)) if V["co"][j]>.5]);d,m=Tu.query(Pv[i]+sh+[e,0]);k=(d<3)&(U["co"][m]>.5);i,m=i[k],m[k];return (abs(spearmanr(rob(V["P"][i],zu[m]),rob(V["P"][i],zv[i]))[0]),k.sum())
    w=[r(e)[0] for e in list(range(-80,-19,10))+list(range(20,81,10))];a,n=r(0);print("%-34s same depth in both stretches %.2f (%d points) | wrong matches best %.2f median %.2f | as good %d of %d"%(lab,a,n,max(w),np.median(w),sum(x>=a for x in w),len(w)),flush=True);return a
su,sv=solve(U,U["T"]),solve(V,V["T"]);print("left over across the lash, px, before -> after one depth: %.2f -> %.2f | %.2f -> %.2f"%(su[2],su[0],sv[2],sv[0]));compare(su[1],sv[1],"REAL")
# planted: strands = patches of points by position (same patch in both stretches)
rng=np.random.default_rng(1)
for rep in range(3):
    ang=np.radians(35);w=Pu@np.array([np.cos(ang),-np.sin(ang)]);w2=(Pv+sh)@np.array([np.cos(ang),-np.sin(ang)]);h=rng.uniform(1.4,4.,400);hz=lambda q:h[((q+600)/9).astype(int)]
    res=[]
    for d,q in((U,w),(V,w2)):
        z=hz(q);lid=np.array([lidat(f)[500] for f in d["F"]]);th=np.radians(4.7*(lid-lid[d["t0"]])/100);base=np.stack([d["P"]@0+0 if False else np.zeros_like(d["P"]) for _ in lid]);T=d["P"][None]+base;T[...,1]+=(lid-lid[d["t0"]])[:,None]+57.4*z[None]*np.sin(th)[:,None];T+=rng.normal(0,.3,T.shape);tt=np.c_[-d["n"][:,1],d["n"][:,0]];T+=np.cumsum(rng.normal(0,.5,T.shape[:2]),0)[...,None]*tt[None];T[d["t0"]]=d["P"];s=solve(d,T);res.append((s[1],abs(spearmanr(rob(d["P"],s[1])[d["co"]>.5],rob(d["P"],z)[d["co"]>.5])[0])))
    compare(res[0][0],res[1][0],"PLANTED %d (true depth %.2f / %.2f)"%(rep,res[0][1],res[1][1]))
pickle.dump((U,V,su,sv,sh),open("detect/depth_normal.pkl","wb"))
