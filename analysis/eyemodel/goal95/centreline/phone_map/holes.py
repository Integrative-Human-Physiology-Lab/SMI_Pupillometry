import numpy as np,cv2,json,sys
from scipy.optimize import minimize
Z=np.load("full.npz");T=json.load(open("tracks.json"));LN=["K1","K2","K3","N4","N5"];rg=np.random.default_rng(0)
# moment: clip start, still frames, track name, shadow box (raw) = sclera under the streaks, right of the limbus and below the lash tips
P=json.load(open("../../physics/data/partly.json"))
MO=[("50009",49993,(50007,50011),"b"),("50041",49993,(50040,50042),"b2"),("42616",42609,(42615,42618),"d"),("42955",42943,(42954,42957),"e")]
def dark(im):
    L=-np.log(np.clip((np.minimum(im,235)-14)/241,.01,1))/.45;hot=(im-cv2.medianBlur(im.astype(np.uint8),9))>18;L=L.astype(np.float32);b=cv2.GaussianBlur(L,(0,0),2.);m=cv2.dilate(hot.astype(np.uint8),np.ones((5,5)))>0;L[m]=cv2.medianBlur(L,5)[m];return L
hp=lambda L,s0=2.,s1=22.:cv2.GaussianBlur(L,(0,0),s0)-cv2.GaussianBlur(L,(0,0),s1)
D={}
for k,c,(a,b),t in MO:
    im=Z[str(c)][a-c:b-c+1].astype(np.float32).mean(0);L=hp(dark(im));tr={q:np.array(T[t][k][q]) for q in LN}
    ref=tr["K1"][-1];D[k]=dict(L=L,tr=tr,ref=ref,im=im)
gx,gy=np.meshgrid(np.arange(-105,45,3.),np.arange(28,125,3.));G=np.stack([gx.ravel(),gy.ravel()],1)     # box relative to K1's tip: same box in every moment, set before any fit
def pt(d,flip=False):
    q=G+d["ref"];v=cv2.remap(d["L"],q[:,0].astype(np.float32),q[:,1].astype(np.float32),1).ravel();v=v.reshape(gx.shape);v=v[:,::-1] if flip else v;return ((v-v.mean())/v.std()).ravel()
C0=G.mean(0)
def smap(d,p):    # shadow point -> lash point, both relative to K1 tip
    return (G-C0)@np.array([[p[0],p[1]],[p[2],p[3]]]).T+p[4:]
def score(d,p,v):
    A=np.array([[p[0],p[1]],[p[2],p[3]]]);sv=np.linalg.svd(A)[1];pen=max(0,sv[0]-2.2)+max(0,.45-sv[1])*3+max(0,-np.linalg.det(A))*5
    q=smap(d,p);# must stay inside the lash band: between the traced roots and tips, x from K1 to N5
    o=np.maximum(0,q[:,0]-330)+np.maximum(0,-60-q[:,0])+np.maximum(0,-75-q[:,1])+np.maximum(0,q[:,1]-(.55*q[:,0]+5));pen+=o.mean()/8
    s=cv2.remap(d["L"],(q[:,0]+d["ref"][0]).astype(np.float32),(q[:,1]+d["ref"][1]).astype(np.float32),1,borderMode=cv2.BORDER_REPLICATE).ravel();return -(v*(s-s.mean())/(s.std()+1e-6)).mean()+pen
def fit(ds,vs,n):
    f=lambda p:np.mean([score(d,p,v) for d,v in zip(ds,vs)]);R=[]
    S=[]
    for _ in range(n):
        th=rg.uniform(-1.9,1.9);sh=rg.uniform(-1,1);a,b=np.exp(rg.uniform(-.7,.7,2));A=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])@np.array([[a,sh],[0,b]]);p=np.r_[A.ravel(),rg.uniform(-20,280),rg.uniform(-60,120)];S.append((f(p),p))
    S.sort(key=lambda t:t[0])
    for s,p in S[:14]:r=minimize(f,p,method="Nelder-Mead",options=dict(maxiter=500,initial_simplex=p+np.vstack([np.zeros(6),np.diag([.15,.15,.15,.15,10,10])])));R.append((r.fun,r.x))
    return sorted(R,key=lambda t:t[0])
N=1500;ks=list(D);ds=[D[k] for k in ks];out={}
for name,sel in [("50009",[0]),("all four together",[0,1,2,3])]:
    r=fit([ds[i] for i in sel],[pt(ds[i]) for i in sel],N);m=fit([ds[i] for i in sel],[pt(ds[i],True) for i in sel],N);out[name]=r[0][1].tolist()
    print(name,"real best",[round(-x[0],3) for x in r[:6]],"| shadow mirrored (null)",[round(-x[0],3) for x in m[:6]],flush=True)
    # nulls: the shadow of the real moment, lashes shifted along: use box on plain sclera to the right
    for j in(0,1,2):
        p=r[j][1];A=np.array([[p[0],p[1]],[p[2],p[3]]]);k="50009";h=np.array([[1297.3,712.4],[1225,802.8]]);dref=D[k]["ref"]+(np.array(T["b"]["49997"]["K1"][-1])-D[k]["ref"]);q=(h-dref-C0)@A.T+p[4:];qq=np.linspace(q[0],q[1],9)
        dist={l:round(float(np.mean([np.min(np.linalg.norm(D[k]["tr"][l]-D[k]["ref"]-z,axis=1)) for z in qq])),1) for l in LN};print("   map",j+1,"score",round(-r[j][0],3),"Valentin's streak lands",dist,"A",A.round(2).tolist())
json.dump(out,open("holes.json","w"))
