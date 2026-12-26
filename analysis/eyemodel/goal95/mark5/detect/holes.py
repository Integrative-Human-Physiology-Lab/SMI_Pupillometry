# Valentin's holes: throw the clump's own PICTURE (dark lashes, bright gaps) onto the eye through the height map; its gaps must land on the bright holes of the shadow
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):from c2fit_core import *
gx,gy=np.meshgrid(np.arange(lo[0]-4,hi[0]+5,3),np.arange(lo[1]-4,hi[1]+5,3));H0=np.c_[gx.ravel(),gy.ravel()].astype(float);HU=cv2.convexHull(np.concatenate([np.array(t['pts'])-[900,0] for t in K0]).astype(np.float32));INS=np.array([cv2.pointPolygonTest(HU,(float(a),float(b)),False)>=0 for a,b in H0]);UVg=(H0-lo)/(hi-lo);RX=(180,380,480,680);W2,H2=(RX[2]-RX[0])//2,(RX[3]-RX[1])//2;_c={};NMIN=1800
def dark(f,s,b):
    a=cv2.medianBlur(np.minimum(im(f),200),5).astype(np.float32);l=np.log(a+10);return cv2.GaussianBlur(l,(0,0),b)-cv2.GaussianBlur(l,(0,0),s)
def ctxh(f):
    if f not in _c:
        P=car(H0,f);D_=dark(f,1.2,12);x=np.clip(P[:,0],0,786).astype(int);y=np.clip(P[:,1],0,1079).astype(int);T=np.clip(D_[y,x]/.12,-1,1)   # clump texture, + = lash, - = gap
        S=dark(f,2.0,14)[RX[1]:RX[3],RX[0]:RX[2]];bad=np.zeros((1080,960),np.uint8);poly=cv2.convexHull(np.concatenate([p for p,_ in clump(f)]).astype(np.float32)).astype(np.int32);cv2.fillPoly(bad,[poly],1);bad=cv2.dilate(bad,np.ones((13,13)))|cv2.dilate((im(f)>190).astype(np.uint8),np.ones((9,9)))
        m=cv2.dilate((np.load(D+f"detect/maps/{f}.npz")["clump"]>120).astype(np.uint8),np.ones((3,3)))
        k=lambda z:cv2.resize(z.astype(np.float32),(W2,H2),interpolation=cv2.INTER_AREA);_c[f]=(P,T,k(np.clip(S/.08,-1.5,1.5)),k((bad==0)[RX[1]:RX[3],RX[0]:RX[2]])>.9)
    return _c[f]
def throw(f,q,lamp,mode=""):
    P,T,_,_=ctxh(f);uv=UVg
    if mode=="mirror":T=T.reshape(gx.shape)[:,::-1].ravel()
    if mode=="flip":T=T.reshape(gx.shape)[::-1].ravel()
    if mode=="roll":T=np.roll(T.reshape(gx.shape),gx.shape[1]//2,1).ravel()
    c=dict(top=q[0],bottom=q[1],bulge=q[2],tilt=q[3]);s=castH(P,gh(uv,c),q[4],lamp);ok=np.isfinite(s).all(1)&INS&(np.hypot(*(s-P).T)>25);x=(s[ok,0]-RX[0])/2;y=(s[ok,1]-RX[1])/2;m=(x>=0)&(x<W2-1)&(y>=0)&(y<H2-1);ix=y[m].astype(int)*W2+x[m].astype(int)
    n=np.bincount(ix,minlength=W2*H2).reshape(H2,W2).astype(np.float32);v=np.bincount(ix,T[ok][m],minlength=W2*H2).reshape(H2,W2).astype(np.float32);n=cv2.GaussianBlur(n,(0,0),2);v=cv2.GaussianBlur(v,(0,0),2);return v/np.maximum(n,.02),n>.08
def score(f,q,lamp,mode="",off=(0,0)):
    v,w=throw(f,q,lamp,mode);_,_,S,ok=ctxh(f)
    if off!=(0,0):M=np.float32([[1,0,off[0]],[0,1,off[1]]]);v=cv2.warpAffine(v,M,(W2,H2));w=cv2.warpAffine(w.astype(np.uint8),M,(W2,H2))>0
    k=w&ok
    if k.sum()<NMIN:return -.3+.1*k.sum()/NMIN
    a,b=v[k],S[k];return float(np.corrcoef(a,b)[0,1]) if a.std()>1e-3 else -.3
BD_=lambda ub:[(0,4),(1,9),(-2,2),(-2,2),ub]
if __name__=="__main__":
    print("Valentin's setting, holes match (correlation):",{f-42608:round(score(f,q0,"far"),2) for f in FIT+HL+TS})
    res=[]
    for lamp,ub in(("far",(-10,30)),("near",(-6,12))):
        for mode in("","mirror","flip","roll"):
            for seed in(0,1):
                r=DE(lambda q:-np.mean([score(f,q,lamp,mode) for f in FIT]),BD_(ub),maxiter=30,popsize=10,seed=seed,polish=False);z=lambda F:np.mean([score(f,r.x,lamp,mode) for f in F]);res.append((lamp,mode or "REAL",-r.fun,z(HL),z(TS),r.x.round(1).tolist()));print("%-5s %-7s fit %.2f | near frames %.2f | frames 13-17 %.2f | %s"%res[-1],flush=True)
    json.dump(res,open("detect/holes.json","w"))
