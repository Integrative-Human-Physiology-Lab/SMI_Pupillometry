# GPU version of fan_full.py (same scene, all pixels x lashes at once; scoring from per-frame normal matrices). GPU=1 process only.
# full scene shadow test: rig lamps with size, eye with corneal bulge, camera blur, lid edge shadow, tracked believable lashes (all good fits), and a full lash row (random draws, 5 per mm, shapes like the tracked neighbours).
# base = pattern glued to the lid + lid edge shadow; question = do the lashes add on unseen frame blocks, more than 20 wrong lash sets?   fan_full.py [AMP] = planted shadow with .5 mm height error and a 3 mm lamp
import sys,os;R="C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/goal95_physics";sys.path[:0]=["detect",R]
sys.path.append(R.replace('goal95_physics','montecarlo_v2'));import mc2_gpu;mc2_gpu.acquire('fan_gpu');import pickle,numpy as np,cv2,time,torch;from multiprocessing import Pool;from types import SimpleNamespace as NS;from scipy.optimize import nnls
import fan_eye as E,fan_shadow as FS,px_shadow as PS
AMP=float(sys.argv[1]) if len(sys.argv)>1 else 0.;SEED=int(sys.argv[2]) if len(sys.argv)>2 else 0
GP=5;LN=FS.NAMES;NP=16;KU=np.stack([E.comb(E.K-1,i)*np.linspace(0,1,NP)**i*(1-np.linspace(0,1,NP))**(E.K-1-i) for i in range(E.K)],1);GRID=torch.tensor(FS.PX+[665.,0],dtype=torch.float32)
W=torch.tensor(np.interp(np.linspace(0,1,NP),[0,.5,1],[.08,.07,.02]),dtype=torch.float32)
def eye():return PS.Eye(NS(pos=E.POS,fwd=E.FW,rt=E.RT,up=E.UP,F=E.FF),T=E.BALL.copy())
def logT(X,ey,L,rl=.75,rho=.8):   # strands X (N, NP, 3) mm from the ball centre -> -log transmission map, high-passed like the picture
    P=torch.tensor(X+E.BALL,dtype=torch.float32);T,_,_=PS.shadow_T(P,W[None].expand(len(P),NP).contiguous(),torch.full((len(P),NP),rho),torch.tensor(L,dtype=torch.float32),ey,GRID,rl=rl,sig_cam=2.,sclera_only=False);return -np.log(np.maximum(T.numpy(),.02)).reshape(540,394).astype(np.float32)
def lidshadow(rim,ey,L,rl=.75):   # everything behind the lid edge is opaque: shadow of the edge, blurred by the lamp size at the gap
    P=torch.tensor(rim+E.BALL,dtype=torch.float32)[None];q,ok,mag,gap,sc,_=PS.shadow_curve(P,torch.tensor(L,dtype=torch.float32),ey);q=q[0].numpy()-[665,0];ok=ok[0].numpy()
    if ok.sum()<8:return np.zeros((540,394),np.float32)
    q=q[ok];s=float(np.median((rl/2*gap/(gap/(1-1/mag))*sc)[0].numpy()[ok]));o=np.argsort(q[:,0]);y=np.interp(np.arange(394)*2.,q[o,0],q[o,1]);d=np.arange(540)[:,None]*2.-y[None];s=max(np.hypot(s,2.),2.);from scipy.special import erf;v=.5*(1-erf(d/(1.414*s)));return -np.log(np.maximum(1-.8*v,.05)).astype(np.float32)
def row(rim,X,rng):   # full lash row: roots 5 per mm along the rim; direction, length and height from the nearest tracked lashes, jittered
    seg=np.r_[0,np.cumsum(np.linalg.norm(np.diff(rim,axis=0),axis=1))];n=int(5*seg[-1]);s=np.sort(rng.uniform(0,seg[-1],n));r=np.stack([np.interp(s,seg,rim[:,j]) for j in range(3)],1);O=X-X[:,:1];d=abs(r[:,None,0]-X[None,:,0,0])+rng.exponential(.8,(n,len(X)));k=d.argmin(1);return r[:,None]+O[k]*rng.normal(1,.2,(n,1,1))+rng.normal(0,.25,(n,1,3))*np.linspace(0,1,NP)[None,:,None]

DV="cuda";GG=GRID.to(DV)
def geye():return PS.Eye(NS(pos=E.POS,fwd=E.FW,rt=E.RT,up=E.UP,F=E.FF),T=E.BALL.copy(),device=DV)
def glog(X,L,rl=.75,rho=.8,ch=6,sig=2.):   # X (N,NP,3) from the ball centre, numpy or tensor -> (540,394) tensor on the GPU
    ey=geye();P=torch.as_tensor(X,dtype=torch.float32,device=DV)+ey.T;Lt=torch.as_tensor(np.asarray(L),dtype=torch.float32,device=DV);q,ok,mag,gap,sc,_=PS.shadow_curve(P,Lt,ey);lp=(P-Lt).norm(dim=-1);half=.5*W.to(DV)*mag*sc;sg=torch.sqrt((rl/2*gap/lp*sc)**2+sig**2);use=ok[:,:-1]&ok[:,1:]&((q[:,1:]-q[:,:-1]).norm(dim=-1)<80);out=torch.zeros(len(GG),device=DV)
    for k in torch.split(torch.nonzero(use.any(1))[:,0],ch):
        a,b=q[k,:-1],q[k,1:];ab=b-a;l2=(ab*ab).sum(-1)+1e-9;u=((GG[:,0,None,None]-a[...,0])*ab[...,0]+(GG[:,1,None,None]-a[...,1])*ab[...,1]).div_(l2).clamp_(0,1);d=torch.hypot(GG[:,0,None,None]-a[...,0]-u*ab[...,0],GG[:,1,None,None]-a[...,1]-u*ab[...,1]);h=half[k,:-1]*(1-u)+half[k,1:]*u;s=sg[k,:-1]*(1-u)+sg[k,1:]*u;o=.5*rho*(torch.erf((d+h)/(1.41421356*s))-torch.erf((d-h)/(1.41421356*s)))
        o=torch.where(use[k],o,torch.zeros_like(o)).amax(-1).clamp_(max=.98);out+=torch.log1p(-o).sum(1)
    return (-out).clamp_(max=3.912023).reshape(540,394)
def kern(s):r=int(round(s*4))|1;r=max(r,3);x=torch.arange(-r,r+1,device=DV,dtype=torch.float32);k=torch.exp(-x*x/2/s/s);return k/k.sum()
def blur(m,s):k=kern(s);r=len(k)//2;m=torch.nn.functional.pad(m[None,None],(r,r,r,r),mode="reflect");return torch.nn.functional.conv2d(torch.nn.functional.conv2d(m,k[None,None,None]),k[None,None,:,None])[0,0]
def gdog(m):return blur(m,1.5)-blur(m,8.)
def setup(c):
    t0=time.time();torch.set_num_threads(2);cv2.setNumThreads(1);LD=pickle.load(open("detect/layer_data.pkl","rb"));V=pickle.load(open("detect/fan_data.pkl","rb"))[c];good=set(pickle.load(open("clean/detect/fan_data.pkl","rb"))[c]);z=pickle.load(open(f"detect/fan_eye_{c+1}.pkl","rb"));ks=z["ks"];J=[i for i,k in enumerate(ks) if k in good];E.BALL[:]=np.array(E.G["T"][c])+[-2.78,0,0];V={k:{f:(p if p[0,1]<=p[-1,1] else p[::-1]) for f,p in v.items()} for k,v in V.items()};ey=eye()
    sol=[s for s in z["sol"] if s[0]<1.1*z["sol"][0][0]][:3];fr=[f for f in sorted({f for v in V.values() for f in v}) if sum(f in V[k] for k in ks)>=.5*len(ks) and LD.get(f) is not None];tr=z["tr"];Rs=np.array([E.poses(sol[0][1],V,ks,f,range(len(ks)),sol[0][2][np.argsort([abs(g-f) for g in tr])[:3]])[0] for f in fr]);RM=E.rot(Rs[:,:3]);TM=Rs[:,3:];n=len(fr);mid=n//2
    D=np.stack([LD[f]["D"][:540,:394].astype(np.float32) for f in fr]);OK=np.stack([LD[f]["ok"][:540,:394] for f in fr])&(abs(D)<9.5)
    xs=np.linspace(0,786,60);rims=[]
    for i,f in enumerate(fr):rims.append((E.lift(np.c_[xs,np.asarray(LD[f]["lid"],float)[np.round(xs).astype(int)]],1.36)-TM[i])@RM[i])
    rim=np.nanmedian(rims,0);tracked=[np.einsum("ks,hsd->hkd",KU,s[1][J]) for s in sol];rng=np.random.default_rng(1);rows=[row(rim,tracked[0],rng) for _ in range(3)]
    if AMP:   # planted scene differs from the tested one: heights off by .5 mm, another random row, bigger lamp
        g=np.random.default_rng(100+SEED);Xp=np.concatenate([tracked[0],row(rim,tracked[0],g)]);nn=Xp/np.linalg.norm(Xp,axis=2)[...,None];Xp=Xp+nn*(g.normal(0,.5,(len(Xp),1,1))*np.linspace(0,1,NP)[None,:,None]);SP=np.stack([FS.dog(logT(Xp@RM[i].T+TM[i],ey,FS.LAMPS["near"],3.)) for i in range(n)]);D=D+AMP*D[OK].std()/max(SP[OK].std(),1e-6)*SP
    X0=E.lift(FS.PX,0.);to=[(E.cam(((X0-TM[mid])@RM[mid])@RM[i].T+TM[i])/2).reshape(540,394,2).astype(np.float32) for i in range(n)];fro=[(E.cam(((X0-TM[i])@RM[i])@RM[mid].T+TM[mid])/2).reshape(540,394,2).astype(np.float32) for i in range(n)];rm=lambda a,m:cv2.remap(a.astype(np.float32),m[...,0],m[...,1],1,borderValue=0)
    A=np.stack([rm(np.where(OK[i],D[i],0),to[i]) for i in range(n)]);Wt=np.stack([rm(OK[i],to[i]) for i in range(n)]);bl=np.minimum(np.arange(n)//max(n//4,1),3);F_=np.array(fr);EX=[np.array([(abs(F_[i]-F_[bl==b])<=GP).any() for i in range(n)]) for b in range(4)];GL={}
    for b in range(4):
        for i in range(n):
            if bl[i]==b or not EX[b][i]:k=~(abs(F_-F_[i])<=GP)&~EX[b];w=Wt[k].sum(0);g=A[k].sum(0)/np.maximum(w,.5);g[w<2]=0;GL[b,i]=rm(g,fro[i])
    LI=[np.stack([10*FS.dog(lidshadow(rim@RM[i].T+TM[i],ey,FS.LAMPS[l]))[OK[i]] for l in LN],1) for i in range(n)]
    tt=lambda a:torch.as_tensor(np.ascontiguousarray(a),dtype=torch.float32,device=DV);ok=[torch.as_tensor(OK[i].reshape(-1),device=DV).nonzero()[:,0] for i in range(n)];y=[tt(D[i][OK[i]]) for i in range(n)];li=[tt(x) for x in LI];gl={k:tt(v[OK[k[1]]]) for k,v in GL.items()}
    def pick(m,i):return m.reshape(-1)[ok[i]]
    def score(S,sets):   # S[i] (pixels, m) tensor; sets = lists of columns (0 glued, 1-3 lid shadow, 4.. S) -> explained share per block and set, weights of the last set
        r=[];ws=[]
        for b in range(4):
            T=[i for i in range(n) if not EX[b][i]];H=[i for i in range(n) if bl[i]==b]
            if len(T)<6:continue
            def gram(i):M=torch.cat([gl[b,i][:,None],li[i],S[i],y[i][:,None]],1);return (M.T@M).double().cpu().numpy()
            A=sum(gram(i) for i in T);B=sum(gram(i) for i in H);N=sum(len(y[i]) for i in T);q=[]
            for J in sets:Q=A[np.ix_(J,J)]+1e-6*N*np.eye(len(J));w=nnls(Q,A[J,-1])[0];q.append((2*w@B[J,-1]-w@B[np.ix_(J,J)]@w)/B[-1,-1])
            r.append(q);ws.append(w)
        return np.array(r),np.array(ws)
    return NS(**{k:v for k,v in locals().items()})
def pose(z,X,i):return X@z.RM[i].T+z.TM[i]
if __name__=="__main__":
    z=setup(0);i=10;Y=pose(z,z.tracked[0],i);L=FS.LAMPS["near"];t=time.time();a=logT(Y,z.ey,L);t1=time.time()-t;glog(Y,L);torch.cuda.synchronize();t=time.time()
    for _ in range(20):g=glog(Y,L)
    torch.cuda.synchronize();t2=(time.time()-t)/20;Yr=pose(z,z.rows[0],i);t=time.time();ar=logT(Yr,z.ey,L);t3=time.time()-t;t=time.time();gr=glog(Yr,L);torch.cuda.synchronize();t4=time.time()-t
    da=FS.dog(a);dg=gdog(g).cpu().numpy();print("tracked: CPU %.3f s GPU %.4f s, max diff %.4f of %.2f | row: %.3f -> %.4f s, max diff %.4f | high-pass max diff %.5f of %.3f, sign %.4f"%(t1,t2,abs(a-g.cpu().numpy()).max(),a.max(),t3,t4,abs(ar-gr.cpu().numpy()).max(),abs(da-dg).max(),abs(da).max(),np.corrcoef(da.ravel(),dg.ravel())[0,1]),"| GPU MB",torch.cuda.max_memory_allocated()//2**20)
