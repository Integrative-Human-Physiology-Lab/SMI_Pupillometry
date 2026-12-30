# GPU version of fan_full.py (same scene, all pixels x lashes at once; scoring from per-frame normal matrices). GPU=1 process only.
# full scene shadow test: rig lamps with size, eye with corneal bulge, camera blur, lid edge shadow, tracked believable lashes (all good fits), and a full lash row (random draws, 5 per mm, shapes like the tracked neighbours).
# base = pattern glued to the lid + lid edge shadow; question = do the lashes add on unseen frame blocks, more than 20 wrong lash sets?   fan_full.py [AMP] = planted shadow with .5 mm height error and a 3 mm lamp
import sys,os;R="C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/goal95_physics";sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",R]
sys.path.append(R.replace('goal95_physics','montecarlo_v2'));import mc2_gpu;mc2_gpu.acquire('fan_gpu');import pickle,numpy as np,cv2,time,torch;from multiprocessing import Pool;from types import SimpleNamespace as NS;from scipy.optimize import nnls
import fan_eye as E,fan_shadow as FS,px_shadow as PS,gaze as GZ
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
    sol=[s for s in z["sol"] if s[0]<1.1*z["sol"][0][0]][:3];fr=[f for f in sorted({f for v in V.values() for f in v}) if sum(f in V[k] for k in ks)>=.5*len(ks) and LD.get(f) is not None];tr=z["tr"];Rs=np.array([E.poses(sol[0][1],V,ks,f,range(len(ks)),sol[0][2][np.argsort([abs(g-f) for g in tr])[:3]])[0] for f in fr]);RM=E.rot(Rs[:,:3]);TM=Rs[:,3:];n=len(fr);mid=n//2;AX=GZ.clip_axes(c,fr);eyi=lambda i:PS.Eye(NS(pos=E.POS,fwd=E.FW,rt=E.RT,up=E.UP,F=E.FF),T=E.BALL.copy(),axis=AX[i])
    D=np.stack([LD[f]["D"][:540,:394].astype(np.float32) for f in fr]);OK=np.stack([LD[f]["ok"][:540,:394] for f in fr])&(abs(D)<9.5)
    xs=np.linspace(0,786,60);rims=[]
    for i,f in enumerate(fr):rims.append((E.lift(np.c_[xs,np.asarray(LD[f]["lid"],float)[np.round(xs).astype(int)]],1.36)-TM[i])@RM[i])
    rim=np.nanmedian(rims,0);tracked=[np.einsum("ks,hsd->hkd",KU,s[1][J]) for s in sol];rng=np.random.default_rng(1);rows=[row(rim,tracked[0],rng) for _ in range(3)]
    if AMP:   # planted scene differs from the tested one: heights off by .5 mm, another random row, bigger lamp
        g=np.random.default_rng(100+SEED);Xp=np.concatenate([tracked[0],row(rim,tracked[0],g)]);nn=Xp/np.linalg.norm(Xp,axis=2)[...,None];Xp=Xp+nn*(g.normal(0,.5,(len(Xp),1,1))*np.linspace(0,1,NP)[None,:,None]);SP=np.stack([FS.dog(logT(Xp@RM[i].T+TM[i],eyi(i),FS.LAMPS["near"],3.)) for i in range(n)]);D=D+AMP*D[OK].std()/max(SP[OK].std(),1e-6)*SP
    X0=E.lift(FS.PX,0.);to=[(E.cam(((X0-TM[mid])@RM[mid])@RM[i].T+TM[i])/2).reshape(540,394,2).astype(np.float32) for i in range(n)];fro=[(E.cam(((X0-TM[i])@RM[i])@RM[mid].T+TM[mid])/2).reshape(540,394,2).astype(np.float32) for i in range(n)];rm=lambda a,m:cv2.remap(a.astype(np.float32),m[...,0],m[...,1],1,borderValue=0)
    A=np.stack([rm(np.where(OK[i],D[i],0),to[i]) for i in range(n)]);Wt=np.stack([rm(OK[i],to[i]) for i in range(n)]);bl=np.minimum(np.arange(n)//max(n//4,1),3);F_=np.array(fr);EX=[np.array([(abs(F_[i]-F_[bl==b])<=GP).any() for i in range(n)]) for b in range(4)];GL={}
    for b in range(4):
        for i in range(n):
            if bl[i]==b or not EX[b][i]:k=~(abs(F_-F_[i])<=GP)&~EX[b];w=Wt[k].sum(0);g=A[k].sum(0)/np.maximum(w,.5);g[w<2]=0;GL[b,i]=rm(g,fro[i])
    LI=[np.stack([10*FS.dog(lidshadow(rim@RM[i].T+TM[i],eyi(i),FS.LAMPS[l]))[OK[i]] for l in LN],1) for i in range(n)]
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
class EyeG(PS.Eye):   # cornea axis per strand (M,3): the eye looks where the pupil is
    def __init__(s,ax):super().__init__(NS(pos=E.POS,fwd=E.FW,rt=E.RT,up=E.UP,F=E.FF),T=E.BALL.copy(),device=DV);s.ax=ax[:,None];s.cc=s.T+5.96*s.ax
    def hit(s,o,d):
        def sp(c,r):oc=o-c;b=(oc*d).sum(-1);q=b*b-((oc*oc).sum(-1)-r*r);return torch.where(q>0,-b-torch.sqrt(q.clamp(min=1e-9)),torch.full_like(b,float("nan")))
        ts,tc=sp(s.T,12.),sp(s.cc,7.89);v=o+tc[...,None]*d-s.cc;h=(v*s.ax).sum(-1);rho=torch.sqrt(((v*v).sum(-1)-h*h).clamp(min=0));cor=torch.isfinite(tc)&(h>0)&(rho<6.)&~(ts<tc);return torch.where(cor,tc,ts),cor
class Fast:
    """all frames x lamps in one batch, each shadow drawn only on its own patch; scores from batched normal matrices"""
    def __init__(f,z):
        f.z=z;f.n=z.n;f.ax=torch.as_tensor(z.AX,dtype=torch.float32,device=DV);c=lambda a:torch.as_tensor(np.ascontiguousarray(a),dtype=torch.float32,device=DV);f.R=torch.stack([c(r) for r in z.RM]);f.t=torch.stack([c(t) for t in z.TM]);f.ok=c(z.OK.astype(np.float32));f.B=[];f.bs=[b for b in range(4) if sum(~z.EX[b])>=6]
        li=np.zeros((z.n,3,540,394),np.float32)
        for i in range(z.n):
            for j in range(3):li[i,j][z.OK[i]]=z.LI[i][:,j]
        zero=np.zeros((540,394));D=c(np.where(z.OK,z.D,0))
        for b in f.bs:f.B.append(torch.cat([torch.stack([c(z.GL.get((b,i),zero)) for i in range(z.n)])[:,None]*f.ok[:,None],c(li),D[:,None]],1).reshape(z.n,5,-1))
        f.BB=[torch.bmm(x,x.transpose(1,2)).double().cpu().numpy() for x in f.B]
    def world(f,X):return torch.einsum("nij,hkj->nhki",f.R,torch.as_tensor(X,dtype=torch.float32,device=DV))+f.t[:,None,None]
    def draw(f,Y,lamps,rl=.75,rho=.8,sig=2.):   # Y (n,N,NP,3) from the ball centre -> high-passed -log transmission (n, lamps, 540, 394)
        n,N=Y.shape[:2];ey=EyeG(f.ax.repeat_interleave(N,0));m=len(lamps);out=torch.zeros(n*m*540*394,device=DV);P=(Y+ey.T).reshape(n*N,NP,3);w=W.to(DV)
        for j,L in enumerate(lamps):
            Lt=torch.as_tensor(np.asarray(L),dtype=torch.float32,device=DV);q,ok,mag,gap,sc,_=PS.shadow_curve(P,Lt,ey);lp=(P-Lt).norm(dim=-1);half=.5*w*mag*sc;sg=torch.sqrt((rl/2*gap/lp*sc)**2+sig**2);q=q-torch.tensor([665.,0],device=DV);use=ok[:,:-1]&ok[:,1:]&((q[:,1:]-q[:,:-1]).norm(dim=-1)<80);v=torch.zeros_like(ok);v[:,:-1]|=use;v[:,1:]|=use
            big=torch.where(v[...,None],q,torch.full_like(q,-1e9)).amax(1);lo=torch.where(v[...,None],q,torch.full_like(q,1e9)).amin(1);mg=torch.where(v,4*sg+half,torch.zeros_like(sg)).amax(1)+2;x0=((lo-mg[:,None])/2).floor();x1=((big+mg[:,None])/2).ceil();x0=torch.maximum(x0,torch.zeros_like(x0));x1=torch.minimum(x1,torch.tensor([393.,539.],device=DV));sz=(x1-x0+1).amax(1);k=torch.nonzero(use.any(1)&((x1-x0)>0).all(1))[:,0]
            for S in(48,96,160,256,540):
                kk=k[(sz[k]<=S)&(sz[k]>{48:0,96:48,160:96,256:160,540:256}[S])]
                for h in torch.split(kk,max(1,int(1.0e6/S/S))):
                    r=torch.arange(S,device=DV);gx=(x0[h,0,None,None]+r[None,None]).expand(len(h),S,S);gy=(x0[h,1,None,None]+r[None,:,None]).expand(len(h),S,S);inn=(gx<=393)&(gy<=539);px=(2*gx)[...,None];py=(2*gy)[...,None];a=q[h,:-1][:,None,None];ab=(q[h,1:]-q[h,:-1])[:,None,None];l2=(ab*ab).sum(-1)+1e-9;u=(((px-a[...,0])*ab[...,0]+(py-a[...,1])*ab[...,1])/l2).clamp_(0,1);d=torch.hypot(px-a[...,0]-u*ab[...,0],py-a[...,1]-u*ab[...,1]);hf=half[h][:,None,None];hh=hf[...,:-1]*(1-u)+hf[...,1:]*u;ss=sg[h][:,None,None];s_=(ss[...,:-1]*(1-u)+ss[...,1:]*u)*1.41421356
                    o=.5*rho*(torch.erf((d+hh)/s_)-torch.erf((d-hh)/s_));o=torch.where(use[h][:,None,None],o,torch.zeros_like(o)).amax(-1).clamp_(max=.98);o=-torch.log1p(-o);I=((torch.div(h,N,rounding_mode="floor")*m+j)*540*394)[:,None,None]+(gy*394+gx).long();out.index_add_(0,I[inn],o[inn])
        o=out.clamp_(max=3.912023).reshape(n*m,1,540,394)
        def bl(o,s):k=kern(s);r=len(k)//2;return torch.nn.functional.conv2d(torch.nn.functional.conv2d(torch.nn.functional.pad(o,(r,r,r,r),mode="reflect"),k[None,None,None]),k[None,None,:,None])
        return (bl(o,1.5)-bl(o,8.)).reshape(n,m,540,394)
    def gain(f,S):   # S (n,m,540,394): explained share on unseen blocks, with S minus without
        z=f.z;m=S.shape[1];S=(10*S*f.ok[:,None]).reshape(f.n,m,-1);SS=torch.bmm(S,S.transpose(1,2)).double().cpu().numpy();r=[]
        for b,B,BB in zip(f.bs,f.B,f.BB):
            X=torch.bmm(B,S.transpose(1,2)).double().cpu().numpy();G=np.zeros((f.n,5+m,5+m));G[:,:5,:5]=BB;G[:,:5,5:]=X;G[:,5:,:5]=X.transpose(0,2,1);G[:,5:,5:]=SS;T=~z.EX[b];H=z.bl==b;A,C=G[T].sum(0),G[H].sum(0);N=z.OK[T].sum();q=[]
            for J in([0,1,2,3],[0,1,2,3]+list(range(5,5+m))):w=nnls(A[np.ix_(J,J)]+1e-6*N*np.eye(len(J)),A[J,4])[0];q.append((2*w@C[J,4]-w@C[np.ix_(J,J)]@w)/C[4,4])
            r.append(1e4*(q[1]-q[0]))
        return np.array(r)
