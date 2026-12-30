# full scene shadow test: rig lamps with size, eye with corneal bulge, camera blur, lid edge shadow, tracked believable lashes (all good fits), and a full lash row (random draws, 5 per mm, shapes like the tracked neighbours).
# base = pattern glued to the lid + lid edge shadow; question = do the lashes add on unseen frame blocks, more than 20 wrong lash sets?   fan_full.py [AMP] = planted shadow with .5 mm height error and a 3 mm lamp
import sys,os;R="C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/goal95_physics";sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",R]
import pickle,numpy as np,cv2,time,torch;from multiprocessing import Pool;from types import SimpleNamespace as NS;from scipy.optimize import nnls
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
def run(c):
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
    mp=lambda Xs,i,t:np.stack([10*FS.dog(np.mean([logT((FS.turn(X,*t) if t else X)@RM[i].T+TM[i],ey,FS.LAMPS[l]) for X in Xs],0)) for l in LN],0)
    ROW=[mp(rows,i,None) for i in range(n)];sel=lambda M,i:np.stack([m[OK[i]] for m in M],1);TR=[mp(tracked,i,None) for i in range(n)]
    def maps(t):return [np.c_[sel(TR[i] if t is None else mp(tracked[:1],i,t),i),sel(ROW[i],i)] for i in range(n)]
    print("clip",c+1,"scene ready %.0f s"%(time.time()-t0),flush=True)
    def score(S):
        r=[]
        for b in range(4):
            T=[i for i in range(n) if not EX[b][i]];H=[i for i in range(n) if bl[i]==b]
            if len(T)<6:continue
            full=lambda i:np.c_[GL[b,i][OK[i]],LI[i],S[i]];X=np.concatenate([full(i) for i in T]);y=np.concatenate([D[i][OK[i]] for i in T]);Xh=np.concatenate([full(i) for i in H]);yh=np.concatenate([D[i][OK[i]] for i in H]);q=[]
            for Jc in([0],[0,1,2,3],[0,1,2,3,4,5,6],[0,1,2,3,7,8,9],list(range(10)),list(range(4,10)),[1,2,3]):
                w=nnls(X[:,Jc].T@X[:,Jc]+1e-3*len(y)*1e-3*np.eye(len(Jc)),X[:,Jc].T@y)[0];p=Xh[:,Jc]@w;q.append(1-((yh-p)**2).sum()/(yh**2).sum())
                if len(Jc)==10:W10=w
            r.append(q+list(W10))
        return np.array(r)
    out={"real":score(maps(None))};ctl=[(d,False) for d in(-20,-17,-14,-11,-8,-6,-4,4,6,8,11,14,17,20)]+[(d,True) for d in(-12,-6,0,6,12,18)]
    for t in ctl:out[t]=score(maps(t))
    for sh in(n//3,n//2,2*n//3):out["frames%d"%sh]=score([np.c_[sel(TR[(i+sh)%n],i),sel(ROW[(i+sh)%n],i)] for i in range(n)])   # right lashes, wrong frames
    return c,n,len(J),out,time.time()-t0
if __name__=="__main__":
    cl=[int(x)-1 for x in os.environ.get("CLIPS","1,2,3,5").split(",")]
    with Pool(min(3,len(cl))) as p:
        Rz=[]
        for c,n,k,o,t in p.imap_unordered(run,cl):
            Rz.append((c,n,k,o));r=o["real"].mean(0);g=np.array([v.mean(0) for q,v in o.items() if q!="real" and not str(q).startswith("frames")]);w_=np.array([v.mean(0) for q,v in o.items() if str(q).startswith("frames")]);print("clip %d, %d frames, %d tracked lashes, %.0f s | explained on unseen blocks: glued %.4f, + lid shadow %.4f, + tracked %.4f, + row %.4f, + both %.4f | lashes alone %.4f, lid alone %.4f"%(c+1,n,k,t,*r[:7]))
            for nm,j in(("tracked",2),("both",4)):a=r[j]-r[1];b=g[:,j]-g[:,1];print("     %-8s gain %+.4f | wrong sets median %+.4f best %+.4f | real beats %d of %d"%(nm,a,np.median(b),b.max(),(a>b).sum(),len(b)))
            print("     right lashes, wrong frames: gain tracked %s | row %s | both %s"%tuple((w_[:,j]-w_[:,1]).round(4) for j in(2,3,4)));print("     weights glued %.2f | lid %s | tracked %s | row %s"%(r[7],r[8:11].round(2),r[11:14].round(2),r[14:17].round(2)),flush=True)
    pickle.dump(Rz,open("detect/fan_full%s.pkl"%("_%s_%d"%(sys.argv[1],SEED) if AMP else ""),"wb"))
