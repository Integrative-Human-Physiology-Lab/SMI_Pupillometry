# strand warping, second way: all strands of a frame are DRAWN together (dark lines, log picture, so darkness adds up at a crossing) and fitted to every single frame at once.
# per strand: small static correction of its shape, width, darkness along it; per frame its own movement = sideways shift + turn + bend (a stiff hair), on top of the shared lash motion. robust error, only near strands. planted hairs first
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
sys.path.insert(0,"C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2")
import os;import mc2_gpu;mc2_gpu.acquire("strand fit") if __name__=="__main__" else None
import numpy as np,cv2,torch,pickle,time
import strand_trace as S
from scipy.spatial import cKDTree
def prep(I):
    J=S.clean(I);l=np.log(J+4);return (cv2.GaussianBlur(l,(0,0),.8)-cv2.GaussianBlur(l,(0,0),12)).astype(np.float32)
def fit(C,G,imgs,steps=260,own=True,static=True,seed=0,frames=None,dev="cuda",reg=(.02,.05),verbose=False):
    fr=list(range(len(imgs))) if frames is None else list(frames);T=len(fr);ns=[len(c) for c in C];N=sum(ns);sid=torch.as_tensor(np.repeat(np.arange(len(C)),ns),device=dev);u=torch.as_tensor(np.concatenate([np.linspace(-1,1,n) for n in ns]),device=dev).float();len_=torch.tensor(ns,device=dev).float()
    B=np.stack([np.concatenate([S.fwd(G,t,c) for c in C]) for t in fr]);NM=[]
    for q in range(T):
        i=0;o=[]
        for n in ns:t=np.gradient(B[q,i:i+n],axis=0);t/=np.maximum(np.hypot(*t.T),1e-6)[:,None];o.append(np.c_[-t[:,1],t[:,0]]);i+=n
        NM.append(np.concatenate(o))
    NM=np.stack(NM);lo=np.floor(B.min((0,1))-30).astype(int).clip(0);hi=(np.ceil(B.max((0,1)))+30).astype(int);H=min(hi[1],1080)-lo[1];Wd=min(hi[0],1080)-lo[0];Y=torch.as_tensor(np.stack([prep(imgs[t])[lo[1]:lo[1]+H,lo[0]:lo[0]+Wd] for t in fr]),device=dev);B=torch.as_tensor(B-lo,device=dev).float();NM=torch.as_tensor(NM,device=dev).float()
    M=torch.zeros(T,H,Wd,device=dev);xi=B.round().long();M[torch.arange(T,device=dev)[:,None],xi[...,1].clamp(0,H-1),xi[...,0].clamp(0,Wd-1)]=1;M=(torch.nn.functional.max_pool2d(M[:,None],17,1,8)[:,0]>0).float()
    K=8;kn=((u+1)/2*(K-1)).clamp(0,K-1.001);k0=kn.long();kf=kn-k0;ip=lambda p:p[sid,k0]*(1-kf)+p[sid,k0+1]*kf;nS=len(C)
    st=torch.zeros(nS,K,device=dev,requires_grad=static);mv=torch.zeros(T,nS,3,device=dev,requires_grad=own);sg=torch.full((nS,),np.log(2.3),device=dev,requires_grad=True);dp=torch.full((nS,K),-1.5,device=dev,requires_grad=True);P=[p for p in(st,mv,sg,dp) if p.requires_grad];opt=torch.optim.Adam([dict(params=[p],lr=r) for p,r in((st,.04),(mv,.06),(sg,.02),(dp,.06)) if p.requires_grad],betas=(.9,.98));R=10;gy,gx=torch.meshgrid(torch.arange(-R,R+1),torch.arange(-R,R+1),indexing="ij");gx=gx.reshape(-1).to(dev);gy=gy.reshape(-1).to(dev);x1=torch.arange(-36,37,device=dev).float();g12=torch.exp(-x1**2/288);g12/=g12.sum();lowp=lambda I:torch.nn.functional.conv2d(torch.nn.functional.conv2d(I[:,None],g12[None,None,None],padding=(0,36)),g12[None,None,:,None],padding=(36,0))[:,0]
    fac=(len_/50).clamp(max=1.)[sid]
    def pos():m=mv-mv.mean(0,keepdim=True) if own else mv;return B+(ip(st)[None]+m[:,sid,0]+m[:,sid,1]*u+m[:,sid,2]*(u*u-1/3)*fac)[...,None]*NM
    for it in range(steps):
        X=pos();s=sg.exp().clamp(1.,5.)[sid];d=torch.nn.functional.softplus(ip(dp));c=X.detach().round();px=c[...,0:1]+gx;py=c[...,1:2]+gy;e=torch.exp(-((px-X[...,0:1])**2+(py-X[...,1:2])**2)/(2*(s**2)[:,None]))*(d*2/(s*2.5066))[:,None];ok=(px>=0)&(px<Wd)&(py>=0)&(py<H);idx=(torch.arange(T,device=dev)[:,None,None]*H*Wd+py.clamp(0,H-1).long()*Wd+px.clamp(0,Wd-1).long());I=torch.zeros(T*H*Wd,device=dev).index_add(0,idx.reshape(-1),(e*ok).reshape(-1)).view(T,H,Wd)
        I=-(I-lowp(I));r=(I-Y)*M;r=r-(r.sum((1,2),keepdim=True)/M.sum((1,2),keepdim=True))*M;h=.08;L=(h*h*((1+(r/h)**2).sqrt()-1)).sum()/M.sum()*1000
        m=mv;L=L+reg[0]*((m[1:]-m[:-1])**2).sum(-1).mean()*1+reg[1]*(m[...,2]**2).mean()+.02*(m**2).mean()+reg[1]*((st[:,2:]-2*st[:,1:-1]+st[:,:-2])**2).mean()+.01*(st**2).mean()+.01*((dp[:,1:]-dp[:,:-1])**2).mean()
        opt.zero_grad();L.backward();opt.step()
        if it==int(.6*steps):
            for q in opt.param_groups:q["lr"]*=.3
        if verbose and it%60==0:print(it,round(float(L),4),flush=True)
    with torch.no_grad():X=(pos()+torch.as_tensor(lo,device=dev)).cpu().numpy();m=(mv-mv.mean(0,keepdim=True)).cpu().numpy();o=((torch.as_tensor(X,device=dev)-torch.as_tensor(lo,device=dev)-B)*NM).sum(-1).cpu().numpy()
    i=np.r_[0,np.cumsum(ns)];return dict(X=[X[:,i[k]:i[k+1]] for k in range(nS)],o=[o[:,i[k]:i[k+1]] for k in range(nS)],mv=m,width=sg.exp().detach().cpu().numpy(),dark=torch.nn.functional.softplus(dp).detach().cpu().numpy(),loss=float(L))
def err(X,TT):
    a=[]
    for h in range(len(X)):a.append(np.concatenate([cKDTree(S.res(TT[t][h],.2)).query(X[h][t][3:-3])[0] for t in range(len(X[h]))]))
    return a
if __name__=="__main__":
    torch.set_num_threads(4)
    for mvs in(.012,.04):
        S.MOVE=mvs
        for nm,fr in(("mt4a",50006),("mt4",50040)):
            G=S.motion(nm,fr);I=[cv2.imread(f"f/{f}.png",0) for f in G["F"]]
            for sd in(20,21):
                J,Tr=S.plant(I,G,sd);TT={t:list(v) for t,v in S.TRUE.items()};r=np.random.default_rng(sd);C=[S.res(c)+r.normal(0,.5,2) for c in Tr];t0=time.time();a=err(fit(C,G,J,own=False)["X"],TT);F=fit(C,G,J);b=err(F["X"],TT);z=[np.concatenate([S.fwd(G,t,c)[None] for t in range(len(J))]) for c in C];e=err(z,TT);f=lambda v:"%.2f/%.2f"%(np.mean(np.concatenate(v)),np.median(np.concatenate(v)))
                print("turn %.3f %s seed %d | px from the true hair, mean/median: start %s, shape only %s, shape + own movement %s | hairs under .2 px: %d, under .5: %d of %d | %.0f s"%(mvs,nm,sd,f(e),f(a),f(b),sum(v.mean()<.2 for v in b),sum(v.mean()<.5 for v in b),len(b),time.time()-t0),flush=True)
