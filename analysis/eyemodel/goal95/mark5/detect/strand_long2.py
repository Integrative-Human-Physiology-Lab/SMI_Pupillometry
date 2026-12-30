# strand_long.py with coarse-to-fine: 1) whole fan (affine per frame) on blurred pictures, blur shrinking; 2) then each lash its own shift/turn/bend. test: clip 1 frames started from wrong places
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/strand_long.py").read().split('\nif __name__=="__main__":')[0])
def blur(I,s):
    if s<=0:return I
    x=torch.arange(-int(3*s)-1,int(3*s)+2,device=I.device).float();g=torch.exp(-x**2/2/s**2);g/=g.sum();r=len(x)//2;return torch.nn.functional.conv2d(torch.nn.functional.conv2d(I[:,None],g[None,None,None],padding=(0,r)),g[None,None,:,None],padding=(r,0))[:,0]
def place(C,G,imgs,ini,s1=200,s2=160,sched=(6.,4.,2.5,1.5),dev="cuda",own=True,lam=(.02,.05,.02),margin=45):
    T=len(imgs);ns=[len(c) for c in C];nS=len(C);sid=torch.as_tensor(np.repeat(np.arange(nS),ns),device=dev);u=torch.as_tensor(np.concatenate([np.linspace(-1,1,n) for n in ns]),device=dev).float();fac=(torch.tensor(ns,device=dev).float()/50).clamp(max=1.)[sid]
    B=np.stack([np.concatenate([S.fwd(G,t,c) for c in C]) for t in range(T)]);NM=np.zeros_like(B);i=0
    for n in ns:t=np.gradient(B[:,i:i+n],axis=1);t/=np.maximum(np.hypot(t[...,0],t[...,1]),1e-6)[...,None];NM[:,i:i+n]=np.stack([-t[...,1],t[...,0]],-1);i+=n
    lo=np.floor(B.min((0,1))-margin).astype(int).clip(0);hi=np.ceil(B.max((0,1))+margin).astype(int);H=min(hi[1],1080)-lo[1];Wd=min(hi[0],787)-lo[0];pi=[prep(im)[lo[1]:lo[1]+H,lo[0]:lo[0]+Wd] for im in imgs];Y0=torch.as_tensor(np.stack(pi),device=dev);B=torch.as_tensor(B-lo,device=dev).float();NM=torch.as_tensor(NM,device=dev).float();c0=B.mean(1,keepdim=True);Q=torch.cat([(B-c0)/100,torch.ones_like(B[...,:1])],-1)
    K=8;kn=((u+1)/2*(K-1)).clamp(0,K-1.001);k0=kn.long();kf=kn-k0;ip=lambda p:p[sid,k0]*(1-kf)+p[sid,k0+1]*kf;st,sg,dp=(torch.as_tensor(ini[k],device=dev) for k in("st","sg","dp"));d=torch.nn.functional.softplus(ip(dp));sv=sg.exp().clamp(1.,5.)[sid]
    af=torch.zeros(T,3,2,device=dev,requires_grad=True);mv=torch.zeros(T,nS,3,device=dev,requires_grad=True);gn=torch.zeros(T,nS,device=dev,requires_grad=True);R=10;gy,gx=torch.meshgrid(torch.arange(-R,R+1,device=dev),torch.arange(-R,R+1,device=dev),indexing="ij");gx=gx.reshape(-1);gy=gy.reshape(-1)
    def draw():
        X=B+torch.einsum("tnk,tkj->tnj",Q,af)+(ip(st)[None]+mv[:,sid,0]+mv[:,sid,1]*u+mv[:,sid,2]*(u*u-1/3)*fac)[...,None]*NM;c=X.detach().round();px=c[...,0:1]+gx;py=c[...,1:2]+gy;e=torch.exp(-((px-X[...,0:1])**2+(py-X[...,1:2])**2)/(2*(sv**2)[:,None]))*(d*gn[:,sid].exp()*2/(sv*2.5066))[...,None];ok=(px>=0)&(px<Wd)&(py>=0)&(py<H);idx=torch.arange(T,device=dev)[:,None,None]*H*Wd+py.clamp(0,H-1).long()*Wd+px.clamp(0,Wd-1).long();I=torch.zeros(T*H*Wd,device=dev).index_add(0,idx.reshape(-1),(e*ok).reshape(-1)).view(T,H,Wd);return X,-(I-blur(I,12))
    Mk=torch.zeros(T,H,Wd,device=dev);xi=B.round().long();Mk[torch.arange(T,device=dev)[:,None],xi[...,1].clamp(0,H-1),xi[...,0].clamp(0,Wd-1)]=1
    def corr(I,Y,M):n=M.sum((1,2));a=I-((I*M).sum((1,2))/n)[:,None,None];b=Y-((Y*M).sum((1,2))/n)[:,None,None];return (a*b*M).sum((1,2))/torch.sqrt((a*a*M).sum((1,2))*(b*b*M).sum((1,2))+1e-9)
    grow=lambda r:(torch.nn.functional.max_pool2d(Mk[:,None],2*r+1,1,r)[:,0]>0).float()
    Mw=grow(22)
    for s in sched:
        Yb=blur(Y0,s);opt=torch.optim.Adam([dict(params=[af],lr=.12 if s>2 else .06)],betas=(.9,.98))
        for _ in range(s1//len(sched)):X,I=draw();c=corr(blur(I,s),Yb,Mw);L=-c.sum()+2e-4*(af[:,:2]**2).sum();opt.zero_grad();L.backward();opt.step()
    M=grow(8);opt=torch.optim.Adam([dict(params=[af],lr=.02),dict(params=[mv],lr=.05),dict(params=[gn],lr=.03)],betas=(.9,.98))
    for it in range(s2):
        X,I=draw();Yb=Y0;r=(I-Yb)*M;r=r-(r.sum((1,2),keepdim=True)/M.sum((1,2),keepdim=True))*M;h=.08;L=((h*h*((1+(r/h)**2).sqrt()-1)).sum((1,2))/M.sum((1,2))*1000).sum()+T*(lam[0]*(mv**2).mean()+lam[1]*(mv[...,2]**2).mean()+lam[2]*(gn**2).mean());opt.zero_grad();L.backward();
        if not own:mv.grad.zero_()
        opt.step()
        if it==int(.6*s2):
            for q in opt.param_groups:q["lr"]*=.3
    with torch.no_grad():X,I=draw();c=corr(I,Y0,M).cpu().numpy();X=(X+torch.as_tensor(lo,device=dev)).cpu().numpy();B_=(B+torch.as_tensor(lo,device=dev)).cpu().numpy();o=((X-B_)*NM.cpu().numpy()).sum(-1)
    i=np.r_[0,np.cumsum(ns)];sp=lambda a:[a[:,i[k]:i[k+1]] for k in range(nS)];return dict(X=sp(X),o=sp(o),N=sp(NM.cpu().numpy()),mv=mv.detach().cpu().numpy(),gain=gn.exp().detach().cpu().numpy(),corr=c)
if __name__=="__main__":
    Z=pickle.load(open("detect/strand_long.pkl","rb"));C,G0,ini,F0=Z["C"],Z["G0"],Z["ini"],Z["clip"];I=[cv2.imread(f"f/{f}.png",0) for f in G0["F"]];r=np.random.default_rng(0)
    dist=lambda X,Y:np.array([[np.abs(((a-b)*n).sum(-1)).mean() for a,b,n in zip(x,y,m)] for x,y,m in zip(X,Y,F0N)])
    P0=place(C,G0,I,ini,sched=(1.5,),s1=60);F0N=P0["N"];print("clip 1, right start: against the earlier fit px median %.2f, picture match r %.2f"%(np.median(dist(P0["X"],F0["X"])),np.median(P0["corr"])))
    for amp in(1.,2.5,4.,6.):
        G=dict(G0,C=[c+np.r_[r.normal(0,amp/100,(2,2)),r.normal(0,amp,(1,2))] for c in G0["C"]]);st=np.median([np.abs(((S.fwd(G,t,c)-S.fwd(G0,t,c))).sum(-1)).mean() for t in range(len(I)) for c in C]);res=[]
        for nm,kw in(("no coarse step",dict(sched=(),s1=0)),("coarse to fine",dict())):
            if nm[0]=="n":kw=dict(sched=(1.,),s1=1)
            Q=place(C,G,I,ini,**kw);e=dist(Q["X"],P0["X"]);res.append("%s: median %.2f, lashes within .5 px %.2f, match r %.2f"%(nm,np.median(e),(e<.5).mean(),np.median(Q["corr"])))
        print("start off by ~%.1f px | "%st+" | ".join(res),flush=True)
