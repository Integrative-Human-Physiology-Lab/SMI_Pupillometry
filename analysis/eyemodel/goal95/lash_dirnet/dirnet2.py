# lash finder with one output per direction (12), so crossing lashes stay apart. trained ONLY on artificial pictures made here (generic numbers, no study data)
import torch,math,torch.nn as nn,torch.nn.functional as F
NB=12
def blur(I,s):
    r=int(3*s)+1;x=torch.arange(-r,r+1,device=I.device).float();g=torch.exp(-x*x/2/s/s);g/=g.sum();c=I.shape[1];return F.conv2d(F.conv2d(F.pad(I,(r,r,r,r),mode="replicate"),g.view(1,1,1,-1).expand(c,1,1,-1),groups=c),g.view(1,1,-1,1).expand(c,1,-1,1),groups=c)
def noise(B,S,cell,dev):n=max(2,S//cell);return F.interpolate(torch.randn(B,1,n,n,device=dev),(S,S),mode="bicubic",align_corners=False)
def splat(P,w,sg,S,R,chan=None,C=1):   # P B,N,2 (xy) ; line of points -> sum of round spots
    B,N,_=P.shape;dev=P.device;g=torch.arange(-R,R+1,device=dev);gy,gx=torch.meshgrid(g,g,indexing="ij");gx=gx.reshape(-1);gy=gy.reshape(-1);c=P.round();px=c[...,0:1]+gx;py=c[...,1:2]+gy;e=torch.exp(-((px-P[...,0:1])**2+(py-P[...,1:2])**2)/2/sg[...,None]**2)*w[...,None];ok=(px>=0)&(px<S)&(py>=0)&(py<S);ch=torch.zeros(B,N,device=dev) if chan is None else chan
    idx=(torch.arange(B,device=dev)[:,None]*C+ch.long())[...,None]*S*S+py.clamp(0,S-1).long()*S+px.clamp(0,S-1).long();return torch.zeros(B*C*S*S,device=dev).index_add(0,idx.reshape(-1),(e*ok).reshape(-1)).view(B,C,S,S)
_D={}
def jpeg(I,q):
    if I.device not in _D:
        k=torch.arange(8).float();D=torch.cos((2*k[None]+1)*k[:,None]*math.pi/16)*.5;D[0]/=math.sqrt(2);_D[I.device]=D.to(I.device)
    D=_D[I.device];B,_,S,_=I.shape;b=I.view(B,S//8,8,S//8,8).permute(0,1,3,2,4)*255;f=D@b@D.T;u=torch.arange(8,device=I.device).float();Q=(1+u[:,None]+u[None])*q.view(B,1,1,1,1);f=torch.round(f/Q)*Q;return (D.T@f@D).permute(0,1,3,2,4).reshape(B,1,S,S)/255
def curves(B,K,S,dev,main,spread,bend):
    M=96;u=torch.linspace(0,1,M,device=dev);r=torch.rand(B,K,2,device=dev)*(S+60)-30;band=torch.rand(B,1,device=dev)<.7;s=torch.rand(B,1,device=dev)*S*.6-10;r[...,1]=torch.where(band,s+torch.randn(B,K,device=dev)*14+(r[...,0]-S/2)*(torch.rand(B,1,device=dev)-.5),r[...,1]);L=20+torch.rand(B,K,device=dev)**1.5*220;a=main+torch.randn(B,K,device=dev)*spread;k=torch.randn(B,K,device=dev)*bend;k2=torch.randn(B,K,device=dev)*bend*.6
    th=a[...,None]+k[...,None]*u+k2[...,None]*u*u;d=torch.stack([torch.cos(th),torch.sin(th)],-1)*(L[...,None,None]/M);return r[:,:,None]+d.cumsum(2),th,L
@torch.no_grad()
def batch(B=16,S=256,dev="cuda"):
    U=lambda a,b,*s:a+(b-a)*torch.rand(*s,device=dev);K=int(torch.randint(12,91,(1,)));main=U(.15*math.pi,.85*math.pi,B,1);P,th,L=curves(B,K,S,dev,main,float(U(.08,.5,1)),float(U(.1,1.,1)));M=P.shape[2];u=torch.linspace(0,1,M,device=dev)
    # close pairs: some lashes copied 3-7 px aside
    n=K//10
    if n:P[:,:n]=P[:,K-n:]+torch.stack([-torch.sin(th[:,K-n:]),torch.cos(th[:,K-n:])],-1)*(U(3,7,B,n,1,1)+U(-3,3,B,n,1,1)*u[:,None]);th[:,:n]=th[:,K-n:];L[:,:n]=L[:,K-n:]
    ds=L[...,None]/M;taper=(1-u**3*U(.3,1,B,K,1));wid=U(.7,2.6,B,K,1)*(1-.45*u);dep=U(.08,.75,B,K,1)*taper;f=lambda x:x.expand(B,K,M).reshape(B,-1);T=splat(P.reshape(B,-1,2),f(dep*ds/(wid*2.5066)),f(wid),S,8)
    base=U(.25,.65,B,1,1,1)+.12*noise(B,S,90,dev)+.05*noise(B,S,28,dev)+U(0,.03,B,1,1,1)*noise(B,S,8,dev);y=torch.linspace(-1,1,S,device=dev);dark=torch.exp(-((y.view(1,1,-1,1)-U(-1,.6,B,1,1,1)+.3*noise(B,S,64,dev))/U(.08,.35,B,1,1,1))**2)*U(0,.8,B,1,1,1);I=base*(1-.8*dark)
    # shadows: 2.5-9 px wide, soft ends, often running like the lashes; NOT lashes
    KS=int(torch.randint(3,15,(1,)));Q,t2,L2=curves(B,KS,S,dev,main+U(-.5,.5,B,1),.3,.6);u2=torch.sin(math.pi*u).clamp(min=0)**.5;w2=(U(2.5,9,B,KS,1)*(1+U(0,.6,B,KS,1)*u)).reshape(B,-1);sh=splat(Q.reshape(B,-1,2)/2,(U(.05,.5,B,KS,1)*u2*L2[...,None]/M/2/1.6/2.5066*2.5).reshape(B,-1)/(w2/2)*1.3,w2/2,S//2,9);I=I*torch.exp(-F.interpolate(sh,(S,S),mode="bilinear"))
    # skin above a lid line: bright bumps with dark creases between them, one main direction; NOT lashes
    yl=U(-.2,.55,B,1,1,1)*S+.18*S*noise(B,S,128,dev)+torch.linspace(-1,1,S,device=dev).view(1,1,1,-1)*U(-.35,.35,B,1,1,1)*S;reg=torch.sigmoid((yl-torch.arange(S,device=dev).view(1,1,-1,1))/4.);KC=int(torch.randint(20,110,(1,)));P3=torch.rand(B,KC,2,device=dev)*S;a3=U(0,math.pi,B,1)+torch.randn(B,KC,device=dev)*.25;l3=U(8,60,B,KC);v=torch.linspace(-.5,.5,48,device=dev);b3=torch.randn(B,KC,device=dev)*.5;an3=a3[...,None]+b3[...,None]*v;C3=P3[:,:,None]+torch.stack([torch.cos(an3),torch.sin(an3)],-1)*(l3[...,None]*v)[...,None];w3=U(1.,3.5,B,KC,1).expand(B,KC,48).reshape(B,-1);cr=splat(C3.reshape(B,-1,2),(U(.1,.9,B,KC,1)*l3[...,None]/48/2.5066).expand(B,KC,48).reshape(B,-1)/w3,w3,S,10);bm=blur((noise(B,S,int(U(4,14,1)),dev)>.4).float(),1.2)
    on=(torch.rand(B,1,1,1,device=dev)<.7).float();I=I*(1+on*reg*(U(0,1.3,B,1,1,1)*bm+U(-.1,.4,B,1,1,1)))*torch.exp(-on*reg*cr)
    # bright texture and glints
    m=(noise(B,S,int(U(8,18,1)),dev)>1.1).float()*(noise(B,S,80,dev)>.6);I=I+blur(m,1.5)*U(0,.5,B,1,1,1);I=I*torch.exp(-T);G=splat(U(0,S,B,3,2),torch.ones(B,3,device=dev),U(1.,3.,B,3),S,9);I=I+G*(torch.rand(B,1,1,1,device=dev)<.5);s=float(U(.4,1.7,1));I=blur(I,s)+torch.randn(B,1,S,S,device=dev)*U(.002,.03,B,1,1,1);I=jpeg(I.clamp(0,1),U(.3,3.5,B))
    # answer: centre lines by direction, only where the lash is dark enough to see
    see=(1-torch.exp(-dep*(1/(wid**2+s*s)**.5)*wid)>.09);b=((th%math.pi)/math.pi*NB)%NB;lo=b.floor();fr=b-lo;p=P.reshape(B,-1,2);one=torch.full((B,K*M),1.,device=dev);w=f(see.float()*(ds/2.5066))
    Y=splat(p,w*(1-fr.reshape(B,-1)),one,S,3,(lo.long()%NB).reshape(B,-1),NB)+splat(p,w*fr.reshape(B,-1),one,S,3,((lo.long()+1)%NB).reshape(B,-1),NB);return norm(I),(Y*1.4).clamp(0,1)
def norm(I):I=torch.log(I.clamp(0,1)+.03);m=blur(I,24);return (I-m)/((blur((I-m)**2,24)+1e-4).sqrt())
class DC(nn.Module):
    def __init__(s,a,b):super().__init__();s.f=nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(8,b),nn.SiLU(),nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(8,b),nn.SiLU());s.k=nn.Conv2d(a,b,1)
    def forward(s,x):return s.f(x)+s.k(x)
class Net(nn.Module):
    def __init__(s,c=48):
        super().__init__();w=[c,c*2,c*4,c*6];s.d=nn.ModuleList([DC(1 if i==0 else w[i-1],w[i]) for i in range(4)]);s.u=nn.ModuleList([DC(w[i+1]+w[i],w[i]) for i in(2,1,0)]);s.o=nn.Conv2d(c,NB,1);nn.init.constant_(s.o.bias,-3.)
    def forward(s,x):
        h=[]
        for i,d in enumerate(s.d):x=d(x if i==0 else F.max_pool2d(x,2));h.append(x)
        for i,u in enumerate(s.u):x=u(torch.cat([F.interpolate(x,scale_factor=2,mode="bilinear",align_corners=False),h[2-i]],1))
        return s.o(x)
def loss(p,y):return F.binary_cross_entropy_with_logits(p,y,pos_weight=torch.tensor(6.,device=p.device))+1-(2*(p.sigmoid()*y).sum()+1)/(p.sigmoid().sum()+y.sum()+1)
@torch.no_grad()
def score(net,n=12,dev="cuda"):   # found = answer pixels with a prediction in the right direction within 1.5 px; clean = the other way round
    torch.manual_seed(7);a=b=c=d=0
    for _ in range(n):
        x,y=batch(8,256,dev);p=net(x).sigmoid();mx=lambda t:F.max_pool2d(torch.maximum(t,torch.maximum(t.roll(1,1),t.roll(-1,1))),3,1,1);Y=y>.4;Q=p>.5;a+=(Y&mx(Q.float()).bool()).sum().item();b+=Y.sum().item();c+=(Q&mx((y>.15).float()).bool()).sum().item();d+=Q.sum().item()
    torch.seed();return a/max(b,1),c/max(d,1)
def train(minutes,out,bs=24,dev="cuda",log=print,c=48):
    import time;net=Net(c).to(dev);ema={k:v.clone() for k,v in net.state_dict().items()};opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-3);sc=torch.amp.GradScaler();t0=time.time();i=0;last=0
    while time.time()-t0<minutes*60:
        f=(time.time()-t0)/minutes/60;lr=2e-3*min(1,(i+1)/300)*(.02+.98*.5*(1+math.cos(math.pi*f)))
        for g in opt.param_groups:g["lr"]=lr
        x,y=batch(bs,256,dev)
        with torch.autocast(dev,torch.float16):p=net(x)
        l=loss(p.float(),y);opt.zero_grad();sc.scale(l).backward();sc.unscale_(opt);nn.utils.clip_grad_norm_(net.parameters(),1.);sc.step(opt);sc.update();i+=1
        with torch.no_grad():
            for k,v in net.state_dict().items():ema[k].lerp_(v,.002 if i>1000 else .02)
        if time.time()-last>240 or i==1:last=time.time();net.eval();log("step %d, %.1f min, loss %.3f, artificial test: found %.2f, clean %.2f"%(i,(time.time()-t0)/60,l.item(),*score(net,dev=dev)));net.train();torch.save(ema,out)
    net.load_state_dict(ema);net.eval();r=score(net,dev=dev);log("END step %d: found %.3f, clean %.3f"%(i,*r));torch.save(ema,out);return r
