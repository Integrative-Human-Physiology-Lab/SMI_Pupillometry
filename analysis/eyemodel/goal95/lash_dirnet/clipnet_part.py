
# ===== video version: 7 frames in a row -> lashes by direction (12) + shadows (1) of the MIDDLE frame. artificial clips only.
# lashes ride with the lid, each with its own depth; every lash can throw a shadow on the eye: shifted by its height, softer with height, lost over the dark pupil; the eye picture moves on its own
import torch as _t
TT=7
def shiftpic(I,s):   # I B,1,S,S ; s B,2 px
    B,_,S,_=I.shape;th=torch.zeros(B,2,3,device=I.device);th[:,0,0]=1;th[:,1,1]=1;th[:,0,2]=-2*s[:,0]/S;th[:,1,2]=-2*s[:,1]/S;return F.grid_sample(I,F.affine_grid(th,I.shape,align_corners=False),mode="bilinear",padding_mode="reflection",align_corners=False)
@torch.no_grad()
def clip(B=6,S=224,dev="cuda"):
    U=lambda a,b,*s:a+(b-a)*torch.rand(*s,device=dev);N=lambda *s:torch.randn(*s,device=dev);T=TT;K=int(torch.randint(10,60,(1,)));M=96;u=torch.linspace(0,1,M,device=dev);tm=torch.linspace(-1,1,T,device=dev)
    P,th,L=curves(B,K,S,dev,U(.15*math.pi,.85*math.pi,B,1),float(U(.08,.5,1)),float(U(.1,1.,1)))
    path=lambda a:(tm[None,:,None]*N(B,1,2)*a+(tm[None,:,None]**2-.4)*N(B,1,2)*a*.5+N(B,T,2)*.25);lid=path(1.)*torch.tensor([.35,1.],device=dev)*U(0,14,B,1,1);gaze=path(1.)*U(0,6,B,1,1)*(torch.rand(B,1,1,device=dev)<.6)
    c=torch.tensor([S/2,S*.35],device=dev);G=N(B,1,2,2)*.0015*lid[...,1].abs().view(B,T,1,1)+torch.eye(2,device=dev);z=(U(-.2,.5,B,K,1)+U(-.5,.8,B,K,1)*u)*L[...,None]*.5;turn=(lid*.004)+N(B,T,2)*.002
    X=torch.einsum("bkmi,btij->btkmj",P-c,G)+c+lid[:,:,None,None]+z[:,None,...,None]*turn[:,:,None,None]+N(B,T,K,1,2)*.25+(tm[None,:,None,None,None]*N(B,1,K,1,2)*U(0,1.2,B,1,1,1,1))
    f=lambda x:x[:,None].expand(B,T,K,M).reshape(B*T,-1);ds=L[...,None]/M;wid=U(.8,2.8,B,K,1)*(1-.45*u);dep=U(.08,.75,B,K,1)*(1-u**3*U(.3,1,B,K,1));Tl=splat(X.reshape(B*T,-1,2),f(dep*ds/(wid*2.5066)),f(wid),S,8)
    # shadows of these lashes on the eye
    h=(U(.05,.5,B,1,1)+U(.1,.9,B,K,1)*u)*L[...,None]*.6;d=U(0,2*math.pi,B,1);d=torch.stack([torch.cos(d),torch.sin(d)],-1);d[...,1]=d[...,1].abs()*.8;ht=(h[:,None]*(1+lid[...,1].view(B,T,1,1)*U(-.03,.03,B,1,1,1))).clamp(min=0);Xs=X+ht[...,None]*d.view(B,1,1,1,2)*.8
    ws=(wid**2+(U(.005,.08,B,1,1)*h+.4)**2).sqrt().clamp(max=8.);has=(torch.rand(B,K,1,device=dev)<U(.2,.95,B,1,1)).float();ss=(U(.15,.9,B,K,1)*has*dep*ds/(ws*2.5066)*1.3);sh=splat(Xs.reshape(B*T,-1,2)/2,f(ss)/2*2,f(ws)/2,S//2,9);sh=F.interpolate(sh,(S,S),mode="bilinear")
    # eye: texture, dark pupil with soft edge; skin and dark lid band ride with the lid
    y=torch.arange(S,device=dev).view(1,1,-1,1).float();x=torch.arange(S,device=dev).view(1,1,1,-1).float();eye=(U(.3,.65,B,1,1,1)+.1*noise(B,S,80,dev)+.05*noise(B,S,24,dev)+U(0,.03,B,1,1,1)*noise(B,S,7,dev)).clamp(.05,1);pr=U(20,70,B,1,1,1);pu=torch.sigmoid((pr-((x-U(0,S,B,1,1,1))**2+(y-U(.4*S,1.1*S,B,1,1,1))**2).sqrt())/2.)*(torch.rand(B,1,1,1,device=dev)<.6);eye=eye*(1-pu)+.02*pu
    rep=lambda I:I[:,None].expand(B,T,*I.shape[1:]).reshape(B*T,*I.shape[1:]);E_=shiftpic(rep(eye),gaze.reshape(-1,2));l0=U(-.1,.45,B,1,1,1)*S+(x/S-.5)*U(-.5,.5,B,1,1,1)*S+10*torch.sin(x/S*3+U(0,6,B,1,1,1));skin=torch.sigmoid((l0-y)/3.);KC=60;a3=U(0,math.pi,B,1)+N(B,KC)*.25;v=torch.linspace(-.5,.5,32,device=dev);C3=(torch.rand(B,KC,2,device=dev)*S)[:,:,None]+torch.stack([torch.cos(a3),torch.sin(a3)],-1)[:,:,None]*(U(8,50,B,KC)[...,None]*v)[...,None];w3=U(1.,3.5,B,KC,1).expand(B,KC,32).reshape(B,-1);cr=splat(C3.reshape(B,-1,2),U(.05,.45,B,KC,1).expand(B,KC,32).reshape(B,-1)/w3,w3,S,10);sk=U(.3,.7,B,1,1,1)*(1+U(0,1.2,B,1,1,1)*blur((noise(B,S,int(U(4,14,1)),dev)>.4).float(),1.2))*torch.exp(-cr*U(0,1.5,B,1,1,1));band=torch.exp(-((y-l0-U(0,14,B,1,1,1))/U(5,22,B,1,1,1))**2)*U(0,1.6,B,1,1,1);ls=lid.reshape(-1,2);m=shiftpic(rep(skin),ls)
    I=E_*torch.exp(-sh)*(1-m)+shiftpic(rep(sk),ls)*m;I=I*torch.exp(-shiftpic(rep(band),ls))+rep(U(.01,.08,B,1,1,1));I=I*torch.exp(-Tl);g=splat((U(0,S,B,1,3,2)+gaze[:,:,None]).reshape(B*T,3,2),torch.ones(B*T,3,device=dev),f1(U(1,3,B,3),B,T),S,9);I=I+g*rep((torch.rand(B,1,1,1,device=dev)<.5).float());s=float(U(.4,1.6,1));I=blur(I,s)+N(B*T,1,S,S)*rep(U(.002,.025,B,1,1,1));I=jpeg(I.clamp(0,1),U(.3,3.,B*T));I=norm(I).view(B,T,S,S)
    # answers for the middle frame
    q=X[:,T//2].reshape(B,-1,2);dx=X[:,T//2];t2=torch.atan2(torch.gradient(dx[...,1],dim=-1)[0],torch.gradient(dx[...,0],dim=-1)[0]);see=dep*wid/(wid**2+s*s)**.5>.09;b=((t2%math.pi)/math.pi*NB)%NB;lo=b.floor();fr=b-lo;w=(see.float()*ds/2.5066).reshape(B,-1);one=torch.ones_like(w);Y=splat(q,w*(1-fr.reshape(B,-1)),one,S,3,(lo.long()%NB).reshape(B,-1),NB)+splat(q,w*fr.reshape(B,-1),one,S,3,((lo.long()+1)%NB).reshape(B,-1),NB);ysh=(1-torch.exp(-sh.view(B,T,S,S)[:,T//2]))*(1-m.view(B,T,S,S)[:,T//2])*(E_.view(B,T,S,S)[:,T//2]>.08)
    return I,(Y*1.4).clamp(0,1),(ysh>.06).float()[:,None]
def f1(w,B,T):return w[:,None].expand(B,T,3).reshape(B*T,3)
class ClipNet(Net):
    def __init__(s,c=48,t=TT):super().__init__(c);s.d[0]=DC(t,c);s.o=nn.Conv2d(c,NB+1,1);nn.init.constant_(s.o.bias,-3.)
def closs(p,y,ysh):return loss(p[:,:NB],y)+.4*F.binary_cross_entropy_with_logits(p[:,NB:],ysh,pos_weight=torch.tensor(2.,device=p.device))
@torch.no_grad()
def cscore(net,one=False,n=10,dev="cuda"):   # found / clean of lashes; share of shadow-only pixels wrongly called lash. one=True: the same net shown the middle frame 7 times (no movement)
    torch.manual_seed(7);r=[0.]*6
    for _ in range(n):
        x,y,ys=clip(4,224,dev);x=x[:,TT//2:TT//2+1].expand(-1,TT,-1,-1) if one else x;p=net(x);l=p[:,:NB].sigmoid();mx=lambda t:F.max_pool2d(torch.maximum(t,torch.maximum(t.roll(1,1),t.roll(-1,1))),3,1,1);Y=y>.4;Q=l>.5;r[0]+=(Y&mx(Q.float()).bool()).sum().item();r[1]+=Y.sum().item();r[2]+=(Q&mx((y>.15).float()).bool()).sum().item();r[3]+=Q.sum().item();so=(ys>0)&(F.max_pool2d(y.amax(1,keepdim=True),7,1,3)<.1);r[4]+=((l.amax(1,keepdim=True)>.5)&so).sum().item();r[5]+=so.sum().item()
    torch.seed();return r[0]/max(r[1],1),r[2]/max(r[3],1),r[4]/max(r[5],1)
def ctrain(minutes,out,bs=6,dev="cuda",log=print,t=TT):
    import time;net=ClipNet(48).to(dev);ema={k:v.clone() for k,v in net.state_dict().items()};opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-3);sc=torch.amp.GradScaler();t0=time.time();i=0;last=0
    while time.time()-t0<minutes*60:
        fr=(time.time()-t0)/minutes/60;lr=2e-3*min(1,(i+1)/300)*(.02+.98*.5*(1+math.cos(math.pi*fr)))
        for g in opt.param_groups:g["lr"]=lr
        x,y,ys=clip(bs,224,dev)
        if t==1:x=x[:,TT//2:TT//2+1].expand(-1,TT,-1,-1)
        with torch.autocast(dev,torch.float16):p=net(x)
        l=closs(p.float(),y,ys);opt.zero_grad();sc.scale(l).backward();sc.unscale_(opt);nn.utils.clip_grad_norm_(net.parameters(),1.);sc.step(opt);sc.update();i+=1
        with torch.no_grad():
            for k,v in net.state_dict().items():ema[k].lerp_(v,.002 if i>1000 else .02)
        if time.time()-last>300 or i==1:last=time.time();net.eval();log("step %d, %.1f min, loss %.3f, found %.2f clean %.2f shadow taken for lash %.3f"%(i,(time.time()-t0)/60,l.item(),*cscore(net,t==1,dev=dev)));net.train();torch.save(ema,out)
    net.load_state_dict(ema);net.eval();r=cscore(net,t==1,30,dev);log("END step %d: found %.3f clean %.3f shadow taken for lash %.3f"%(i,*r));torch.save(ema,out);return r
