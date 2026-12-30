# GLOBAL SEARCH: every clump x a grid of rise / bend / side tilt cast once; best combination by coordinate descent on the Gram matrix from 64 random starts, then gradient polish. must find planted answers first.
# SANITY TEST (Valentin): plant shadows with a KNOWN answer in the same 8 pictures (same lashes, lamp, masks, noise), run the same clump fit + the free lid-riding picture, compare with the real eye (.168 / .42).
# A same clumps as the model | B finer: ~60 pieces, each own height | C fine + the camera shows only half of the casters | D no shadow: blurred copy of the lashes themselves, riding with the lid | E = B with twice the noise
import sys,os,time
[os.environ.setdefault(*q) for q in(("ROOT","1"),("TMP_LED","0"),("NR","two_eye"),("NCL","14"))];src=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/clump_light.py").read();ST_=int(sys.argv[1]);sys.argv=["x",os.environ["NCL"],"24",str(ST_)];exec(src[:src.index("t=time.time();r=fit(setup(0,0))")])
wm=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/what_moves.py").read();ns=wm[wm.index("LIDS=torch"):wm.index("for n,sp in [")].replace("def fit(","def fitfree(").replace("fit(sp,lam,[i","fitfree(sp,lam,[i");exec(ns)
LB14,G14=LB,G;LF,GF=clumps_root(60);print("fine pieces",GF,flush=True);REAL=Yf.clone();rng=torch.Generator(device=dv).manual_seed(int(sys.argv[3]) if len(sys.argv)>9 else 3)
def dset(lb,g):
    global LB,G
    LB,G=lb,g;return setup(0,0)
def unit(I):
    I=I*MKS;I=(I-I.sum((1,2),keepdim=True)/MKS.sum((1,2))[:,None,None])*MKS;return I/(I**2).sum((1,2),keepdim=True).sqrt()
def rnd(g):return torch.stack([torch.rand(g,generator=rng,device=dv)*1.3+.1,torch.rand(g,generator=rng,device=dv)*.16-.08,torch.rand(g,generator=rng,device=dv)*.6-.3,torch.zeros(g,device=dv),torch.zeros(g,device=dv),torch.rand(g,generator=rng,device=dv)*1.5],-1)[None]
def noise():N=torch.randn(8,1,HH,WW,generator=rng,device=dv);return unit((blur(N,1.2)-blur(N,4.3))[:,0])
def plant(I,s):return unit(unit(I)*(1-s)**.5+noise()*s**.5)
F_=dset(LF,GF);D14=dset(LB14,G14)

GR=[(a,b,c) for a in np.linspace(-.4,1.8,23) for b in(-.08,-.04,0.,.04,.08) for c in(-.3,-.15,0.,.15,.3)];K=len(GR);GRT=torch.tensor(GR,device=dv).float();MI=[MKS[i].bool() for i in use]
def dic(DA,g=None):   # -> per lid height (G*K, pixels)
    g=g or G14;o=[[] for _ in use]
    with torch.no_grad():
        for q in range(g):
            for a in range(0,K,115):
                k=GRT[a:a+115];p=torch.zeros(len(k),g,6,device=dv);p[...,5]=-40.;p[:,q,:3]=k;p[:,q,5]=.5413;J=model(p,DA,list(use));[o[i].append(J[:,i][:,MI[i]].half()) for i in use]
    return [torch.cat(x) for x in o]
def search(DI,Y_,tr,g=None,S=64,sweeps=12,seed=0):
    g=g or G14;y=[Y_[i][MI[i]] for i in use];Q=sum((DI[i].float()@DI[i].float().T) for i in tr)/len(tr);b=sum(DI[i].float()@y[i] for i in tr)/len(tr);n=Q.diagonal().clamp(min=1e-9);r=torch.Generator(device=dv).manual_seed(seed);ks=torch.randint(0,K,(S,g),generator=r,device=dv)+torch.arange(g,device=dv)*K;st=torch.zeros(S,g,device=dv)
    for it in range(sweeps):
        for q in torch.randperm(g,generator=r,device=dv).tolist():
            R=slice(q*K,q*K+K);st[:,q]=0;c=b[R][None]-torch.einsum("sg,sgk->sk",st,Q[ks][:,:,R]);gain=c.clamp(min=0)**2/n[R];j=gain.argmax(1);ks[:,q]=j+q*K;st[:,q]=(c.gather(1,j[:,None])[:,0]/n[ks[:,q]]).clamp(min=0)
    A=Q[ks[:,:,None],ks[:,None,:]];sc=2*(st*b[ks]).sum(1)-torch.einsum("sg,sgh,sh->s",st,A,st);return ks,st,sc
def polish(ks,st,DA,tr,g,n=8,steps=120):
    kk=ks%K;par=torch.cat([GRT[kk],torch.zeros(*kk.shape,2,device=dv),(st.clamp(min=1e-3)+torch.log(-torch.expm1(-st.clamp(min=1e-3))))[...,None]],-1)[:n].clone().requires_grad_(True);opt=torch.optim.Adam([par],lr=1.,betas=(.9,.98));lr=torch.tensor([.02,.005,.012,.02,.02,.06],device=dv)
    for it in range(steps):
        e=expl(par,DA,tr).mean(1);loss=(-e+.002*(par[...,3]**2+par[...,4]**2).mean(1)).sum();opt.zero_grad();old=par.detach().clone();loss.backward();opt.step()
        with torch.no_grad():par[:]=old+(par-old)*lr*(1 if it<.7*steps else .3)
    with torch.no_grad():e=expl(par,DA,tr).mean(1);j=int(e.argmax());return par[j:j+1].detach(),float(e[j])
def gfit(DI,DA,Y_,g=None,pol=True):
    g=g or G14;Yf[:]=Y_;out=[];tr_=[];gr=[];P=[]
    for te in FOLD:
        tr=[i for i in use if i not in te];ks,st,sc=search(DI,Y_,tr,g);o=sc.argsort(descending=True);gr.append(float(sc[o[0]]));p,e=polish(ks[o],st[o],DA,tr,g,steps=120 if pol else 1)
        with torch.no_grad():out+=expl(p,DA,list(te))[0].tolist()
        tr_.append(e);P.append(p[0].cpu().numpy())
    return np.mean(out),np.mean(tr_),np.mean(gr),out,P
