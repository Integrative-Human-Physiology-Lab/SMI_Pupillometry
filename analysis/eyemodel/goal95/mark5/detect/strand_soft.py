# SOFT RULE: lashes follow one height rule along the lid, each may stray at a cost MU. MU is chosen on planted fakes (their real place against 16 wrong places), then and only then the real eye is scored with it
# shadows from SINGLE lashes (video strands, repeat across the blink) instead of the averaged clumps. each lash its own rise / bend / side + strength; same global search, same target (AREA=3: streaks A, B, C), same 14 wrong places, planted fakes in the same run
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/gsearch.py").read().replace("range(0,K,115)","range(0,K,23)").replace("GRT[a:a+115]","GRT[a:a+23]").replace("Q=sum((DI[i].float()@DI[i].float().T) for i in tr)/len(tr)","Q=gram(DI,tr)"))
def gram(DI,tr):   # same matrix, built in blocks (memory)
    n=len(DI[0]);Q=torch.zeros(n,n,device=dv)
    for i in tr:
        X=DI[i].float()
        for a in range(0,n,1024):Q[a:a+1024]+=X[a:a+1024]@X.T
    Q/=len(tr);return Q
import strand_set as SS,pickle
def dic(DA,g=None):   # same as gsearch.dic, but only the points of the lash in question are cast
    g=g or G14;o=[[] for _ in use]
    with torch.no_grad():
        for q in range(g):
            sub=[]
            for d in DA:k=d[3]==q;sub.append(tuple(v[k] for v in d))
            for a in range(0,K,115):
                k=GRT[a:a+115];p=torch.zeros(len(k),g,6,device=dv);p[...,5]=-40.;p[:,q,:3]=k;p[:,q,5]=.5413;J=model(p,sub,list(use));[o[i].append(J[:,i][:,MI[i]].half()) for i in use]
    return [torch.cat(x) for x in o]
S_=SS.strands();GS=len(S_)
def sset(dx,mir,keep=None):
    o=[]
    for i in use:
        l=L.lid[i];P=[];DD=[];GG=[];SD=[]
        for q,(_,c,_) in enumerate(S_):
            if keep is not None and not keep[q]:continue
            p,_=SS.at(L.FR[i],c);n=np.maximum(np.hypot(*np.gradient(p,axis=0).T),1e-6);t=np.gradient(p,axis=0)/n[:,None];k=p[:,1]>np.interp(p[:,0],np.arange(787),l)-15;p=p[k];t=t[k]
            if len(p)<4:continue
            for e in(-3,0,3):   # a lash is some px wide
                r=p+e*np.c_[-t[:,1],t[:,0]];b=np.interp(r[:,0],np.arange(787),l);x=r[:,0]+dx if not mir else 860-r[:,0]+dx;P.append(np.c_[x,r[:,1]-b+np.interp(x,np.arange(787),l)]);DD.append(((r[:,1]-b)*MM).clip(0));GG.append(np.full(len(r),q));SD.append((r[:,0]-p[:,0].mean())*MM*(-1 if mir else 1))
        P=np.concatenate(P);o.append((T(P),T(np.concatenate(DD)),torch.full((len(P),),1.,device=dv),torch.as_tensor(np.concatenate(GG),device=dv).long(),T(np.concatenate(SD))))
    return o
WP=[(d,0) for d in(-110,-90,-70,-50,-30,30,50,70,90,110)]+[(q,1) for q in(-60,-20,20,60)];D={w:sset(*w) for w in [(0,0)]+WP};rng.manual_seed(101);print("lashes",GS,"points per lid height",[len(q[0]) for q in D[(0,0)]],flush=True)

ROOTX_=torch.tensor([float(np.median(c[:4,0])) for _,c,_ in S_],device=dv).float();UROOT_=((ROOTX_-ROOTX_.min())/(ROOTX_.max()-ROOTX_.min()))

SH_=[(q,b_,d_) for q in np.linspace(-.4,2.2,27) for b_ in(-.06,0.,.06) for d_ in(-.2,0.,.2)];KK=len(SH_);ST2=torch.tensor(SH_,device=dv).float()
def dic2(DA):
    o=[[] for _ in use]
    with torch.no_grad():
        for q in range(GS):
            sub=[tuple(v[d[3]==q] for v in d) for d in DA]
            for a in range(0,KK,81):
                k=ST2[a:a+81];p=torch.zeros(len(k),GS,6,device=dv);p[...,5]=-40.;p[:,q,:3]=k;p[:,q,5]=.5413;J=model(p,sub,list(use));[o[i].append(J[:,i][:,MI[i]]) for i in use]
    return [torch.cat(x) for x in o]
RS=[(a,b) for a in(0.,.5,1.,1.5,2.) for b in(0.,.5,1.,1.5,2.)]
def soft(DI,Q8,Y_,mu,sweeps=10):   # starts: 25 rules; every lash picks its best shape minus the cost; the rule is refitted to the picked lashes
    y=[Y_[i][MI[i]] for i in use];b8=torch.stack([DI[i]@y[i] for i in use]);out=[];ins=[]
    for te in FOLD:
        tr=[i for i in use if i not in te];Q=Q8[tr].mean(0) if Q8.ndim==3 else None;b=b8[tr].mean(0);n=Q.diagonal().clamp(min=1e-9);S=len(RS);rl=torch.tensor(RS,device=dv).float();cb=torch.zeros(S,device=dv);ks=torch.arange(GS,device=dv)[None].expand(S,GS)*KK;ks=ks.clone();st=torch.zeros(S,GS,device=dv);g=torch.Generator(device=dv).manual_seed(0)
        for it in range(sweeps):
            for q in torch.randperm(GS,generator=g,device=dv).tolist():
                Rr=slice(q*KK,q*KK+KK);st[:,q]=0;c=b[Rr][None]-torch.einsum("sg,sgk->sk",st,Q[ks][:,:,Rr]);r0=rl[:,0]*(1-UROOT_[q])+rl[:,1]*UROOT_[q];pen=mu*(((ST2[None,:,0]-r0[:,None])/.3)**2+((ST2[None,:,1]-cb[:,None])/.06)**2+(ST2[None,:,2]/.2)**2);gain=c.clamp(min=0)**2/n[Rr]-pen;v,j=gain.max(1);ks[:,q]=j+q*KK;st[:,q]=torch.where(v>0,c.gather(1,j[:,None])[:,0]/n[ks[:,q]],torch.zeros_like(v)).clamp(min=0)
            w=(st>0).float()+1e-3;r=ST2[ks%KK][...,0];X=torch.stack([1-UROOT_,UROOT_],-1);A=torch.einsum("sg,gi,gj->sij",w,X,X)+.05*torch.eye(2,device=dv);rl=torch.linalg.solve(A,torch.einsum("sg,gi,sg->si",w,X,r)+.05*rl);cb=(w*ST2[ks%KK][...,1]).sum(1)/w.sum(1)
        P=((ST2[ks%KK][...,0]-(rl[:,:1]*(1-UROOT_)+rl[:,1:]*UROOT_))/.3)**2+((ST2[ks%KK][...,1]-cb[:,None])/.06)**2+(ST2[ks%KK][...,2]/.2)**2;e=2*(st*b[ks]).sum(1)-torch.einsum("sg,sgh,sh->s",st,Q[ks[:,:,None],ks[:,None,:]],st);j=int((e-mu*(P*(st>0)).sum(1)).argmax());ins.append(float(e[j]))
        for i in te:I=(st[j][:,None]*DI[i][ks[j]]).sum(0);out.append(float(2*(I@y[i])-I@I))
    return np.mean(out),np.mean(ins),int((st[j]>0).sum())
def pl(a,b,c,sd):
    p=torch.zeros(1,GS,6,device=dv);p[0,:,0]=a*(1-UROOT_)+b*UROOT_+sd*torch.randn(GS,generator=rng,device=dv);p[0,:,1]=c;p[0,:,2]=sd*.3*torch.randn(GS,generator=rng,device=dv);p[0,:,5]=.5413+(sd>0)*torch.randn(GS,generator=rng,device=dv)*.5
    with torch.no_grad():return model(p,D[(0,0)],list(use))[0]
W0=torch.stack([torch.as_tensor(cv2.resize(cv2.GaussianBlur(WD[i],(0,0),5.),(WW,HH),interpolation=cv2.INTER_AREA),device=dv) for i in use]);D0=torch.stack([torch.roll(W0[i],12,0) for i in use]);D0=(blur(D0[:,None],1.2)-blur(D0[:,None],4.3))[:,0]

MUS=(.0003,.001,.003,.01,.03);CS=[]
for sc in(.15,.4):
    for q in range(3):a,b,c=float(torch.rand(1,generator=rng,device=dv)*1.4+.2),float(torch.rand(1,generator=rng,device=dv)*1.4+.2),float(torch.rand(1,generator=rng,device=dv)*.08-.04);CS.append(("fake scatter %.2f no %d"%(sc,q+1),plant(pl(a,b,c,sc),.25)))
CS+=[("no shadow, blurred lashes",plant(D0,.25)),("REAL EYE",REAL)];WP=[(d,0) for d in(-110,-90,-70,-50,-30,-20,20,30,50,70,90,110)]+[(q,1) for q in(-60,-20,20,60)];D.update({w:sset(*w) for w in WP if w not in D});R={}
for w in [(0,0)]+WP:
    DI=dic2(D[w]);Q8=torch.stack([d@d.T for d in DI])
    for n,Y_ in CS:
        for mu in MUS:R[n,mu,w]=soft(DI,Q8,Y_,mu)
    print("place",w,"done",time.strftime("%X"),flush=True);del DI,Q8;torch.cuda.empty_cache();pickle.dump(R,open("detect/strand_soft_%s.pkl"%os.environ["NR"],"wb"))
def line(n,mu):v=np.array([R[n,mu,w][0] for w in WP]);x=R[n,mu,(0,0)];return x[0],v.max(),int((v>=x[0]).sum()),"%-28s cost %.4f: real place %.3f (fit %.3f, %d lashes used) | wrong best %.3f median %.3f | as good %d of %d"%(n,mu,x[0],x[1],x[2],v.max(),np.median(v),(v>=x[0]).sum(),len(v))
FK=[n for n,_ in CS if n.startswith("fake")];T_={mu:(sum(line(n,mu)[2]==0 for n in FK),np.mean([line(n,mu)[0]-line(n,mu)[1] for n in FK])) for mu in MUS};best=max(MUS,key=lambda m:T_[m]);print("PLANTS ONLY, cost: (passed of 6, mean lead over the best wrong place)",{m:(a,round(float(b),3)) for m,(a,b) in T_.items()},"-> chosen",best)
for n in FK+["no shadow, blurred lashes","REAL EYE"]:print(line(n,best)[3])
print("real eye at the other costs (not used for the verdict):",[(m,round(float(line("REAL EYE",m)[0]),3),line("REAL EYE",m)[2]) for m in MUS]);print("DONE")
