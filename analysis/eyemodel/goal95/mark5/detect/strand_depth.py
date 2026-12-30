# DEPTH FROM MOTION (lash_depth.pkl) x one common scale + one rule for all lashes. extra control: depths swapped between lashes.
# from strand_rule.py: ONE RULE for all lashes: rise at the left end, rise at the right end (linear in between, by root position), one bend, one strength. every combination cast (no search that can get stuck); chosen on 6 lid heights, scored on the 2 left out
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
MD=pickle.load(open('detect/lash_depth.pkl','rb'));S_=[('m',c,1.) for c in MD['C']];ZM=MD['Z'];GS=len(S_)
def sset(dx,mir,keep=None,perm=None):
    o=[]
    for i in use:
        l=L.lid[i];P=[];DD=[];GG=[];SD=[]
        for q,(_,c,_) in enumerate(S_):
            if keep is not None and not keep[q]:continue
            p,_=SS.at(L.FR[i],c);n=np.maximum(np.hypot(*np.gradient(p,axis=0).T),1e-6);t=np.gradient(p,axis=0)/n[:,None];k=p[:,1]>np.interp(p[:,0],np.arange(787),l)-15;p=p[k];t=t[k];zq=ZM[q] if perm is None else np.interp(np.linspace(0,1,len(c)),np.linspace(0,1,len(ZM[perm[q]])),ZM[perm[q]]);zq=zq[k]
            if len(p)<4:continue
            for e in(-3,0,3):   # a lash is some px wide
                r=p+e*np.c_[-t[:,1],t[:,0]];b=np.interp(r[:,0],np.arange(787),l);x=r[:,0]+dx if not mir else 860-r[:,0]+dx;P.append(np.c_[x,r[:,1]-b+np.interp(x,np.arange(787),l)]);DD.append(((r[:,1]-b)*MM).clip(0));GG.append(np.full(len(r),q));SD.append(zq)
        P=np.concatenate(P);o.append((T(P),T(np.concatenate(DD)),torch.full((len(P),),1.,device=dv),torch.as_tensor(np.concatenate(GG),device=dv).long(),T(np.concatenate(SD))))
    return o
WP=[(d,0) for d in(-110,-90,-70,-50,-30,30,50,70,90,110)]+[(q,1) for q in(-60,-20,20,60)];D={w:sset(*w) for w in [(0,0)]+WP};rng.manual_seed(101);print("lashes",GS,"points per lid height",[len(q[0]) for q in D[(0,0)]],flush=True)

ROOTX_=torch.tensor([float(np.median(c[:4,0])) for _,c,_ in S_],device=dv).float();UROOT_=((ROOTX_-ROOTX_.min())/(ROOTX_.max()-ROOTX_.min()))
KZ=(-1.2,-.8,-.5,-.25,0.,.25,.5,.8,1.2);RULE_=[(a,b,c,k) for a in np.linspace(-.4,2.0,11) for b in np.linspace(-.4,2.0,11) for c in(-.06,0.,.06) for k in KZ];RULET_=torch.tensor(RULE_,device=dv).float()
def allcast(DA,YS):   # only the two sums needed are kept: overlap with each target, own size
    B=[];N=[];y=torch.stack([torch.stack([Y_[i]*MKS[i] for i in use]) for Y_ in YS])
    with torch.no_grad():
        for a in range(0,len(RULE_),10):
            k=RULET_[a:a+10];p=torch.zeros(len(k),GS,6,device=dv);p[...,0]=k[:,:1]*(1-UROOT_)+k[:,1:2]*UROOT_;p[...,1]=k[:,2:3];p[...,2]=k[:,3:4];p[...,5]=.5413;J=model(p,DA,list(use));B.append(torch.einsum("chij,thij->tch",J,y));N.append((J**2).sum((2,3)))
    return torch.cat(B,1),torch.cat(N)
def score(b,n):   # one strength >= 0
    out=[];pk=[];ins=[]
    for te in FOLD:
        tr=[i for i in use if i not in te];s=(b[:,tr].sum(1)/n[:,tr].sum(1).clamp(min=1e-9)).clamp(min=0);e=(2*s*b[:,tr].sum(1)-s*s*n[:,tr].sum(1))/len(tr);j=int(e.argmax());ins.append(float(e[j]));pk.append(tuple(round(float(v),2) for v in RULE_[j]));out+=[float(2*s[j]*b[j,i]-s[j]**2*n[j,i]) for i in te]
    return np.mean(out),np.mean(ins),out,pk
def pl(a,b,c,sd,kz=.5):
    p=torch.zeros(1,GS,6,device=dv);p[0,:,0]=a*(1-UROOT_)+b*UROOT_+sd*torch.randn(GS,generator=rng,device=dv);p[0,:,1]=c;p[0,:,2]=kz;p[0,:,5]=.5413+(sd>0)*torch.randn(GS,generator=rng,device=dv)*.5
    with torch.no_grad():return model(p,D[(0,0)],list(use))[0]
W0=torch.stack([torch.as_tensor(cv2.resize(cv2.GaussianBlur(WD[i],(0,0),5.),(WW,HH),interpolation=cv2.INTER_AREA),device=dv) for i in use]);D0=torch.stack([torch.roll(W0[i],12,0) for i in use]);D0=(blur(D0[:,None],1.2)-blur(D0[:,None],4.3))[:,0]
CS=[("REAL EYE",REAL),("fake: same rule",plant(pl(.7,1.1,.03,0.),.25)),("fake: rule + own scatter .15",plant(pl(.7,1.1,.03,.15),.25)),("fake: rule + own scatter .4",plant(pl(.9,.5,-.03,.4),.25)),("fake: depth does not matter",plant(pl(.9,.5,-.03,.15,0.),.25)),("fake: blurred lashes, no shadow",plant(D0,.25))]
WP=[(d,0) for d in(-110,-90,-70,-50,-30,-20,20,30,50,70,90,110)]+[(q,1) for q in(-60,-20,20,60)];D.update({w:sset(*w) for w in WP if w not in D});R={n:{} for n,_ in CS}
for w in [(0,0)]+WP:
    J,NN=allcast(D[w],[Y_ for _,Y_ in CS])
    for q,(n,Y_) in enumerate(CS):R[n][w]=score(J[q],NN)
    if w==(0,0):
        for n in R:r=R[n][w];print("%-34s explains %.3f unseen, %.3f in the fit | per lid height %s | rise left, right, bend, depth scale: %s"%(n,r[0],r[1],np.round(r[2],2),r[3]),flush=True)
    del J;torch.cuda.empty_cache()
SW={n:[] for n in R}
for q in range(12):
    J,NN=allcast(sset(0,0,perm=np.random.default_rng(q).permutation(GS)),[Y_ for _,Y_ in CS]);[SW[n].append(score(J[k],NN)[0]) for k,(n,_) in enumerate(CS)];del J;torch.cuda.empty_cache()
iz=[j for j,r in enumerate(RULE_) if r[3]==0.];J,NN=allcast(D[(0,0)],[Y_ for _,Y_ in CS]);FULL=RULE_;RULE_=[FULL[j] for j in iz]
for k,(n,_) in enumerate(CS):print("%-34s no depth %.3f | WITH DEPTH FROM MOTION %.3f | depths swapped: median %.3f best %.3f, as good %d of 12"%(n,score(J[k][iz],NN[iz])[0],R[n][(0,0)][0],np.median(SW[n]),max(SW[n]),sum(v>=R[n][(0,0)][0] for v in SW[n])),flush=True)
RULE_=FULL
for n in R:v=np.array([R[n][w][0] for w in WP]);print("%-34s REAL PLACE %.3f | wrong best %.3f, median %.3f | as good %d of %d | %s"%(n,R[n][(0,0)][0],v.max(),np.median(v),(v>=R[n][(0,0)][0]).sum(),len(v),np.round(v,2).tolist()),flush=True)
pickle.dump((R,S_),open("detect/strand_depth_%s.pkl"%os.environ["NR"],"wb"));print("DONE")
