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
with torch.no_grad():A0=model(rnd(GS),D[(0,0)],list(use))[0];C0=model(rnd(G14),D14,list(use))[0]
_p=torch.zeros(3,GS,6,device=dv);_p[...,5]=-40.;_p[:,1,:3]=GRT[[5,200,400]];_p[:,1,5]=.5413
with torch.no_grad():_a=model(_p,D[(0,0)],list(use));_b=model(_p,[tuple(v[d[3]==1] for v in d) for d in D[(0,0)]],list(use));print("cast one lash alone = cast in the full list: largest difference %.1e of %.2f"%(float((_a-_b).abs().max()),float(_a.abs().max())),flush=True)
half=(torch.rand(GS,generator=rng,device=dv)<.5).cpu().numpy();Dh=sset(0,0,half)
W0=torch.stack([torch.as_tensor(cv2.resize(cv2.GaussianBlur(WD[i],(0,0),5.),(WW,HH),interpolation=cv2.INTER_AREA),device=dv) for i in use]);D0=torch.stack([torch.roll(W0[i],12,0) for i in use]);D0=(blur(D0[:,None],1.2)-blur(D0[:,None],4.3))[:,0]
CS=[("REAL EYE",REAL),("fake: these lashes",plant(A0,.25)),("fake: blurred lashes, no shadow",plant(D0,.25)),("fake: shadows of the OLD clumps",plant(C0,.25))];R={n:{} for n,_ in CS}
r=gfit(dic(Dh,GS),Dh,CS[1][1],GS);print("fake: these lashes, half of them unseen: %.3f unseen, %.3f in the fit"%(r[0],r[1]),flush=True)
for w in [(0,0)]+WP:
    DI=None;torch.cuda.empty_cache();DI=dic(D[w],GS)
    for n,Y_ in CS:
        r=gfit(DI,D[w],Y_,GS);R[n][w]=r;torch.cuda.empty_cache()
        if w==(0,0):print("%-34s model %.3f unseen, %.3f in the fit | per lid height %s | GPU peak %d MB"%(n,r[0],r[1],np.round(r[3],2),torch.cuda.max_memory_allocated()//2**20),flush=True)
    if w!=(0,0):print("  wrong place",w,{n[:22]:round(float(R[n][w][0]),3) for n in R},flush=True)
for n in R:v=np.array([R[n][w][0] for w in WP]);print("%-34s REAL PLACE %.3f | wrong best %.3f, median %.3f | as good %d of %d"%(n,R[n][(0,0)][0],v.max(),np.median(v),(v>=R[n][(0,0)][0]).sum(),len(v)),flush=True)
pickle.dump((R,S_),open("detect/strand_shadow_%s.pkl"%os.environ.get("NAME",os.environ["NR"]),"wb"));print("DONE")
