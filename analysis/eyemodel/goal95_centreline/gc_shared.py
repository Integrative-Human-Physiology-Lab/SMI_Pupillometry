"""SHARED-IDENTITY tracer on the clump-held-still stacks (PREREG_closing.json). K stretches = K tiles of one image; every lash has one copy per tile, all copies tied to their common mean (control points, sd TIE px).
Moves (gc_bezsearch.moves) are proposed on the mean curve and the mean residual, applied to all copies at once and judged on the energy summed over the tiles. Cost per lash = LAM (1 + (K-1)/2): each further
copy brings half the free numbers of a new lash. K = 1 is exactly the joint tracer. No truth, no score enters.   usage: gc_shared.py <out tag> <tile,tile,...> <sweeps> ; tiles = stack names without 'stack_K'"""
import gc_bezsearch as BS; from gc_bezsearch import *; import gc_trace as GT, gc_online as OL
LAM,TIE,GAP=30.,2.,20
def run(tiles,sweeps,tag,start=None):
    Z=[np.load(OUT+f"stack_K{t}.npz") for t in tiles]; Is=[z["mean"] for z in Z]; Ms=[z["mask"] for z in Z]; K=len(Is); h,w=Is[0].shape; H=h+GAP; I=np.full((H*K,w),100.,np.float32); M=np.zeros((H*K,w),np.float32)
    for k in range(K): I[k*H:k*H+h]=Is[k]; M[k*H:k*H+h]=Ms[k]
    off=np.array([[0,k*H] for k in range(K)],float); It=torch.as_tensor(I,device="cuda"); Mt=torch.as_tensor(M,device="cuda"); lam=LAM*(1+(K-1)/2); meanI=np.mean(Is,0).astype(np.float32); anyM=np.mean(Ms,0)>=.5
    if start is None: f0=GT.run(meanI,anyM,"K"+tag+"L"); cs=[p.astype(float) for p in f0["P"] if len(p)>=12]; ps=pieces(cs); start=[]; todo=list(ps)
    else: todo=[]
    while todo:
        p=todo.pop(); c,r=cub(p)
        if r>1. and len(p)>=30: a=len(p)//2; todo+=[p[:a],p[a:]]
        else: start.append(c)
    sp=lambda C:(np.asarray(C)[:,None]+off[None,:,None]).reshape(-1,4,2)
    fit=lambda s,n:BZ.fitb(It,Mt,s.C,s.par,s.bg,its=n,KB=KB,bgw=BGW,couple=(K,off,TIE) if K>1 else None); st=lambda f:St(f["C"],f["par"],f["bg"])
    def view(f):                                                          # the lash set seen as one image (mean over copies), in the format moves() reads
        n=len(f["C"])//K; C=(f["C"].reshape(n,K,4,2)-off[None,:,None]).mean(1); P=[resample(pts(c)) for c in C]; g=lambda key,i:np.mean([np.interp(np.linspace(0,1,len(P[i])),np.linspace(0,1,len(f[key][i*K+k])),f[key][i*K+k]) for k in range(K)],0); res=np.mean([(I-f["model"])[k*H:k*H+h]*Ms[k] for k in range(K)],0)
        return dict(C=C,P=P,con=[g("con",i) for i in range(n)],w=[g("w",i) for i in range(n)],val=f["val"].reshape(n,K).sum(1),prior=f["prior"].reshape(n,K).sum(1),par={q:f["par"][q].reshape((n,K)+f["par"][q].shape[1:]).mean(1) for q in f["par"]},model=meanI-res)
    ex=lambda m:dict(rem=[i*K+k for i in m["rem"] for k in range(K)],add=[(c+off[k],p) for c,p in m["add"] for k in range(K)])
    def slide(f):                                                          # one copy alone: if it is not on a dark line of its own stretch, move it (up to 21 px) to the place with the strongest dark ridge along it
        n=len(f["C"]); C2=f["C"].copy(); tr=[]
        for i in range(n):
            k=i%K; p=resample(pts(f["C"][i]-off[k])); 
            if len(p)<15: continue
            r=OL.prof(Is[k],p); 
            if (r[:,2]*(np.abs(r[:,0])<=1.5)).sum()>=.5*r[:,2].sum(): continue
            sh=[(dx,dy) for dx in range(-21,22,3) for dy in range(-21,22,3)]; g=lambda a:float(cv2.remap(lamk[k].astype(np.float32),(p[:,0]+a[0]).astype(np.float32)[None],(p[:,1]+a[1]).astype(np.float32)[None],1).mean()); b=max(sh,key=g)
            if g(b)<1.5*max(g((0,0)),.3): continue
            C2[i]=f["C"][i]+np.array(b); r_=np.zeros(I.shape,np.uint8); [cv2.polylines(r_,[np.round(pts(c)).astype(np.int32)],False,1,17) for c in (f["C"][i],C2[i])]; tr.append((i,r_>0))
        if not tr: return f,(0,0)
        A=fit(st(f),60); par={q:f["par"][q].copy() for q in f["par"]}
        for i,_ in tr: par["la"][i]=-1.; par["z"][i]=0; par["lw"][i]=[0,-.4]
        B=fit(St(C2,par,f["bg"]),60); ok=[i for i,r in tr if float(B["E"][r].sum())+B["prior"][i]<float(A["E"][r].sum())+A["prior"][i]]; C3=A["C"].copy(); p3={q:A["par"][q].copy() for q in A["par"]}
        for i in ok: C3[i]=B["C"][i]; [p3[q].__setitem__(i,B["par"][q][i]) for q in p3]
        return (fit(St(C3,p3,A["bg"]),40) if ok else A),(len(ok),len(tr))
    f=fit(St(sp(start),BZ.new_par(len(start)*K)),250); rs=np.random.default_rng(0); tried={}; order=["death","birth","merge","extend","birth","swap","merge","trim","extend","fuse","split"]+(["slide"] if K>1 else []); lamk=[np.max([ST.ridge(Is[k],q)["lam"] for q in (1.5,2.2,3.)],0)*Ms[k] for k in range(K)]; t0=time.time(); print(tag,"tiles",tiles,"start lashes",len(start),"energy",round(float(f["E"].sum()+f["prior"].sum())),flush=True); acc={}
    for it in range(sweeps):
        kind=order[it%len(order)]
        if kind=="slide": f,q=slide(f); acc["slide"]=list(q); continue
        v=view(f); cand=moves(v,meanI,anyM,kind,rs,lam)
        if kind=='birth' and K>1:                                          # a lash seen in some stretches only washes out in the mean residual: look in every stretch
            for k in range(K): cand+=moves(dict(v,model=meanI-(I-f['model'])[k*H:k*H+h]*Ms[k]),meanI,anyM,kind,rs,lam)
        L=[m for m in cand if tried.get(key(v,m),-99)<it-60]; L.sort(key=lambda m:-m["pri"]); lab=np.zeros((h,w),np.uint8); sel=[]
        for m in L:
            r=np.zeros((h,w),np.uint8); [cv2.polylines(r,[np.round(q).astype(np.int32)],False,1,17) for q in [pts(v["C"][i]) for i in m["rem"]]+[pts(a[0]) for a in m["add"]]]
            if (lab&r).any(): continue
            lab|=cv2.dilate(r,np.ones((9,9),np.uint8)); m["r"]=r>0; m["key"]=key(v,m); sel.append(m)
        if not sel: continue
        A=fit(st(f),60); B=fit(st(f).apply([ex(m) for m in sel]),60); c=len(v["C"])-len({i for m in sel for i in m["rem"]}); ok=[]; sE=lambda F,r:sum(float(F["E"][k*H:k*H+h][r].sum()) for k in range(K)); pr=lambda F,ix:float(F["prior"].reshape(-1,K)[ix].sum())
        for m in sel:
            n=len(m["add"]); ea=sE(A,m["r"])+pr(A,m["rem"])+lam*len(m["rem"]); eb=sE(B,m["r"])+pr(B,list(range(c,c+n)))+lam*n; c+=n; tried[m["key"]]=it
            if eb<ea: ok.append(m)
        a=acc.setdefault(kind,[0,0]); a[0]+=len(ok); a[1]+=len(sel); f=B if len(ok)==len(sel) else fit(St(A["C"],A["par"],A["bg"]).apply([ex(m) for m in ok]),40) if ok else A
        if it%11==10: print(f"{tag} sweep {it+1}: lashes {len(f['C'])//K}, energy {f['E'].sum()+f['prior'].sum():.0f}, kept/tried "+" ".join(f"{k} {a}/{b}" for k,(a,b) in acc.items())+f", {time.time()-t0:.0f}s",flush=True); acc={}; mc2_gpu.between()
    f=fit(st(f),300); n=len(f["C"])//K; out=[]
    for k,t in enumerate(tiles):                                           # one file per tile, same lash order in all = shared identity
        ix=[i*K+k for i in range(n)]; g=dict(P=[f["P"][i]-off[k] for i in ix],con=[f["con"][i] for i in ix],w=[f["w"][i] for i in ix],sig=[f["sig"][i] for i in ix],C=f["C"][ix]-off[k],par={q:f["par"][q][ix] for q in f["par"]},val=f["val"][ix],model=f["model"][k*H:k*H+h],B=f["B"][k*H:k*H+h],T=f["T"][k*H:k*H+h],I=Is[k],mask=Ms[k],tiles=tiles); pickle.dump(g,open(OUT+f"trace_K{tag}_{t}.pkl","wb"))
    v=view(f); pickle.dump(dict(C=v["C"],par=v["par"],tiles=tiles,val=v["val"]),open(OUT+f"shared_K{tag}.pkl","wb")); return f
if __name__=="__main__":
    a=sys.argv[1:]
    for i in range(0,len(a),3): run(a[i+1].split(","),int(a[i+2]),a[i]); mc2_gpu.between()
