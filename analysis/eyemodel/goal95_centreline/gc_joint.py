"""JOINT TRACER, moves judged on the image (PREREG_tracer.json). For every site (gc_kbest: ends that could be joined) each candidate linking, incl. "join nothing", is refitted JOINTLY with all curves of
its neighbourhood by the ribbon image model (gc_ribbon) in its own tile; many tiles = one mosaic = one GPU fit. Features of a linking (image misfit near the site, curvature, darkness and width jump
across the join, number of joins, hidden length, linker affinity) -> conditional logit whose weights (= the complexity costs) are learned on development layouts only.
usage: gc_joint.py feat <tag> ...   -> joint_<tag>.pkl"""
from gc_kbest import *
SZ=112; KTOP=8; COLS=7
FE=["misfit","curv","jump_dark","jump_width","joins","gap","aff","ends_free"]
def small_sites(ed,X,lim=SZ-40):
    """sites whose ends fit in a tile: the weakest edges of a too large group are removed (removed edges are counted)"""
    out=[]; todo=[d for d,_ in sites_raw(ed)]; cut=0
    while todo:
        d=todo.pop(); e=sorted({q for p in d for q in p}); 
        if np.ptp(X[e],axis=0).max()<=lim and len(e)<=14: out.append(d); continue
        k=min(d,key=d.get); d=dict(d); d.pop(k); cut+=1; todo+=[g for g,_ in sites_raw(d)]
    return out,cut
def sites_raw(ed):
    if not ed: return []
    k=np.array(list(ed)); n=k.max()+1; _,l=connected_components(coo_matrix((np.ones(len(k)),(k[:,0],k[:,1])),(n,n)),directed=False); g={}
    for (i,j),s in ed.items(): g.setdefault(l[i],{})[i,j]=s
    return [(d,None) for d in g.values()]
def ext(P,w,n=6):
    a=P[0] if w==0 else P[-1]; t=LK.end_t(P,w); E=a+np.arange(1,n+1)[:,None]*t; return np.concatenate([E[::-1],P]) if w==0 else np.concatenate([P,E])
def clip(P,lo,hi,minlen=6):
    ok=((P>=lo)&(P<=hi)).all(1); e=np.flatnonzero(np.diff(np.r_[0,ok.astype(int),0])); return [P[a:b] for a,b in zip(e[::2],e[1::2]) if b-a>=minlen]
def prep(tag):
    f=pickle.load(open(OUT+f"trace_{tag}.pkl","rb")); cs=[p.astype(float) for p in f["P"] if len(p)>=12]; I=f["I"]; mask=f["mask"]; lam=np.max([ST.ridge(I,s)["lam"] for s in (1.5,2.2,3.)],0); ps=pieces(cs); ed,X=edges(ps,cs,lam,mask); D,cut=small_sites(ed,X)
    S=[]
    for d in D:
        L=ranked(d,sorted({e for p in d for e in p})); T=L[:KTOP]
        if not any(len(p)==0 for _,p in T): T=T[:KTOP-1]+[(0.,frozenset())]
        S.append((d,T))
    return f,cs,I,mask,ps,ed,X,S,cut
def feats(tag,its=250):
    import torch, gc_ribbon as RB, mc2_gpu
    f,cs,I,mask,ps,ed,X,S,cut=prep(tag); H,W=I.shape; top=set().union(*[T[0][1] for _,T in S]); print(tag,"pieces",len(ps),"sites",len(S),"edges cut to fit tiles",cut,"linkings",sum(len(T) for _,T in S),flush=True)
    pb=np.array([np.r_[p.min(0),p.max(0)] for p in ps]); J=[]
    for n,(d,T) in enumerate(S):
        e=sorted({q for p in d for q in p}); c=np.round((X[e].min(0)+X[e].max(0))/2).astype(int); o=np.array([np.clip(c[0]-SZ//2,0,W-SZ),np.clip(c[1]-SZ//2,0,H-SZ)]); near=[i for i in range(len(ps)) if pb[i][0]<=o[0]+SZ+30 and pb[i][2]>=o[0]-30 and pb[i][1]<=o[1]+SZ+30 and pb[i][3]>=o[1]-30]; mp={i:k for k,i in enumerate(near)}; es=set(e)
        for r,(s,P) in enumerate(T):
            pr=[(a,b) for a,b in (top-T[0][1])|set(P) if a//2 in mp and b//2 in mp]; used={x for p in pr for x in p}; q=[]
            for i in near:
                p=ps[i]
                for w in (0,1):
                    if 2*i+w in es and 2*i+w not in used: p=ext(p,w)
                q.append(p)
            C=[x for c_ in build(q,[(2*mp[a//2]+a%2,2*mp[b//2]+b%2) for a,b in pr]) for x in clip(c_-o,3,SZ-4)]; J.append(dict(site=n,rank=r,o=o,C=C,P=P,score=s,ends=X[e]-o,d=d))
    dev="cuda"; t0=time.time()
    for b in range(0,len(J),COLS*COLS):
        B=J[b:b+COLS*COLS]; M=np.zeros((COLS*SZ,COLS*SZ),np.float32); Im=np.full_like(M,100.); cur=[]; own=[]
        for k,j in enumerate(B):
            y,x=k//COLS*SZ,k%COLS*SZ; ox,oy=j["o"]; Im[y:y+SZ,x:x+SZ]=I[oy:oy+SZ,ox:ox+SZ]; m=mask[oy:oy+SZ,ox:ox+SZ].astype(np.float32).copy(); m[:3]=m[-3:]=0; m[:,:3]=m[:,-3:]=0; M[y:y+SZ,x:x+SZ]=m; cur+=[c+np.array([x,y]) for c in j["C"]]; own+=[k]*len(j["C"])
        torch.manual_seed(0); g=RB.fit(torch.as_tensor(Im,device=dev),torch.as_tensor(M,device=dev),cur,its=its); own=np.array(own); r=(g["model"]-Im)/1.5; rob=(np.sqrt(1+r*r)-1)*M
        for k,j in enumerate(B):
            y,x=k//COLS*SZ,k%COLS*SZ; yy,xx=np.mgrid[:SZ,:SZ]; E=j["ends"]; near=(((xx[...,None]-E[:,0])**2+(yy[...,None]-E[:,1])**2).min(-1)<14**2); j["misfit"]=float((rob[y:y+SZ,x:x+SZ]*near).sum()/6); ix=np.flatnonzero(own==k); Q=[g["P"][i]-np.array([x,y]) for i in ix]; con=[g["con"][i] for i in ix]; wd=[g["w"][i] for i in ix]; cv=0.; jd=jw=gap=0.
            for p in Q:
                if len(p)<14: continue
                a=p[4:-4]; s2=(p[8:]-2*a+p[:-8])/16.; nr=(np.linalg.norm(a[:,None]-E[None],axis=2).min(1)<12); cv+=float((s2**2).sum(1)[nr].sum())
            for a,b_ in j["P"]:
                pa,pb_=X[a]-j["o"],X[b_]-j["o"]; gap+=float(np.linalg.norm(pa-pb_)); v=[]
                for q0,e_ in ((pa,a),(pb_,b_)):
                    inw=-LK.end_t(ps[e_//2],e_%2); z=q0+inw*np.arange(3,13)[:,None]; bst=(9e9,0,0)
                    for p,c_,w_ in zip(Q,con,wd):
                        D=np.linalg.norm(z[:,None]-p[None],axis=2); m=D.min(1).mean()
                        if m<bst[0]: q_=D.argmin(1); bst=(m,float(np.median(c_[q_])),float(np.median(w_[q_])))
                    v.append(bst)
                jd+=abs(np.log((v[0][1]+2)/(v[1][1]+2))); jw+=abs(np.log((v[0][2]+.5)/(v[1][2]+.5)))
            j["f"]=np.array([j["misfit"],1e3*cv,jd,jw,len(j["P"]),gap/10,j["score"],len(E)-2*len(j["P"])],float); j["Q"]=Q
        print(f"   {b+len(B)}/{len(J)} {time.time()-t0:.0f}s",flush=True); mc2_gpu.between()
    pickle.dump(dict(J=J,ps=ps,cs=cs,S=S,X=X),open(OUT+f"joint_{tag}.pkl","wb"))
if __name__=="__main__" and sys.argv[1]=="feat":
    import mc2_gpu; (None if mc2_gpu._held else mc2_gpu.acquire("goal95 joint tracer"))
    for t in sys.argv[2:]: feats(t)
