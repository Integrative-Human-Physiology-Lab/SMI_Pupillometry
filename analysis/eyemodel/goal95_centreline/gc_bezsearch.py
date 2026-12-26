"""JOINT TRACER BY WHOLE LASHES. State = set of cubic lashes (gc_bez) fitted jointly to the image. Discrete moves: birth (dark ridge left in the residual), death, merge end to end, swap tails at a
crossing, extend, trim, split one wide lash in two, fuse two parallel ones. Every sweep tries many moves far apart from each other: branch A = state refitted, branch B = state with the moves refitted
equally long; a move stays if the image energy + priors near it fall by more than LAM nats per added lash (LAM = the complexity cost). No truth is read by the search. Starts from the current tracer's curves,
cut at crossings.   usage: gc_bezsearch.py LAM SWEEPS tag ...   -> trace_B<tag>.pkl (same format as gc_trace); B<tag> is read by gc_metric as synthetic unless REAL"""
from gc_kbest import *
import mc2_gpu; (None if mc2_gpu._held else mc2_gpu.acquire("goal95 bezier search"))
import torch, gc_bez as BZ
from gc_bezceil import save
KB,BGW=14,2.; NEW=dict(la=np.full(BZ.KD,-1.5,np.float32),z=np.float32(0),lw=np.float32([0,-.4]))
def pts(C,n=60): u=np.linspace(0,1,n)[:,None]; return (1-u)**3*C[0]+3*u*(1-u)**2*C[1]+3*u*u*(1-u)*C[2]+u**3*C[3]
def cub(P): C=BZ.bez_of(P); return C,float(np.sqrt((seg_dist(np.asarray(P,float),pts(C))[0]**2).mean()))
class St:
    def __init__(s,C,par,bg=None): s.C=np.asarray(C,float); s.par=par; s.bg=bg
    def apply(s,mv):
        rem=sorted({i for m in mv for i in m["rem"]}); k=np.setdiff1d(np.arange(len(s.C)),rem); add=[a for m in mv for a in m["add"]]; C=[*s.C[k]]+[a[0] for a in add]; p={q:np.concatenate([s.par[q][k]]+[np.asarray(a[1][q],np.float32)[None] for a in add]) for q in s.par}; return St(C,p,s.bg)
def moves(f,I,mask,kind,rs,lam):
    C=f["C"]; N=len(C); P=[resample(pts(c)) for c in C]; pr=lambda i:{k:f["par"][k][i] for k in f["par"]}; T=[(LK.end_t(p,0),LK.end_t(p,1)) for p in P]; M=[]; bb=np.array([np.r_[p.min(0),p.max(0)] for p in P])
    if kind=="birth":
        import gc_trace as GT
        for q in GT.detect(np.where(mask,I-f["model"],0),mask,[],1.6,.8,(1.5,2.2,3.),14):
            for r in LK.turn_cut(q):
                if len(r)>=12: M.append(dict(rem=[],add=[(cub(r)[0],NEW)],kind=kind,pri=len(r)))
    if kind=="death": M=[dict(rem=[i],add=[],kind=kind,pri=-f["val"][i]) for i in range(N) if f["val"][i]<4*lam or len(P[i])<14]
    if kind in("extend","trim"):
        for i in range(N):
            for w in (0,1):
                p=P[i] if w else P[i][::-1]
                if kind=="extend":
                    e=int(rs.choice([12,24])); t=LK.end_t(p,1); q=np.concatenate([p,p[-1]+np.arange(1,e+1)[:,None]*t]); k=np.round(q[-e:]).astype(int); k[:,0]=k[:,0].clip(0,I.shape[1]-1); k[:,1]=k[:,1].clip(0,I.shape[0]-1)
                    if mask[k[:,1],k[:,0]].mean()<.6 or len(q)>260: continue
                else:
                    if len(p)<30: continue
                    q=p[:-12]; c=f["con"][i]; c=c if w else c[::-1]
                    if c[-12:].mean()>6: continue
                c_=cub(q)[0]; M.append(dict(rem=[i],add=[(c_ if w else c_[::-1],pr(i))],kind=kind,pri=rs.random()))
    if kind in("merge","swap","fuse"):
        for i in range(N):
            for j in np.flatnonzero((bb[:,0]<bb[i,2]+40)&(bb[:,2]>bb[i,0]-40)&(bb[:,1]<bb[i,3]+40)&(bb[:,3]>bb[i,1]-40)):
                if j<=i: continue
                if kind=="merge":
                    for a in (0,1):
                        for b in (0,1):
                            x,y=P[i][-a],P[j][-b]; v=y-x; g=np.linalg.norm(v)
                            if g>40 or T[i][a]@T[j][b]>-np.cos(np.radians(40)): continue
                            p=P[i] if a else P[i][::-1]; q=P[j][::-1] if b else P[j]
                            if v@T[i][a]<0: p=p[:max(6,len(p)-int(g))]
                            elif g>6 and v@T[i][a]/g<np.cos(np.radians(45)): continue
                            if len(p)+len(q)>270: continue
                            h=LK.hermite(p[-1],LK.end_t(p,1),q[0],LK.end_t(q,0)); c,r=cub(resample(np.concatenate([p]+([h] if len(h) else [])+[q])))
                            if r<2.5: M.append(dict(rem=[i,j],add=[(c,pr(i if len(P[i])>len(P[j]) else j))],kind=kind,pri=-r-g/40))
                else:
                    D=np.linalg.norm(P[i][:,None]-P[j][None],axis=2); k,l=np.unravel_index(D.argmin(),D.shape)
                    if D[k,l]>5: continue
                    if kind=="fuse":
                        near=D.min(1)<3.5; nj=D.min(0)<3.5
                        if max(near.mean(),nj.mean())<.7: continue
                        o=i if len(P[i])>=len(P[j]) else j; M.append(dict(rem=[i,j],add=[(C[o],pr(o))],kind=kind,pri=rs.random()))
                    else:
                        if min(k,len(P[i])-k,l,len(P[j])-l)<10: continue
                        ti,tj=tang(P[i])[k],tang(P[j])[l]; s=ti@tj
                        if abs(s)<np.cos(np.radians(45)): continue
                        q=P[j] if s>0 else P[j][::-1]; l2=l if s>0 else len(q)-1-l; A,ra=cub(resample(np.concatenate([P[i][:k-3],q[l2+3:]]))); B,rb=cub(resample(np.concatenate([q[:l2-3],P[i][k+3:]])))
                        if max(ra,rb)<2.5: M.append(dict(rem=[i,j],add=[(A,pr(i)),(B,pr(j))],kind=kind,pri=-ra-rb))
    if kind=="split":
        for i in range(N):
            if np.median(f["w"][i])<6.2 or len(P[i])<24: continue
            t=tang(P[i]); n=np.stack([-t[:,1],t[:,0]],1); o=np.linspace(-1,1,len(n))[:,None]*rs.choice([0,1,-1]); q=pr(i).copy(); q["lw"]=q["lw"]-.6; M.append(dict(rem=[i],add=[(cub(P[i]+n*2.5*(1 if not o.any() else o))[0],q),(cub(P[i]-n*2.5*(1 if not o.any() else o))[0],q)],kind=kind,pri=rs.random()))
    return M
def key(f,m): return (m["kind"],)+tuple(np.round(np.concatenate([f["C"][i][[0,3]].ravel() for i in m["rem"]]+[a[0][[0,3]].ravel() for a in m["add"]])/6).astype(int))
LOG=[]; PTH=float(os.environ.get("PTH",".5")); POL=json.load(open(OUT+"move_policy.json")) if os.environ.get("POL") else None
def prob(k,x): p=POL[k]; return 1/(1+np.exp(-((x-np.array(p['mean']))/np.array(p['sd'])@np.array(p['w'])+p['b'])))      # learned costs (gc_movelearn.py)
def mfeat(f,A,B,m,c,lam):
    """what the image and the shapes say about one tried move (no truth)"""
    R=m["rem"]; n=len(m["add"]); g=lambda F,ix,k,fn:[float(fn(F[k][i])) for i in ix] or [0.]; ia=list(range(c,c+n)); la=[len(A["P"][i]) for i in R] or [0]; lb=[len(B["P"][i]) for i in ia] or [0]; ca,cb=g(A,R,"con",np.mean),g(B,ia,"con",np.mean); wa,wb=g(A,R,"w",np.median),g(B,ia,"w",np.median); mn=g(B,ia,"con",lambda v:np.percentile(v,10)); en=[]
    for i in ia: v=B["con"][i]; k=max(3,len(v)//4); en+=[float(v[:k].mean()),float(v[-k:].mean())]
    en=en or [0.]; rg=m["r"]
    turn=[float(np.degrees(np.abs(np.unwrap(np.arctan2(*np.diff(pts(B["C"][i]),axis=0).T[::-1]))[[0,-1]]@[-1,1]))) for i in ia] or [0.]
    ed=float(A["E"][rg].sum()-B["E"][rg].sum()); pd_=float(A["prior"][R].sum()-B["prior"][ia].sum())
    return np.array([ed,ed/max(rg.sum(),1)*100,pd_,sum(la),min(la),max(la),sum(lb),min(lb),min(ca),max(ca),min(cb),max(cb),np.log((min(wa)+1)/(max(wa)+1)),max(wb),min(mn),min(en),max(en),max(turn),float(m["pri"]),float(sum(B["val"][ia])),float(sum(A["val"][R])),float(A["E"][rg].mean()*100),float(sum(B["prior"][ia]))])
def search(I,mask,cur,lam,sweeps,tag,show=None):
    It=torch.as_tensor(I,device="cuda",dtype=torch.float32); M=torch.as_tensor(mask,device="cuda",dtype=torch.float32); rs=np.random.default_rng(0); fit=lambda s,n:BZ.fitb(It,M,s.C,s.par,s.bg,its=n,KB=KB,bgw=BGW); st=lambda f:St(f["C"],f["par"],f["bg"]); f=fit(St(cur,BZ.new_par(len(cur))),250); print(f"{tag} start: lashes {len(cur)}, energy {f['E'].sum()+f['prior'].sum():.0f}",flush=True); tried={}; order=["death","birth","merge","extend","birth","swap","merge","trim","extend","fuse","split"]; H,W=I.shape; t0=time.time(); acc={}
    for it in range(sweeps):
        kind=order[it%len(order)]; Ms=[m for m in moves(f,I,mask,kind,rs,lam) if tried.get(key(f,m),-99)<it-60]; Ms.sort(key=lambda m:-m["pri"]); lab=np.zeros((H,W),np.uint8); sel=[]
        for m in Ms:                                                       # moves kept apart by ~ 20 px, each with its own judging region
            r=np.zeros((H,W),np.uint8); [cv2.polylines(r,[np.round(q).astype(np.int32)],False,1,17) for q in [pts(f["C"][i]) for i in m["rem"]]+[pts(a[0]) for a in m["add"]]]
            if (lab&r).any(): continue
            lab|=cv2.dilate(r,np.ones((9,9),np.uint8)); m["r"]=r>0; m["key"]=key(f,m); sel.append(m)
        if not sel: continue
        s0=st(f); A=fit(s0,60); B=fit(s0.apply(sel),60); rem=sorted({i for m in sel for i in m["rem"]}); nk=len(s0.C)-len(rem); ok=[]; c=nk
        for m in sel:
            ea=A["E"][m["r"]].sum()+A["prior"][m["rem"]].sum()+lam*len(m["rem"]); n=len(m["add"]); eb=B["E"][m["r"]].sum()+B["prior"][c:c+n].sum()+lam*n; c+=n; tried[m["key"]]=it
            x=mfeat(f,A,B,m,c-n,lam); LOG.append(dict(kind=kind,it=it,x=x,rem=[pts(f["C"][i]) for i in m["rem"]],add=[pts(q) for q in B["C"][c-n:c]]))
            if (eb<ea) if POL is None else (prob(kind,x)>PTH if kind in POL else eb<ea): ok.append(m)
        acc.setdefault(kind,[0,0]); acc[kind][0]+=len(ok); acc[kind][1]+=len(sel); f=B if len(ok)==len(sel) else fit(St(A["C"],A["par"],A["bg"]).apply(ok),40) if ok else A
        if it%11==10: print(f"{tag} sweep {it+1}: lashes {len(f['C'])}, energy {f['E'].sum()+f['prior'].sum():.0f}, with cost {f['E'].sum()+f['prior'].sum()+lam*len(f['C']):.0f}, kept/tried "+" ".join(f"{k} {a}/{b}" for k,(a,b) in acc.items())+f", {time.time()-t0:.0f}s",flush=True); acc={}; show and show(f); mc2_gpu.between()
    return fit(st(f),300)
def start(tag):
    f=pickle.load(open(OUT+f"trace_{tag}.pkl","rb")); cs=[p.astype(float) for p in f["P"] if len(p)>=12]; ps=pieces(cs); out=[]; todo=list(ps)
    while todo:
        p=todo.pop(); c,r=cub(p)
        if r>1. and len(p)>=30: h=len(p)//2; todo+=[p[:h],p[h:]]
        else: out.append(c)
    return f["I"],f["mask"],out
if __name__=="__main__":
    lam,sw=float(sys.argv[1]),int(sys.argv[2]); from gc_bezceil import report; from gc_floor_runs import visruns
    for tag in sys.argv[3:]:
        I,mask,cur=start(tag); sh=None; nm=("B" if tag[0] in "SP" else "TB")+tag+(os.environ.get("SUF",""))
        if tag[0]=="S" and os.environ.get("PEEK"):                          # development layouts only: progress against truth is printed, never used
            assert tag not in ("S3","S4","S5"); z=np.load(OUT+f"synth_{tag}.npz"); V=z["vis"] if "vis" in z else np.load(OUT+"synth_vis.npz")[tag]; vis=[r for q,v in zip(z["px"],V) for r in visruns(q,v,z["mask"])]; report("current tracer",tag,vis); sh=lambda f:(save(f,nm,I,mask),report("   peek",nm,vis))
        if os.environ.get('ORACLE'): cur=[BZ.bez_of(v) for v in vis]; print('ORACLE START (control, never a result)')
        f=search(I,mask,cur,lam,sw,tag,sh); save(f,nm,I,mask); sh and sh(f); pickle.dump(LOG,open(OUT+f'moves_{tag}{os.environ.get("SUF","")}.pkl','wb')) if tag[0]=='S' else None; LOG.clear()
