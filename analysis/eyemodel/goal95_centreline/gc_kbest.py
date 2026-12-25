"""MULTIPLE LINKINGS PER SITE (Valentin's idea, 2026-12-25: solve for several possible solutions, let other evidence decide). K-best matching instead of one greedy choice.
 pieces : traced curves cut wherever another curve crosses (within 5 px, > 25 deg) or another curve ends on them; pieces >= 8 px
 edges  : the linker's own candidate rules (gap <= 25 px, direction <= 35 deg, tensor-voting affinity >= .02, image support, length and turning limits), affinity unchanged, NO tuning
 site   : connected group of piece ends that share candidate edges. One linking = a set of pairs, every end used at most once
 score  : sum of log(affinity / .02) over its pairs (a pair is worth making above the linker's own threshold); all linkings ranked (beam 4000)
TRUTH TEST (synthetic): a piece belongs to the known lash it follows (>= 80 % within 3 px and 25 deg, smallest mean distance). Right linking = every two consecutive pieces of one lash
<= 25 px apart are joined at their facing ends, and nothing else is, judged on ends of pieces with a known lash. ORACLE numbers use the truth to choose and are never a result.
usage: gc_kbest.py S0 S1 S2"""
from gc_metric import *
import gc_link as LK, gc_steger as ST
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
MINAFF=.02
def pieces(cs,r=5.,ang=25,minlen=8):
    A=np.concatenate(cs); own=np.concatenate([np.full(len(c),i) for i,c in enumerate(cs)]); T=np.concatenate([tang(c) for c in cs]); isend=np.concatenate([np.r_[True,np.zeros(len(c)-2,bool),True] for c in cs]); tr=cKDTree(A); out=[]
    for i,c in enumerate(cs):
        t=tang(c); nb=tr.query_ball_point(c,r); cut=np.zeros(len(c),bool)
        for k,n in enumerate(nb):
            n=np.asarray(n); n=n[own[n]!=i]
            if len(n): cut[k]=(np.abs(T[n]@t[k])<np.cos(np.radians(ang))).any() or (isend[n].any() and 4<k<len(c)-5)
        e=np.flatnonzero(np.diff(np.r_[0,(~cut).astype(int),0])); out+=[c[a:b] for a,b in zip(e[::2],e[1::2]) if b-a>=minlen]
    return out
def edges(ps,cs,lam,mask,maxgap=25,maxdir=35,lo=1.,spk_gap=8,maxlen=260,maxturn=2.2):
    H,W=lam.shape; E=[(i,w,p[0] if w==0 else p[-1],LK.end_t(p,w)) for i,p in enumerate(ps) for w in (0,1)]; X=np.array([e[2] for e in E]); cov=np.zeros((H,W),np.uint8); [cv2.polylines(cov,[np.round(c).astype(np.int32)],False,1,5) for c in cs]; own=np.zeros((H,W),np.uint8); out={}
    for i,j in cKDTree(X).query_pairs(maxgap):
        i,j=min(i,j),max(i,j)
        if E[i][0]==E[j][0]: continue
        a,ta,b,tb=E[i][2],E[i][3],E[j][2],E[j][3]
        if np.degrees(np.arccos(np.clip(-(ta@tb),-1,1)))>maxdir: continue
        aff=np.sqrt(LK.df(a,ta,b)[0]*LK.df(b,tb,a)[0])
        if aff<MINAFF: continue
        h=LK.hermite(a,ta,b,tb); pa,pb=ps[E[i][0]],ps[E[j][0]]
        if len(h):
            q=np.round(h).astype(int); x,y=q[:,0].clip(0,W-1),q[:,1].clip(0,H-1); bad=~mask[y,x]
            if bad.sum()>spk_gap or (bad|(cov[y,x]>0)|(lam[y,x]>lo)).mean()<.7: continue
        if len(pa)+len(pb)+len(h)>maxlen or abs(LK.net_turn(pa if E[i][1]==1 else pa[::-1],h,pb if E[j][1]==0 else pb[::-1]))>maxturn: continue
        out[i,j]=float(np.log(aff/MINAFF))
    return out,X
def ranked(ed,ends,beam=4000):
    """all matchings of one site, best first: list of (score, frozenset of pairs)"""
    nb={e:[] for e in ends}
    for (i,j),s in ed.items(): nb[i].append((j,s)); nb[j].append((i,s))
    st=[(0.,frozenset(),frozenset())]
    for e in sorted(ends):
        new=[]
        for s,u,p in st:
            new.append((s,u,p))
            if e not in u: new+=[(s+w,u|{e,j},p|{(e,j)}) for j,w in nb[e] if j>e and j not in u]
        new.sort(key=lambda a:-a[0]); st=new[:beam]
    return [(s,p) for s,u,p in st]
def sites(ed):
    if not ed: return []
    k=np.array(list(ed)); n=k.max()+1; _,l=connected_components(coo_matrix((np.ones(len(k)),(k[:,0],k[:,1])),(n,n)),directed=False); g={}
    for (i,j),s in ed.items(): g.setdefault(l[i],{})[i,j]=s
    return [(d,ranked(d,sorted({e for p in d for e in p}))) for d in g.values()]
def build(ps,pairs):
    """join the pieces along the chosen pairs (cycles are opened)"""
    nx={}
    for i,j in pairs: nx[i]=j; nx[j]=i
    done=set(); out=[]
    for s0 in [2*i+w for i in range(len(ps)) for w in (0,1) if 2*i+w not in nx]+[2*i for i in range(len(ps))]:
        if s0//2 in done: continue
        e=s0; ch=[]
        while e//2 not in done:
            i=e//2; done.add(i); p=ps[i] if e%2==0 else ps[i][::-1]
            if ch: a=ch[-1]; h=LK.hermite(a[-1],LK.end_t(a,1),p[0],LK.end_t(p,0)); ch.append(h) if len(h) else None
            ch.append(p); x=e^1
            if x not in nx: break
            e=nx[x]
        out.append(resample(np.concatenate(ch)))
    return out
def truth(ps,tr):
    """piece -> known lash (or -1), and the set of right pairs"""
    lab=np.full(len(ps),-1); pos={}
    TT=[tang(t) for t in tr]; bb=[(t.min(0)-4,t.max(0)+4) for t in tr]
    for i,p in enumerate(ps):
        tp=tang(p); best=1e9
        for k,t in enumerate(tr):
            if (p.max(0)<bb[k][0]).any() or (p.min(0)>bb[k][1]).any(): continue
            d=np.linalg.norm(p[:,None]-t[None],axis=2); m=d.argmin(1); d=d.min(1); ok=(d<=3)&(np.abs((tp*TT[k][m]).sum(1))>np.cos(np.radians(25)))
            if ok.mean()>=.8 and d.mean()<best: best=d.mean(); lab[i]=k; pos[i]=(m[0],m[-1])
    R=set(); far=0
    for k in set(lab)-{-1}:
        I=sorted([i for i in np.flatnonzero(lab==k)],key=lambda i:-len(ps[i])); acc=[]
        for i in I:
            a,b=sorted(pos[i])
            if any(min(b,d)-max(a,c)>5 for c,d,_ in acc): lab[i]=-1; continue                    # second piece on the same stretch: undecidable
            acc.append((a,b,i))
        acc.sort()
        for (a,b,i),(c,d,j) in zip(acc,acc[1:]):
            if c-b>25: far+=1; continue
            ei=2*i+(1 if pos[i][1]>=pos[i][0] else 0); ej=2*j+(0 if pos[j][1]>=pos[j][0] else 1); R.add((min(ei,ej),max(ei,ej)))
    return lab,R,far
if __name__=="__main__":
    tot=[]; J={}
    for tag in sys.argv[1:]:
        f=pickle.load(open(OUT+f"trace_{tag}.pkl","rb")); z=np.load(OUT+f"synth_{tag}.npz"); cs=[p.astype(float) for p in f["P"] if len(p)>=12]; I=f["I"]; mask=f["mask"]; lam=np.max([ST.ridge(I,s)["lam"] for s in (1.5,2.2,3.)],0); tr=[resample(q.astype(float)) for q in z["px"]]
        ps=pieces(cs); ed,X=edges(ps,cs,lam,mask); S=sites(ed); lab,R,far=truth(ps,tr); known=lab>=0; allp={p for d,_ in S for p in d}
        print(f"\n{tag}: curves {len(cs)} pieces {len(ps)} (known lash {known.sum()}) | right joins <= 25 px: {len(R)}, of which offered as a candidate: {len(R&allp)} ({100*len(R&allp)/max(len(R),1):.0f} %) | same-lash gaps > 25 px (not judged) {far} | sites {len(S)}",flush=True)
        reasons=dict(direction=0,affinity=0,other=0)
        for i,j in R-allp:
            ta,tb=LK.end_t(ps[i//2],i%2),LK.end_t(ps[j//2],j%2)
            if np.degrees(np.arccos(np.clip(-(ta@tb),-1,1)))>35: reasons["direction"]+=1
            elif np.sqrt(LK.df(X[i],ta,X[j])[0]*LK.df(X[j],tb,X[i])[0])<MINAFF: reasons["affinity"]+=1
            else: reasons["other"]+=1
        print("   missing right joins, why:",reasons); pick={k:set() for k in ("top1","best of 2","best of 3","best of 5","best offered")}
        ends_in={}; 
        for n,(d,_) in enumerate(S):
            for p in d: ends_in[p[0]]=n; ends_in[p[1]]=n
        for n,(d,L) in enumerate(S):
            ends={e for p in d for e in p}; kn={e for e in ends if known[e//2]}; want={p for p in R if p[0] in ends or p[1] in ends}; judge=lambda P:({p for p in P if p[0] in kn or p[1] in kn}==want); q=lambda P:len(set(P)&want)-len({p for p in P if (p[0] in kn or p[1] in kn)}-want)
            rk=next((r for r,(s,P) in enumerate(L) if judge(P)),None); reach=want<=set(d); m=len(L)
            tot.append(dict(tag=tag,n=m,ends=len(ends),known=len(kn),rank=rk,reach=reach,want=len(want),margin=L[0][0]-L[1][0] if m>1 else 99.))
            pick["top1"]|=L[0][1]
            for K in (2,3,5): pick[f"best of {K}"]|=max(L[:K],key=lambda a:q(a[1]))[1]
            pick["best offered"]|=max(L,key=lambda a:q(a[1]))[1]
        V=np.load(OUT+"synth_vis.npz"); from gc_floor_runs import visruns; vis=[r for q,v in zip(z["px"],V[tag]) for r in visruns(q,v,z["mask"])]; from gc_gain import dress
        rg=np.random.default_rng(3); rnd=[set().union(*[L[rg.integers(len(L))][1] for d,L in S]) for _ in range(5)]; rnd3=[set().union(*[L[rg.integers(min(3,len(L)))][1] for d,L in S]) for _ in range(5)]; TR=dress(vis)
        # same pixels in every row (pieces of any length kept); BOTH directions, because leaving everything unjoined always lowers the trace -> truth side
        def rate(P): C=build(ps,P); return summary(score(dress(C),vis)),summary(score(TR,C)),len(C)
        for nm,o,Ps in [("join nothing","control",[set()]),("random linking","control",rnd),("random of top 3","control",rnd3),("top1","",[pick["top1"]])]+[(k,"ORACLE",[pick[k]]) for k in ("best of 2","best of 3","best of 5","best offered")]+[("all right joins","ORACLE",[R])]:
            q=[rate(P) for P in Ps]; g=lambda i,k:float(np.mean([x[i][k] for x in q])); J[f"{tag} {nm}"]=dict(trace_to_truth=q[0][0],truth_to_trace=q[0][1]); print(f"   {nm:16s} {o:8s} curves {np.mean([x[2] for x in q]):4.0f} px {g(0,'arc_px'):6.0f} | trace->truth mean {g(0,'ERR_all_mean'):5.2f} median {g(0,'err_all_median'):.2f} | truth->trace mean {g(1,'ERR_all_mean'):5.2f} median {g(1,'err_all_median'):.2f} cov {100*g(1,'COV3'):.0f} %, resolvable {g(1,'ERR_resolvable'):5.2f} / {g(1,'med_resolvable'):.2f} / {100*g(1,'COV3_resolvable'):.0f} %",flush=True)
    A=[t for t in tot if t["known"]>=2]
    def tab(nm,B):
        if not B: return
        K=(1,2,3,5,10); print(f"{nm}: {len(B)} sites | right linking in top K: "+"  ".join(f"{k}: {100*np.mean([t['rank'] is not None and t['rank']<k for t in B]):.0f} % (random order {100*np.mean([(min(k/t['n'],1) if t['rank'] is not None else 0) for t in B]):.0f})" for k in K)+f" | never offered {100*np.mean([t['rank'] is None for t in B]):.0f} %")
    print(); tab("ALL judged sites",A); tab("ambiguous (>= 3 linkings)",[t for t in A if t["n"]>=3]); tab("ambiguous, > 5 linkings",[t for t in A if t["n"]>5]); [tab("  "+g+" ambiguous",[t for t in A if t["tag"]==g and t["n"]>=3]) for g in sys.argv[1:]]
    one=[t for t in A if t["n"]==2]; print(f"single-candidate sites: {len(one)}, joining is right in {100*np.mean([t['rank']==0 for t in one]):.0f} %, NOT joining is right in {100*np.mean([t['rank']==1 for t in one]):.0f} % (the score always prefers joining)")
    B=[t for t in A if t["n"]>=3 and t["rank"] is not None]; print("ambiguous and offered, top 1 / 3:",f"{100*np.mean([t['rank']<1 for t in B]):.0f} / {100*np.mean([t['rank']<3 for t in B]):.0f} %")
    json.dump(dict(sites=[{k:(v if not isinstance(v,(np.integer,np.floating,np.bool_)) else v.item()) for k,v in t.items()} for t in tot],scores=J),open(OUT+"kbest.json","w"),indent=1)
