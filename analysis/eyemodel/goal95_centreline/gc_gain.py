"""Error against NUMBER OF STACKS in the consensus trace. usage: gc_gain.py synth | real
synth: layouts S1, S2, noise draws 0-15 build, draw 16 is the held-out reference trace. Scored against (a) that held-out trace = what the real metric sees, (b) the TRUTH from the
       consensus side (is what we claim right?), (c) the TRUTH from the lash side (what do we miss?).
real : even-block stacks only, mapped to f531 with the smooth 16-number warps of the T-ONLY folds (ev<b>T: shapes from T alone, every pose held out). Reference = the T trace, which is
       not in the pool. H1 / H2 are never touched here. 'arm still' in synth has no warp error and no lash movement; the gap to 'real' measures those."""
from gc_consensus import *
from gc_floor_runs import visruns
import gc_tail
import warnings; warnings.filterwarnings("ignore")
NS=(1,2,4,8,16); REP=5
def dress(cs):
    """plain polylines -> records for score(); resolvable = nearest other curve >= 8 px"""
    A=np.concatenate(cs); own=np.concatenate([np.full(len(c),i) for i,c in enumerate(cs)]); tr=cKDTree(A); O=[]
    for i,P in enumerate(cs): nb=tr.query_ball_point(P,8.); O.append(dict(P=P,t=tang(P),len=len(P),con=None,med=0,id=i,pair=-1,clump=False,res=np.array([not (own[k]!=i).any() for k in nb])))
    return O
def PB(q): x,y=q[:,0]/700-1,q[:,1]/300-1; return np.stack([x*0+1,x,y,x*x,x*y,y*y,x**3,x*x*y],1)
def inv(p,c):
    q=p.copy()
    for _ in range(30): q=p-PB(q)@c
    return q
def real_pool():
    out=[]
    for b in (2,4,6):
        B=pickle.load(open(OUT+f"ba_ev{b}T.pkl","rb"))
        for v in B["views"]:
            f=OUT+f"trace_M{v['nm']}.pkl"
            if not v["held"] or not os.path.exists(f): continue
            assert (v["g0"]//9000)%2==0; out.append((v["g0"],[resample(inv(c["P"],v["c"])) for c in traces(f"M{v['nm']}")[1] if not c["hug"]],v["rms"],float(v["c"][0,1])))
    return out
KEY=("ERR_all_mean","err_all_median","COV3","ERR_resolvable","med_resolvable","COV3_resolvable")
def line(nm,ss): m={k:float(np.mean([s[k] for s in ss])) for k in KEY}; print(f"  {nm:34s} mean {m['ERR_all_mean']:5.2f} median {m['err_all_median']:5.2f} cov {100*m['COV3']:3.0f} % | resolvable mean {m['ERR_resolvable']:5.2f} median {m['med_resolvable']:5.2f} cov {100*m['COV3_resolvable']:3.0f} %  (spread of mean {np.std([s['ERR_all_mean'] for s in ss]):.2f})",flush=True); return m
def linkpx(A,C):
    """px of the mean that come from linking (split + crossing + parallel, rules of gc_tail.py)"""
    x=gc_tail.split(A,C,[0]*len(C),[False]*len(C)); return float(x[np.isin(x[:,1],(2,3,4)),0].sum()/len(x))
def by_height(h,N,how):
    """similar: every run of N neighbours in lid height (at most 6, evenly chosen); varied: N poses spread over the whole height range, 6 different offsets"""
    o=np.argsort(h); n=len(h)
    if how=="similar": st=np.unique(np.linspace(0,n-N,min(6,n-N+1)).round().astype(int)); return [list(o[a:a+N]) for a in st]
    r=np.random.default_rng(11); e=np.linspace(h.min(),h.max()+1e-6,N+1); S=[]
    for _ in range(6):
        s=[]
        for k in range(N):                                   # one pose per height bin; an empty bin takes the unused pose nearest its centre
            c=[i for i in range(n) if e[k]<=h[i]<e[k+1] and i not in s]; s.append(int(r.choice(c)) if c else int(min((i for i in range(n) if i not in s),key=lambda i:abs(h[i]-(e[k]+e[k+1])/2))))
        S.append(s)
    return S
def subsets(n,N,rs): return [list(range(n))] if N>=n else [sorted(rs.choice(n,N,replace=False)) for _ in range(REP)]
if __name__=="__main__":
    mode=sys.argv[1]; out={}; rs=np.random.default_rng(7)
    if mode=="synth":
        V=np.load(OUT+"synth_vis.npz")
        for k in (1,2):
            tag=[f"S{k}n{j:02d}" for j in range(17)]; tag=[t for t in tag if os.path.exists(OUT+f"trace_{t}.pkl")]; ref=traces(tag[-1])[0]; pool=[[c["P"] for c in traces(t)[1]] for t in tag[:-1]]; z=np.load(OUT+f"synth_S{k}.npz"); tr=[r for q,v in zip(z["px"],V[f"S{k}"]) for r in visruns(q,v,z["mask"])]; TR=dress(tr); print(f"layout S{k}: {len(pool)} stacks",flush=True)
            for N in NS:
                if N>len(pool): continue
                a,b,c=[],[],[]
                for s in subsets(len(pool),N,rs): C=[q["P"] for q in consensus([pool[i] for i in s])]; a.append(summary(score(ref,C))); b.append(summary(score(dress(C),tr))); c.append(summary(score(TR,C)))
                out[f"S{k} N{N}"]=dict(ref=line(f"N={N:2d} held-out trace vs consensus",a),claim=line("     consensus vs truth",b),miss=line("     truth vs consensus",c),curves=len(C))
    elif mode=="clip":
        L=json.load(open(OUT+"cstack.json")); L=[r for r in L if os.path.exists(OUT+f"trace_C{r['g0']}.pkl")]; al={r["g0"]:traces(f"C{r['g0']}") for r in L}; pool=[[c["P"] for c in al[r["g0"]][1] if not c["hug"]] for r in L]; ref=traces("T")[0]; print("clip stacks",len(L),"(same-pose runs, H1 / H2 / T frames not in them); reference = T trace",flush=True)
        for r,p in zip(L,pool): s_=summary(score(ref,p)); print(f"   C{r['g0']} lid shift {r['shift'][1]:6.1f} px ncc {r['ncc']:.2f}: T trace vs it: median {s_['err_all_median']:.2f} cov {100*s_['COV3']:.0f} % | resolvable {s_['med_resolvable']:.2f} {100*s_['COV3_resolvable']:.0f} %",flush=True)
        nearest=np.argsort([abs(r["shift"][1]) for r in L])
        for N in NS+(len(pool),):
            a=[]
            for s in subsets(len(pool),N,rs): a.append(summary(score(ref,[q["P"] for q in consensus([pool[i] for i in s])])))
            c=[summary(score(ref,[q["P"] for q in consensus([pool[i] for i in nearest[:N]])]))]; out[f"clip N{N}"]=dict(random=line(f"N={N:2d} T trace vs consensus, random runs",a),nearest=line("     nearest lid heights",c))
        for k in ("2","4","8","all"):
            if os.path.exists(OUT+f"trace_CB{k}.pkl"):
                A,Bt=traces("CA"+k),traces("CB"+k); g=lambda x:[c["P"] for c in x[1] if not c["hug"]]; out[f"pixel {k}"]=dict(halves=line(f"PIXEL AVERAGE of {k} runs: half A vs half B",[summary(score(A[0],g(Bt))),summary(score(Bt[0],g(A)))]),T=line("     T trace vs each half",[summary(score(ref,g(A))),summary(score(ref,g(Bt)))]))
    else:
        pool=real_pool(); ref=[c for c in traces("T")[0]]; le=[c for c in ref if c["alpha"]>=.15]; print("even-block poses",[(p[0],round(p[2],2)) for p in pool])
        for N in NS+(len(pool),):
            if N>len(pool): continue
            a,b=[],[]
            for s in subsets(len(pool),N,rs): C=[q["P"] for q in consensus([pool[i][1] for i in s])]; r=score(ref,C); a.append(summary(r)); b.append(summary([x for x,y in zip(r,ref) if y["alpha"]>=.15]))
            out[f"real N{N}"]=dict(ref=line(f"N={N:2d} T trace vs consensus",a),lash=line("     lash evidence only",b),curves=len(C))
        h=np.array([p[3] for p in pool]); print("lid heights against f531, px",np.sort(h).round(0))
        for N in (2,4,8):
            if N>=len(pool): continue
            for how in ("similar","varied"):
                a=[];l=[];sp=[]
                for q in by_height(h,N,how): C=[x["P"] for x in consensus([pool[i][1] for i in q])]; a.append(summary(score(ref,C))); l.append(linkpx(ref,C)); sp.append(np.ptp(h[q]))
                out[f"real N{N} {how}"]=dict(ref=line(f"N={N:2d} {how}, span {np.mean(sp):.0f} px",a),link_px=l,span=sp); print(f"      of the mean, linking errors: {np.mean(l):.2f} px (sd {np.std(l):.2f})",flush=True)
    json.dump(out,open(OUT+f"gain_{mode}.json","w"),indent=1)
