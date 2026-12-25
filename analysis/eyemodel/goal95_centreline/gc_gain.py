"""Error against NUMBER OF STACKS in the consensus trace. usage: gc_gain.py synth | real
synth: layouts S1, S2, noise draws 0-15 build, draw 16 is the held-out reference trace. Scored against (a) that held-out trace = what the real metric sees, (b) the TRUTH from the
       consensus side (is what we claim right?), (c) the TRUTH from the lash side (what do we miss?).
real : even-block stacks only, mapped to f531 with the smooth 16-number warps of the T-ONLY folds (ev<b>T: shapes from T alone, every pose held out). Reference = the T trace, which is
       not in the pool. H1 / H2 are never touched here. 'arm still' in synth has no warp error and no lash movement; the gap to 'real' measures those."""
from gc_consensus import *
from gc_floor_runs import visruns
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
            assert (v["g0"]//9000)%2==0; out.append((v["g0"],[resample(inv(c["P"],v["c"])) for c in traces(f"M{v['nm']}")[1] if not c["hug"]],v["rms"]))
    return out
KEY=("ERR_all_mean","err_all_median","COV3","ERR_resolvable","med_resolvable","COV3_resolvable")
def line(nm,ss): m={k:float(np.mean([s[k] for s in ss])) for k in KEY}; print(f"  {nm:34s} mean {m['ERR_all_mean']:5.2f} median {m['err_all_median']:5.2f} cov {100*m['COV3']:3.0f} % | resolvable mean {m['ERR_resolvable']:5.2f} median {m['med_resolvable']:5.2f} cov {100*m['COV3_resolvable']:3.0f} %  (spread of mean {np.std([s['ERR_all_mean'] for s in ss]):.2f})",flush=True); return m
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
    else:
        pool=real_pool(); ref=[c for c in traces("T")[0]]; le=[c for c in ref if c["alpha"]>=.15]; print("even-block poses",[(p[0],round(p[2],2)) for p in pool])
        for N in NS+(len(pool),):
            if N>len(pool): continue
            a,b=[],[]
            for s in subsets(len(pool),N,rs): C=[q["P"] for q in consensus([pool[i][1] for i in s])]; r=score(ref,C); a.append(summary(r)); b.append(summary([x for x,y in zip(r,ref) if y["alpha"]>=.15]))
            out[f"real N{N}"]=dict(ref=line(f"N={N:2d} T trace vs consensus",a),lash=line("     lash evidence only",b),curves=len(C))
    json.dump(out,open(OUT+f"gain_{mode}.json","w"),indent=1)
