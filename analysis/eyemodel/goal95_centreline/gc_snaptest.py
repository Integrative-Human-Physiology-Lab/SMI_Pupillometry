"""Do the per-lash slopes look like SNAPPING onto a neighbour? If a strand locks onto the next lash, the shift at the fitted lid heights equals the distance to a neighbouring T curve.
Compare |shift| (strand centre, at the median training height) with the distance to the nearest parallel neighbour on the side it moves to, against the same with slopes shuffled."""
from gc_metric import *
B=pickle.load(open(OUT+f"ba_{sys.argv[1]}.pkl","rb")); P=[np.asarray(p) for p in next(v for v in B["views"] if v["nm"]=="T")["px"]]; T=[tang(p,3) for p in P]; h=np.median([v["c"][0,1] for v in B["views"] if v["nm"]!="T" and not v["held"]]); o=np.array([np.median(x) for x in B["o1"]])*h/50; print("median training lid shift",round(h),"px; |lash shift| there p50/p90",np.percentile(np.abs(o),[50,90]).round(1))
A=np.concatenate(P); TA=np.concatenate(T); own=np.concatenate([np.full(len(p),i) for i,p in enumerate(P)]); gap=np.full((len(P),2),np.nan)
for i,(p,t) in enumerate(zip(P,T)):
    q=p[::3]; tt=t[::3]; n=np.stack([-tt[:,1],tt[:,0]],1); r=[[],[]]
    for a,b,c in zip(q,tt,n):
        v=A-a; al=v@b; pe=v@c; m=(np.abs(al)<2)&(np.abs(TA@b)>np.cos(np.radians(25)))&(own!=i)&(np.abs(pe)<30)&(np.abs(pe)>2)
        for s in (0,1): u=np.abs(pe[m&((pe>0)==bool(s))]); r[s].append(u.min() if len(u) else np.nan)
    gap[i]=[np.nanmedian(x) if np.isfinite(x).mean()>.5 else np.nan for x in r]
def hit(o):
    g=gap[np.arange(len(o)),(o>0).astype(int)]; k=(np.abs(o)>3)&np.isfinite(g); return np.mean(np.abs(np.abs(o[k])-g[k])<1.5),k.sum()
rs=np.random.default_rng(0); r=hit(o); nl=[hit(rs.permutation(o))[0] for _ in range(500)]; print(f"of {r[1]} strands that shift > 3 px and have a parallel neighbour on that side, {100*r[0]:.0f} % land within 1.5 px of it; shuffled {100*np.mean(nl):.0f} % (95 %: {100*np.percentile(nl,97.5):.0f})")
