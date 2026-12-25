"""per held-out pose: THE METRIC for shared strands (ba_<tag>.pkl) against independent traces of the held-out stack M<g0>; chance = strands shifted along the lid. usage gc_meval.py tag ..."""
from gc_metric import *
O={}
for tag in sys.argv[1:]:
    B=pickle.load(open(OUT+f"ba_{tag}.pkl","rb")); al=[]; ch=[]
    for v in B["views"]:
        t="M"+v["nm"]
        if not v["held"] or not os.path.exists(OUT+f"trace_{t}.pkl"): continue
        ok,_=traces(t); le=[c for c in ok if c["alpha"]>=.15]; R=score(ok,v["px"]); RL=[r for r,c in zip(R,ok) if c["alpha"]>=.15]; al.append((R,RL)); Q=[q for dx in (-85,-55,55,85) for q in score(ok,[p+[dx,0] for p in v["px"]])]; ch.append(Q); O[f"{tag} {t}"]=summary(R); O[f"{tag} {t} lash-evidence"]=summary(RL); show(f"{tag} {t}",O[f"{tag} {t}"]); show("   lash evidence",O[f"{tag} {t} lash-evidence"])
    if al:
        for k,n in ((0,"ALL held poses"),(1,"ALL held poses, lash evidence")): O[f"{tag} {n}"]=summary([r for a in al for r in a[k]]); show(f"{tag} {n}",O[f"{tag} {n}"])
        O[f"{tag} chance"]=summary([r for q in ch for r in q]); show(f"{tag} CHANCE",O[f"{tag} chance"])
json.dump(O,open(OUT+"meval_"+"_".join(sys.argv[1:])+".json","w"),indent=1)
