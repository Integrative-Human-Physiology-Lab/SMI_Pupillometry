"""Round 0b: known-truth items planted into real clips (PREREG section 9 g). Same size and gates as round 0: 88 items, 2 forms x 5 raters,
50 sheets each. The rater folders go to a neutral path; the key stays in the key folder. usage: rt_round0b.py [--smoke]"""
import sys, os, shutil, pickle, numpy as np, rt_items as I, rt_kit as K, rt_plant as P
from rt_common import *
if __name__ == "__main__":
    sm = "--smoke" in sys.argv; name, kit = ("_smoke0b", ROOT + "_work/smoke_kit/") if sm else ("round0b", "D:/rk0b/")
    Q = {k: 1 for k in P.QUOTA} if sm else P.QUOTA; c = ROOT + "_work/items0b.pkl"
    if sm or not os.path.exists(c):
        items, left = P.known(Q, 720000)
        if not sm: pickle.dump((items, left), open(c, "wb"))
    else: items, left = pickle.load(open(c, "rb"))
    for it in items: it.pop("bin", None)
    items = I.deal(items, 1 if sm else 2, np.random.default_rng(20261226)); n = lambda f: {str(k): sum(f(i) == k for i in items) for k in sorted({f(i) for i in items}, key=str)}
    print(n(lambda i: (i["form"], i["cls"]))); print(n(lambda i: i["meta"]["state"])); print(n(lambda i: i["meta"]["region"])); print("clips", len({i["meta"]["clip"] for i in items}), "missing", {str(k): v for k, v in left.items() if v})
    ex = {items[0]["cls"]: items[0]} if sm else {it["cls"]: it for it in I.known({("lash", 1): 1, ("shadow", 1): 1, ("surface", 1): 1, ("nothing", "shifted"): 1}, 700000, per_clip=1)}
    K.build(name, items, 1 if sm else 2, 1 if sm else 5, 2 if sm else 6, ex, 20261226, dict(note=__doc__), kit=kit)
    if sm: shutil.rmtree(KEYDIR + name); shutil.rmtree(kit); print("SMOKE OK")
