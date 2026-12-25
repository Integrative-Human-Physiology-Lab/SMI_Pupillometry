"""Round 0: known-truth items only (no study video, no model). Tests whether AI raters can do the task at all, per item type.
2 forms x 5 raters; per form 44 items + 6 repeats = 50 sheets."""
import os, pickle, numpy as np, rt_items as I, rt_kit as K
Q = {("lash", 0): 8, ("lash", 1): 8, ("lash", 2): 8, ("shadow", 0): 12, ("shadow", 1): 12, ("surface", 0): 8, ("surface", 1): 8, ("nothing", "shifted"): 8, ("nothing", "foreign"): 8, ("near", ""): 8}
if __name__ == "__main__":
    ex = {it["cls"]: it for it in I.known({("lash", 1): 1, ("shadow", 1): 1, ("surface", 1): 1, ("nothing", "shifted"): 1}, 700000, per_clip=1)}
    c = K.ROOT + "_key_DO_NOT_GIVE/_items_round0.pkl"
    if not os.path.exists(c): pickle.dump(I.known(Q, 710000, per_clip=2), open(c, "wb"))
    items = I.deal(pickle.load(open(c, "rb")), 2, np.random.default_rng(20261225)); print({f: {c: sum(i["form"] == f and i["cls"] == c for i in items) for c in ("lash", "shadow", "surface", "nothing", "near")} for f in (0, 1)}, "clips", len({i["meta"]["clip"] for i in items}))
    K.build("round0", items, 2, 5, 6, ex, 20261225, dict(note=__doc__))
