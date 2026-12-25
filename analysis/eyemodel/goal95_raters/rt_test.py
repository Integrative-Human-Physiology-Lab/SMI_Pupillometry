"""Test of the analysis on simulated raters (no real rater, no model). usage: rt_test.py round0 | round1 | pilot_answers"""
import sys, os, csv, json, shutil, numpy as np
from rt_common import *
import rt_kit as K, rt_analyse as AN
T = ROOT + "_work/sim/"
def write(name, key, kind, seed=0):
    """kinds: good, random, yes (always lash), noshadow (calls every shadow a lash)"""
    rng = np.random.default_rng(seed); d = f"{T}{name}_{kind}"; shutil.rmtree(d, ignore_errors=True); rows = {}; hard = {u: rng.normal(2.4, 1.0) for u in key["items"]}; bias = {}
    for v in key["views"]:
        t = key["items"][v["uid"]].get("truth") or key["items"][v["uid"]]["cls"].replace("known_", ""); f = "yes"
        if t == "near": t, f = "nothing", "no"
        b = bias.setdefault(v["rater"], rng.normal(0, .4)); p = .97 / (1 + np.exp(-hard[v["uid"]] - b)); a = t if rng.random() < p else rng.choice(AN.ID[:4])
        if kind == "random": a = rng.choice(AN.ID)
        if kind == "yes": a = "lash"
        if kind == "noshadow" and t == "shadow": a = "lash" if rng.random() < .8 else "shadow"
        rows.setdefault(v["rater"], []).append([v["item"], a, "na" if a in ("nothing", "cannot_tell") else f, int(rng.integers(1, 4))])
    for r, q in rows.items(): os.makedirs(f"{d}/{r}"); csv.writer(open(f"{d}/{r}/answers.csv", "w", newline="")).writerows([K.HEAD] + q)
    return d
def fake_key(err, seed=0):
    """round-1 shaped key without pictures; the model is wrong on a share err of its calls"""
    rng = np.random.default_rng(seed); It, V = {}, []; n = 0
    for f in range(4):
        L = ["lash"] * 14 + ["shadow"] * 8 + ["miss"] * 8 + ["undetermined"] * 4 + ["decoy"] * 8 + ["known_" + t for t in ("lash", "shadow", "surface", "nothing") for _ in (0, 1)]; us = []
        for c in L:
            tr = {"lash": "lash", "shadow": "shadow", "miss": "nothing", "undetermined": rng.choice(["lash", "shadow"]), "decoy": "nothing"}.get(c, c[6:])
            if c in ("lash", "shadow", "miss") and rng.random() < err: tr = {"lash": rng.choice(["nothing", "surface", "shadow"]), "shadow": "lash", "miss": "lash"}[c]
            u = f"u{n:03d}"; n += 1; us.append(u); It[u] = dict(form=f, cls=c, truth=str(tr), clip=f"g{rng.integers(12) + 12 * f}", contrast=float(rng.uniform(2, 20)), region=str(rng.choice(["temporal", "central", "nasal"])), state=str(rng.choice(["open", "closed"])), known=c.startswith("known"), stratum=str(rng.integers(5)), stratum_size=int(rng.integers(3, 40)))
        for p in range(5): V += [dict(rater=f"rater_{f * 5 + p + 1:02d}", form=f, item=f"item_{i + 1:04d}", uid=u, repeat=k) for i, (u, k) in enumerate([(u, 0) for u in us] + [(u, 1) for u in us[:6]])]
    return dict(items=It, views=V, ridge_counts={"1": [30, 9]}, frames_without_answers=[])
if __name__ == "__main__":
    if sys.argv[1] in ("round0", "round0b", "round0c"):
        key = json.load(open(KEYDIR + sys.argv[1] + "/key.json"))
        for kind in ("good", "random", "yes", "noshadow"): r = AN.main(sys.argv[1], write(sys.argv[1], key, kind)); print(kind, "gate", r["gate"], "alpha", r["alpha_identity"], "repeats", r["repeats_same_answer"], {k: (v["accuracy"], v["lower95"]) for k, v in r["known_truth"].items()})
    if sys.argv[1] == "round1":
        os.makedirs(KEYDIR + "_simtest", exist_ok=True); out = {}
        for err in (0, .05, .1, .2, .3):
            for kind in ("good", "random", "yes", "noshadow") if err == 0 else ("good",):
                for s in range(3 if kind != "good" else 25):
                    key = fake_key(err, 100 * s + int(err * 10)); json.dump(key, open(KEYDIR + "_simtest/key.json", "w")); r = AN.main("_simtest", write("_simtest", key, kind, s)); out.setdefault((err, kind), []).append(r["VERDICT"])
                p = r.get("main", {}).get("P1_lash_or_not"); print("model error", err, "raters", kind, {v: out[err, kind].count(v) for v in set(out[err, kind])}, "| last: alpha", p["alpha"], "delta", p["delta"], "lower", p["lower95"], "decoy", r["main"]["decoy_gate"]["lower95"], "excluded", len(r["excluded"]), "|", r["judged"]) if "main" in r else print("model error", err, "raters", kind, r["VERDICT"])
        shutil.rmtree(KEYDIR + "_simtest")
    if sys.argv[1] == "pilot_answers":                      # PLACEHOLDER labels on ridge lines of TRAINING frames: no model, meaning nothing
        import rt_frames as FR, rt_round1 as R1
        fr = [f["frame"] for f in json.load(open(KEYDIR + "frames_pilot.json"))["frames"]]; V = FR.clips(fr); rng = np.random.default_rng(0); ans, frames = [], {}
        for g in fr:
            dom = np.array([[80, 120], [1370, 120], [1370, 900], [80, 900]], float); frames[str(g)] = dict(domain=dom.tolist())
            for i, P in enumerate(R1.ridges(V[g], dom)):
                if rng.random() < .7: ans.append(dict(id=f"{g}_{i}", frame=g, polyline=np.round(smooth(P), 1).tolist(), label=str(rng.choice(["lash", "lash", "shadow", "undetermined"])), confidence=.5))
        json.dump(dict(model="PLACEHOLDER (random labels on ridge lines)", model_sha256=None, coords="picture px", trained_frames=[], frames=frames, answers=ans), open(ROOT + "_work/pilot_answers.json", "w")); print(len(ans), "lines in", len(fr), "frames")
