"""Decision rule of PREREG section 9 l, applied once. usage: rt_streaks_analyse.py [answers dir]"""
import sys, csv, json, numpy as np
from math import comb
from rt_common import *
import rt_stats as S
ID = ["lash", "shadow", "surface", "nothing", "cannot_tell"]
def upper(k, n, c=.95):
    lo, hi = k / n, 1.0
    for _ in range(50):
        p = (lo + hi) / 2; lo, hi = (p, hi) if sum(comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k + 1)) > 1 - c else (lo, p)
    return round(hi, 3)
def main(adir=None):
    K = json.load(open(KEYDIR + "streaks1/key.json")); I = K["items"]; rs = sorted({v["rater"] for v in K["views"]}); a, mot, miss = {}, {}, 0; rep = []
    A = {r: {q["item"].strip(): q for q in csv.DictReader(open(f"{adir or K['kit']}/{r}/answers.csv", encoding="utf-8-sig"))} for r in rs}; first = {}
    for v in sorted(K["views"], key=lambda v: v["repeat"]):
        q = A[v["rater"]].get(v["item"], {}); x = (q.get("identity") or "").strip().lower()
        if x not in ID: miss += 1; continue
        if v["repeat"]: rep.append(x == first.get((v["rater"], v["uid"]))); continue
        first[v["rater"], v["uid"]] = x; a.setdefault(v["uid"], []).append(x); mot.setdefault(v["uid"], []).append((q.get("motion") or "").strip().lower())
    if miss: raise SystemExit(f"not complete, no look taken: {miss} answers missing or unreadable")
    T = 8; n = {u: {t: x.count(t) for t in ID} for u, x in a.items()}; pl = lambda c: [u for u, i in I.items() if i["cls"] == c]; hit = lambda c, t: sum(n[u][t] >= T for u in pl(c)); N = {c: len(pl(c)) for c in ("lash", "shadow", "surface", "nothing")}
    X = np.full((len(rs), len(I)), np.nan)
    for (r, u), x in first.items(): X[rs.index(r), sorted(I).index(u)] = ID.index(x)
    al = float(S.alpha_nominal(X)); tab = {c: {t: hit(c, t) for t in ID[:4]} | {"undecided": N[c] - sum(hit(c, t) for t in ID[:4])} for c in N}
    valid = al >= .40 and hit("shadow", "shadow") >= 8 and hit("surface", "surface") >= 5 and hit("nothing", "nothing") >= 3; fs, fl = hit("lash", "shadow"), hit("shadow", "lash"); uf, ul = upper(fs, N["lash"]), upper(fl, N["shadow"]); out = {}
    for u in pl("real"):
        c = max(ID, key=lambda t: n[u][t])
        if not valid: w = "no verdict: the raters failed the planted lines"
        elif n[u][c] < T or c == "cannot_tell": w = "undecided"
        elif c == "shadow": w = "a cast shadow, not a lash" if uf <= .20 else "looks like a shadow to the raters, but a lash is NOT excluded"
        elif c == "lash": w = "a lash, not a shadow" if ul <= .30 else "looks like a lash to the raters, but a shadow is NOT excluded"
        else: w = {"surface": "a line of the eye, neither lash nor shadow", "nothing": "the raters see no line"}[c]
        out[I[u]["kind"]] = dict(verdict=w, votes=n[u], motion={m: mot[u].count(m) for m in set(mot[u])}, frame=I[u]["frame"], cn=I[u]["cn"], lid_vs_eye=I[u]["lid_vs_eye"])
    R = dict(round="streaks1", raters=f"{len(rs)} independent AI raters", valid=bool(valid), alpha=round(al, 3), repeats_same_answer=round(float(np.mean(rep)), 3), planted_items_by_verdict=tab, false_shadow_rate=dict(lashes_called_shadow=fs, of=N["lash"], upper95=uf), false_lash_rate=dict(shadows_called_lash=fl, of=N["shadow"], upper95=ul), streaks=out, not_testable=[o for o in K["offered"] if o.get("refused")])
    json.dump(R, open(adir + "/RESULTS.json" if adir else (os.makedirs(ROOT + "streaks1", exist_ok=True) or ROOT + "streaks1/RESULTS.json"), "w"), indent=1); return R
if __name__ == "__main__": print(json.dumps(main(sys.argv[1] if len(sys.argv) > 1 else None), indent=1))
