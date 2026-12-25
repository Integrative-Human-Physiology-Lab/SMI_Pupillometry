"""Round 0c, after its one analysis (descriptive): which lashes were called shadow, and what a "shadow" majority is worth on a real line."""
import csv, json, collections, numpy as np
from rt_common import *
K = json.load(open(KEYDIR + "round0c/key.json")); I = K["items"]; A = {r: {q["item"]: q for q in csv.DictReader(open(f"D:/rk0c/{r}/answers.csv", encoding="utf-8-sig"))} for r in sorted({v["rater"] for v in K["views"]})}; a = {}
for v in K["views"]:
    if not v["repeat"]: a.setdefault(v["uid"], []).append(A[v["rater"]][v["item"]])
print("shadow answers per item:"); T = {}
for u, i in sorted(I.items(), key=lambda x: (x[1]["cls"], x[1]["kind"])):
    n = sum(q["identity"] == "shadow" for q in a[u]); T.setdefault((i["cls"], i["kind"]), []).append(n)
    if i["cls"] == "lash": print("  lash", i["kind"], "shadow", n, "/5 motion", dict(collections.Counter(q["motion"] for q in a[u])), "conf", [q["confidence"] for q in a[u]], {k: i[k] for k in ("vs_lid", "vs_eye", "lid_vs_eye", "sigma", "contrast", "cn", "neighbours", "state", "region")})
for k, n in T.items(): print(k, "items", len(n), "shadow votes 0..5:", [n.count(j) for j in range(6)])
L = [i for u, i in I.items() if i["cls"] == "lash"]; s = np.array([sum(q["identity"] == "shadow" for q in a[u]) for u, i in I.items() if i["cls"] == "lash"])
for f in ("vs_lid", "sigma", "contrast", "cn", "neighbours", "lid_vs_eye"): x = np.array([i[f] for i in L], float); r = lambda q: np.argsort(np.argsort(q)); print("rank correlation of shadow votes with", f, round(np.corrcoef(r(x), r(s))[0, 1], 2), "| median wrong", np.median(x[s >= 3]), "right", np.median(x[s < 3]))
