"""After round 0b was analysed: why did the shadow and surface gates fail? Descriptive, read-only; changes no result and no gate.
For every item: planted dimming itself (final minus untouched clip), texture noise around it, and the raters' answers."""
import csv, json, collections, numpy as np
from rt_common import *
import rt_plant as P
def main():
    K = json.load(open(KEYDIR + "round0b/key.json")); I = K["items"]; ans = collections.defaultdict(list)
    A = {r: {q["item"]: q for q in csv.DictReader(open(f"D:/rk0b/{r}/answers.csv", encoding="utf-8-sig"))} for r in sorted({v["rater"] for v in K["views"]})}
    for v in K["views"]:
        if not v["repeat"]: ans[v["uid"]].append(A[v["rater"]][v["item"]])
    V = P.data()["V"]; rows = []
    for u, i in I.items():
        im = V[i["frame"]]; L = np.array(i["line"], float); g = cv2.GaussianBlur(im.astype(np.float32), (0, 0), max(1., (i["sigma"] or 1) / 2)); s = i["sigma"] or 3; off = max(9, 2.4 * s)
        rng = np.random.default_rng(0); t = tang(L).mean(0); n = np.array([-t[1], t[0]]); z = []                              # the same line measured at 60 places nearby, untouched frame
        for _ in range(60):
            Q = L + n * rng.uniform(-90, 90) + t * rng.uniform(-60, 60)
            if Q.min() > 30 and Q[:, 0].max() < W - 30 and Q[:, 1].max() < H - 30: z.append(line_contrast(im, Q, off))
        rows.append(dict(uid=u, cls=i["cls"], kind=i["kind"], on=i.get("on"), state=i["state"], con=i["contrast"], depth=i["depth"], sigma=i["sigma"], noise=float(1.4826 * np.median(np.abs(np.array(z) - np.median(z)))) if len(z) > 10 else np.nan, nb=i["neighbours"], a=collections.Counter(q["identity"] for q in ans[u]), n=len(ans[u])))
    return rows
if __name__ == "__main__":
    D = main(); f = lambda q, k: sum(r["a"][k] for r in q); T = ("lash", "shadow", "surface", "nothing", "cannot_tell")
    def show(name, q): print(f"{name:34s} items {len(q):3d}", " ".join(f"{k} {f(q, k):3d}" for k in T)) if q else None
    for c in ("lash", "shadow", "surface", "nothing", "near"):
        q = [r for r in D if r["cls"] == c]; show(c.upper(), q); print("   contrast", np.round(np.percentile([r["con"] for r in q], [10, 50, 90]), 1), "noise", np.round(np.nanpercentile([r["noise"] for r in q], [10, 50, 90]), 1), "contrast/noise", np.round(np.nanpercentile([r["con"] / r["noise"] for r in q], [10, 50, 90]), 1), "sigma", np.round(np.percentile([r["sigma"] for r in q], [10, 50, 90]), 1))
        if c in ("lash", "shadow", "surface"):
            for a, b in ((0, 4), (4, 6), (6, 10), (10, 99)): show(f"   contrast {a}-{b}", [r for r in q if a <= r["con"] < b])
            for a, b in ((0, 1), (1, 2), (2, 3), (3, 99)): show(f"   contrast/noise {a}-{b}", [r for r in q if a <= r["con"] / r["noise"] < b])
            for a, b in ((0, 3.5), (3.5, 5), (5, 8), (8, 99)): show(f"   sigma {a}-{b}", [r for r in q if a <= r["sigma"] < b])
            for k in sorted({(r["kind"], str(r["on"])) for r in q}): show(f"   {k}", [r for r in q if (r["kind"], str(r["on"])) == k])
    json.dump(D, open(ROOT + "_work/diag0b.json", "w"))
