"""Round 0b, second look (descriptive): items regenerated from their seed (_work/re0b.pkl), so the planted dimming alone = untouched - final clip.
snr = matched filter: the planted pattern projected on itself / the spread of the same projection at 200 places nearby in the untouched frame."""
import json, pickle, collections, numpy as np
from rt_common import *
import rt_plant as P, rt_frames as FR
def snr(im, G, L, rng):
    t = im.astype(np.float32) - G.astype(np.float32); m = 40; x0, y0 = np.maximum(L.min(0).astype(int) - m, 0); x1, y1 = np.minimum(L.max(0).astype(int) + m, (W, H)); t = t[y0:y1, x0:x1]; hp = lambda q: q - cv2.GaussianBlur(q, (0, 0), 20); t = hp(t); b = hp(im.astype(np.float32)); h, w = t.shape; z = []
    for _ in range(200):
        x, y = x0 + rng.integers(-120, 121), y0 + rng.integers(-90, 91)
        if x >= 0 and y >= 0 and x + w <= W and y + h <= H: z.append(float((t * b[y:y + h, x:x + w]).sum()))
    return float((t * t).sum() / max(1.4826 * np.median(np.abs(np.array(z) - np.median(z))), 1e-6)) if len(z) > 30 else np.nan
def along(d, L): q = resample(L, 2.0).astype(int); return float(np.median(d[q[:, 1].clip(0, H - 1), q[:, 0].clip(0, W - 1)]))
if __name__ == "__main__":
    V = P.data()["V"]; M = P.data()["M"]; A = {r["uid"]: r for r in json.load(open(ROOT + "_work/diag0b.json"))}; rng = np.random.default_rng(1); out = []; E = {}
    for u, x in pickle.load(open(ROOT + "_work/re0b.pkl", "rb")):
        g, a, L = x["meta"]["frame"], x["a"], x["tr"][x["a"]]; im = V[g]; r = dict(A[u]); r["dim"] = along(im.astype(np.float32) - x["F"][a].astype(np.float32), L); r["level"] = along(im.astype(np.float32), L)
        r["snr"] = snr(im, x["F"][a], L, rng) if x["cls"] in ("lash", "shadow", "surface", "near") else np.nan
        if g not in E: E[g] = P.eye_motion([V[g + d] for d in range(-FR.HALF, FR.HALF + 1)], FR.HALF, M[g]) if x["meta"]["state"] != "closed" else {}
        c = np.array([x["tr"][i].mean(0) for i in x["ids"]]); r["travel"] = float(np.linalg.norm(c[:, None] - c[None], axis=2).max()); e = [E[g].get(i - a + FR.HALF) for i in x["ids"]]
        k = [j for j, v in enumerate(e) if v is not None]; q = c[k] - np.array([e[j] for j in k]) if len(k) > 1 else None; r["vs_eye"] = float(np.linalg.norm(q[:, None] - q[None], axis=2).max()) if q is not None else np.nan; out.append(r)
    json.dump(out, open(ROOT + "_work/diag0b_vis.json", "w")); T = ("lash", "shadow", "surface", "nothing"); f = lambda q, k: sum(r["a"].get(k, 0) for r in q)
    for c in ("lash", "shadow", "surface"):
        for kd in sorted({r["kind"] for r in out if r["cls"] == c}):
            q = [r for r in out if r["cls"] == c and r["kind"] == kd]; print("\n" + c.upper(), kd, len(q))
            for nm in ("dim", "level", "snr", "travel", "vs_eye"): print("  ", nm, np.round(np.nanpercentile([r[nm] for r in q], [0, 10, 25, 50, 75, 90, 100]), 1))
            for nm, B in (("dim", (0, 4, 7, 11, 99)), ("snr", (0, 2, 4, 8, 1e9)), ("travel", (0, 5, 15, 40, 1e9)), ("vs_eye", (0, 5, 15, 40, 1e9))):
                for lo, hi in zip(B, B[1:]):
                    z = [r for r in q if lo <= r[nm] < hi]
                    if z: print(f"   {nm} {lo}-{hi}: items {len(z)}", {k: f(z, k) for k in T})
