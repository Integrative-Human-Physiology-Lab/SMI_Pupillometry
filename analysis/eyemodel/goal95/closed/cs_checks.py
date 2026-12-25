"""Are the strands lashes or a texture made of strands? CPU. usage: cs_checks.py TAG [TAG_B x0,x1]  -> counts / mm, length, turn, width, duplicates; agreement of two fits (B = other half of the frames) with a shifted null"""
import sys, json, numpy as np
from scipy.interpolate import BSpline
O = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/closed/"; NC, NS = 7, 20
kn = np.r_[[0] * 4, np.linspace(0, 1, NC - 2)[1:-1], [1] * 4]; u = np.linspace(0, 1, 41); u[-1] -= 1e-9; B = np.stack([BSpline(kn, np.eye(NC)[i], 3)(u) for i in range(NC)], 1); MM = 68.0
def strands(tag):
    z = np.load(O + f"str_{tag}.npz"); d = np.load(O + f"strands3d_{tag}.npz"); out = []
    for nm, nl in (("up", "upper"), ("lo", "lower")):
        q = B @ z[nm + "_c"]; X = d[nl + "_pts_eye_mm"]; a = d[nl + "_absorb"]; w = d[nl + "_width_sigma_mm"] * MM; rad = d[nl + "_radiance"]; con = a * w / np.sqrt(w ** 2 + 1.12)
        for k in range(len(q)):
            seg = np.diff(X[k], axis=0); L = np.linalg.norm(seg, axis=1); t = seg / np.maximum(L, 1e-6)[:, None]; turn = np.degrees(np.arccos(np.clip((t[1:] * t[:-1]).sum(1), -1, 1)).sum())
            vis = con[k] > 0.1; out.append(dict(layer=nl, q=q[k], len_mm=L.sum(), vis_mm=L[vis].sum(), turn=turn, sig=np.median(w[k]), con=con[k].max(), root_vis=bool(vis[:4].mean() > .5), dark=bool(z[nm + "_lr0"][k].mean() < -4.5) if nm + "_lr0" in z else True))
    return out
def dist(a, b): D = np.linalg.norm(a[:, None] - b[None], axis=2); return D.min(1)
def match(A, C, sh=0, tol=2.5):
    n = 0
    for s in A:
        ok = False
        for t in C:
            if t["layer"] != s["layer"] or t["dark"] != s["dark"]: continue
            q = t["q"] + np.array([sh, 0.0])
            if np.hypot(*(q.mean(0) - s["q"].mean(0))) > 80: continue
            d = dist(s["q"], q)
            if np.mean(d < tol) > 0.7: ok = True; break
        n += ok
    return n / max(1, len(A))
A = strands(sys.argv[1]); r = {}
for ly in ("upper", "lower"):
    for dk in (True, False):
        S = [s for s in A if s["layer"] == ly and s["dark"] == dk]
        if not S: continue
        g = lambda k: np.percentile([s[k] for s in S], [10, 50, 90]).round(2).tolist(); dup = 0
        for i, s in enumerate(S): dup += any(np.mean(dist(s["q"], t["q"]) < 1.5) > 0.7 for t in S[:i])
        r[f"{ly}_{'dark' if dk else 'lit'}"] = dict(n=len(S), duplicates=dup, visible_ge_1mm=int(sum(s["vis_mm"] > 1 for s in S)), len_mm=g("len_mm"), visible_mm=g("vis_mm"), turn_deg=g("turn"), sigma_px=g("sig"), contrast=g("con"), root_visible=float(np.mean([s["root_vis"] for s in S])))
if len(sys.argv) > 2:
    C = strands(sys.argv[2]); A2 = [s for s in A if s["vis_mm"] > .5]; C2 = [s for s in C if s["vis_mm"] > .5]; r["agreement"] = dict(A_in_B=match(A2, C2), B_in_A=match(C2, A2), null_shift=[match(A2, C2, sh) for sh in (-30, -20, 20, 30)])
print(json.dumps(r, indent=1)); json.dump(r, open(O + f"checks_{sys.argv[1]}.json", "w"), indent=1)
