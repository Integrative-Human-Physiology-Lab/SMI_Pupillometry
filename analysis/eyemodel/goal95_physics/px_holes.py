"""HOLES IN THE CLUMP = BRIGHT PATCHES IN THE SHADOW (Valentin's ideas #73/#74: 'hole in the lashes in one frame is hole in the shadow in another').
Clump = one smooth surface fixed to the lid, height above the eye h = 1.4 + s1 d + s2 d^2 + s3 x (d = mm from the lid margin side, x = mm along the lid; clipped 0.3-9). For a shadow pixel in
frame b: eye point -> ray to the light -> clump surface at lid pose b -> same material point at lid pose a -> camera -> darkness of the lash band in frame a. Score = correlation of the two
darkness patterns (band-passed 2-22 px) over the shadow box; a mapped point outside the lash band is not allowed (>= 75 % must be inside, so the shadow is never compared with itself).
modes: pose   lid pose per frame, reachable pitch, which lights can be brought onto the camera direction
       pairs  matrix a x b (idea #74): select light/height/pitch difference on some clips, score on the others
       holes  a = b: light and height fitted on moments, scored on the held-out ones; nulls with the same search"""
import warnings; warnings.filterwarnings("ignore")
import sys, json, cv2, time
from px_common import *
from px_partly import T as TM, dcurve, PHY, dirv
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
TR = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/phone_map/tracks.json")); A = np.load(DAT + "closing.npy", mmap_mode="r"); G = np.load(DAT + "closing_g.npy").tolist()
USE = dict(b=(49998, 50016), b2=(50036, 50049), d=(42613, 42619), e=(42951, 42957)); TG = dict(b=TM[50009], b2=TM[50041], d=TM[42616], e=TM[42955]); FR = [(m, f) for m, (a, b) in USE.items() for f in range(a, b + 1) if f in G and str(f) in TR[m]]; MOM = dict(b=(50007, 50011), b2=(50039, 50043), d=(42614, 42618), e=(42953, 42957)); im2 = lambda m, f, l: np.array(TR[m][str(f)][l]) - [235, 0]
def dark(im):
    L = (-np.log(np.clip((np.minimum(im, 235) - 14) / 241, .01, 1)) / .45).astype(np.float32); hot = (im - cv2.medianBlur(im.astype(np.uint8), 9)) > 18; m = cv2.dilate(hot.astype(np.uint8), np.ones((5, 5))) > 0; L[m] = cv2.medianBlur(L, 5)[m]; return cv2.GaussianBlur(L, (0, 0), 2.) - cv2.GaussianBlur(L, (0, 0), 22.)
def shell(p, h, Tg): d = rays(p[:, 0], p[:, 1]); o = CAM.pos - Tg; b = d @ o; return CAM.pos + (-b - np.sqrt(np.maximum(b * b - o @ o + (SCL_R + h) ** 2, 0)))[:, None] * d
def lidpose():
    """rotation about the globe centre, frame 50009 -> frame, from the tracked lashes taken at 3 mm height"""
    R = {}; ls = ["K1", "K2", "N4", "N5"]; X = {l: shell(im2("b", 50009, l), 3., TG["b"]) - TG["b"] for l in ls}
    for m, f in FR:
        def g(q):
            M = Ro.from_rotvec(q).as_matrix().T; e = [((proj(X["K1"][-1:] @ M + TG[m])) - im2(m, f, "K1")[-1]).ravel()]
            for l in ls: t = im2(m, f, l); t = np.r_[t[:1] - unit(t[2] - t[0]) * 90, t, t[-1:] + unit(t[-1] - t[-3]) * 90]; e.append(dcurve(proj(X[l] @ M + TG[m]), t) / 4)
            return np.concatenate(e + [q * 10])
        o = least_squares(g, np.zeros(3), x_scale=.1); R[f] = (o.x, float(np.sqrt((g(o.x)[:2] ** 2).mean())))
    return R
gx, gy = np.meshgrid(np.arange(-105, 46, 4.), np.arange(28, 126, 4.)); BOX = np.stack([gx.ravel(), gy.ravel()], 1); tipof = lambda m, f: im2(m, f, "K1")[-1]
XR = None
def frame0():                                                   # lid-fixed coordinates at 50009: x along the lid (nasal +), d down from the margin; origin = lid margin above K1
    global XR; o = unit((shell(np.array([im2("b", 50009, "K1")[0] - [0, 45.]]), 1.4, TG["b"]) - TG["b"])[0]); q = unit((shell(np.array([tipof("b", 50009)]), 1.4, TG["b"]) - TG["b"])[0]); dn = unit(q - (q @ o) * o); XR = (o, np.cross(dn, o), dn); XR = XR if XR[1][0] * CAM.rt[0] > 0 else (o, -XR[1], dn)
def hmap(U, s): u = unit(U); x, d = 12 * np.arcsin(np.clip(u @ XR[1], -1, 1)), 12 * np.arcsin(np.clip(u @ XR[2], -1, 1)); return np.clip(1.4 + s[0] * d + s[1] * d * d + s[2] * x, .3, 9.)
def material(m, f, Rb, L, s, P):
    """shadow pixels P (picture px) of frame (m, f), lid pose Rb -> clump points in the lid frame (50009)"""
    S = shell(P, 0., TG[m]) - TG[m]; e = unit(L - TG[m] - S); b = (S * e).sum(-1); h = np.full(len(P), 3.); Mb = Ro.from_rotvec(Rb).as_matrix()
    for _ in range(12): t = -b + np.sqrt(np.maximum(b * b - SCL_R ** 2 + (SCL_R + h) ** 2, 0)); Y = (S + t[:, None] * e) @ Mb; h = .5 * h + .5 * hmap(Y, s)
    return Y, np.abs(np.linalg.norm(Y, axis=1) - SCL_R - hmap(Y, s)) < .15
def view(m, f, Ra, Y): q = proj(Y @ Ro.from_rotvec(Ra).as_matrix().T + TG[m]); r = q - tipof(m, f); return q, (r[:, 0] > -60) & (r[:, 0] < 330) & (r[:, 1] > -75) & (r[:, 1] < .55 * r[:, 0] + 5)
def samp(D, q): return np.concatenate([cv2.remap(D, k[:, 0].astype(np.float32), k[:, 1].astype(np.float32), 1).ravel() for k in np.array_split(q, len(q) // 30000 + 1)])
def ncc(a, b, ok): a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))
HS = [(a, b, c) for a in (0., .4, .8, 1.3, 2.) for b in (-.15, 0., .2) for c in (-.3, 0., .3)]; LG = {**PHY, **{f"az{a}_el{e}": dirv(a, e, 60.) for a in range(-20, 81, 10) for e in range(-20, 71, 10)}}
def dirs(): 
    c = (shell(np.array([tipof("b", 50009)]), 3., TG["b"]))[0]; ang = lambda L: (lambda d: (np.degrees(np.arctan2(-d[0], -d[2])), np.degrees(np.arcsin(d[1]))))(unit(L - c)); return c, ang
if __name__ == "__main__":
    mode = sys.argv[1]; P_ = lidpose(); frame0(); t0 = time.time()
    if mode == "pose":
        c, ang = dirs(); ca = ang(CAM.pos); print("clump point", c.round(2), "camera seen from it az %.1f el %.1f" % ca)
        for m in USE: q = np.degrees(np.array([P_[f][0] for mm, f in FR if mm == m])); print(m, "pitch (about x) %.1f .. %.1f deg, yaw %.1f..%.1f, roll %.1f..%.1f, tip misfit px %.1f" % (q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max(), q[:, 2].min(), q[:, 2].max(), np.mean([P_[f][1] for mm, f in FR if mm == m])))
        q = np.degrees([P_[f][0][0] for _, f in FR]); rng_ = q.max() - q.min(); print("reachable pitch difference b->a: +-%.1f deg" % rng_)
        cd = unit(CAM.pos - c)
        for n, L in PHY.items():
            l = unit(L - c); th = np.radians(np.arange(-90, 90.5, .5)); r = [np.degrees(np.arccos(np.clip(Ro.from_rotvec([x, 0, 0]).as_matrix() @ l @ cd, -1, 1))) for x in th]; j = int(np.argmin(r)); inr = np.abs(np.degrees(th)) <= rng_; print("  %-13s az %.0f el %.0f: pitch needed %.1f deg, angle that no pitch can remove %.0f deg%s; a 2 mm height difference shifts the pattern %.1f mm" % (n, *ang(L), np.degrees(th[j]), r[j], "" if inr[j] else " (outside reach)", 2 * np.tan(np.radians(min(r[j], 89)))))
        json.dump({str(f): np.degrees(v[0]).round(2).tolist() for f, v in P_.items()}, open(OUT + "lid_pose_closing.json", "w")); sys.exit()
    if mode == "holes":
        I = {m: np.asarray(A[[G.index(f) for f in range(a, b + 1) if f in G]]).astype(np.float32).mean(0) for m, (a, b) in MOM.items()}; D = {m: dark(v) for m, v in I.items()}; F0 = {m: (a + b) // 2 for m, (a, b) in MOM.items()}; MS = list(MOM); SH = {m: samp(D[m], BOX + tipof(m, F0[m])) for m in MS}
        print("likeness between moments: shadow boxes", {f"{a}-{b}": round(ncc(SH[a], SH[b], np.ones(len(BOX), bool)), 2) for i, a in enumerate(MS) for b in MS[i + 1:]})
        B2 = np.stack(np.meshgrid(np.arange(-50, 200, 5.), np.arange(-70, 0, 5.)), -1).reshape(-1, 2); print("   lash bands", {f"{a}-{b}": round(ncc(samp(D[a], B2 + tipof(a, F0[a])), samp(D[b], B2 + tipof(b, F0[b])), np.ones(len(B2), bool)), 2) for i, a in enumerate(MS) for b in MS[i + 1:]})
        rs = lambda v, k: {"real": v, "mirror": v.reshape(gx.shape)[:, ::-1].ravel(), "updown": v.reshape(gx.shape)[::-1].ravel(), "rot180": v[::-1]}[k]; SHIFT = [(x, y) for x in (-120, -90, -60, 60, 90, 120, 150, 180) for y in (0,)]; VAR = ["real", "mirror", "updown", "rot180"] + [f"shift{x}" for x, _ in SHIFT] + [f"swap{k}" for k in (1, 2, 3)]; keys, S_ = [], []
        for n, L in LG.items():
            for s in HS:
                row = np.full((len(MS), len(VAR)), np.nan)
                for i, m in enumerate(MS):
                    f = F0[m]; Y, ok = material(m, f, P_[f][0], L, s, BOX + tipof(m, f)); q, inb = view(m, f, P_[f][0], Y); ok = ok & inb
                    if ok.mean() < .75: continue
                    v = samp(D[m], q)
                    for k in range(4): row[i, k] = ncc(v, rs(SH[m], VAR[k]), ok)
                    for k, (x, y) in enumerate(SHIFT): row[i, 4 + k] = ncc(samp(D[m], q + [x, y + .35 * x]), SH[m], ok)
                    for k in (1, 2, 3): row[i, 4 + len(SHIFT) + k - 1] = ncc(v, SH[MS[(i + k) % 4]], ok)
                if np.isfinite(row).all(): keys.append((n, s)); S_.append(row)
        S_ = np.array(S_); np.savez(DAT + "holes.npz", S=S_, keys=np.array([f"{k[0]}|{k[1]}" for k in keys]), var=VAR); print("admissible light x height combinations", len(keys), "of", len(LG) * len(HS), "%.0fs" % (time.time() - t0)); print("lights admissible:", sorted({k[0] for k in keys}))
        SPL = [([0, 1], [2, 3]), ([2, 3], [0, 1])]
        def ev(k): return [(lambda j: (S_[j, tr, k].mean(), S_[j, te, k].mean(), keys[j]))(int(np.argmax(S_[:, tr, k].mean(1)))) for tr, te in SPL], (lambda j: (S_[j, :, k].mean(), keys[j]))(int(np.argmax(S_[:, :, k].mean(1))))
        res = {}
        for k, v in enumerate(VAR): a, b = ev(k); res[v] = (float(np.mean([x[1] for x in a])), float(b[0])); print("  %-9s held-out r %.3f (fit %.3f) | all four, best fit %.3f %s" % (v, res[v][0], np.mean([x[0] for x in a]), b[0], b[1]), [str(x[2]) for x in a] if k < 2 else "")
        nu = [v for v in VAR if v != "real" and not v.startswith("swap")]; print("real vs %d nulls: held-out p %.2f, best fit p %.2f" % (len(nu), (1 + sum(res[v][0] >= res["real"][0] for v in nu)) / (1 + len(nu)), (1 + sum(res[v][1] >= res["real"][1] for v in nu)) / (1 + len(nu)))); print("physical lights, best height, mean over four:", {n: (lambda q: None if not q else (round(max(q)[0], 3), max(q)[1]))([(float(S_[j, :, 0].mean()), keys[j][1]) for j in range(len(keys)) if keys[j][0] == n]) for n in PHY}); json.dump({v: res[v] for v in res}, open(OUT + "holes_test.json", "w"))
        with open(OUT + "holes_predicted_top.json", "w") as fo: o = np.argsort(-S_[:, :, 0].mean(1))[:20]; json.dump([dict(light=keys[j][0], height=keys[j][1], r=S_[j, :, 0].round(3).tolist()) for j in o], fo, indent=1)
    if mode == "pairs":
        D = {f: dark(np.asarray(A[G.index(f)]).astype(np.float32)) for _, f in FR}; ALL = [(m, f) for m, f in FR if (f % 2 == 0 or m in "de")]; HP = [(0., 0., 0.), (.8, 0., 0.), (1.6, 0., 0.)]; LP = {k: v for k, v in LG.items()}; n = len(ALL); M = np.full((len(LP), len(HP), 3, n, n), np.nan, np.float32); Pi = np.degrees([P_[f][0][0] for _, f in ALL]); print("frames", n, "pitch", Pi.min().round(1), Pi.max().round(1))
        W = {f: [samp(D[f], BOX + tipof(m, f))] for m, f in ALL}
        for f in W: v = W[f][0]; W[f] = [v, v.reshape(gx.shape)[:, ::-1].ravel()]
        for i, (nm, L) in enumerate(LP.items()):
            for j, s in enumerate(HP):
                for b, (mb, fb) in enumerate(ALL):
                    Y, ok = material(mb, fb, P_[fb][0], L, s, BOX + tipof(mb, fb))
                    for a, (ma, fa) in enumerate(ALL):
                        q, inb = view(ma, fa, P_[fa][0], Y); o = ok & inb
                        if o.mean() < .75: continue
                        v = samp(D[fa], q); M[i, j, 0, a, b] = ncc(v, W[fb][0], o); M[i, j, 1, a, b] = ncc(v, W[fb][1], o); M[i, j, 2, a, b] = ncc(samp(D[fa], q + [90, 32]), W[fb][0], o)
        np.savez(DAT + "holes_pairs.npz", M=M, lights=list(LP), hp=HP, frames=[f for _, f in ALL], mom=[m for m, _ in ALL], pitch=Pi); print("%.0fs" % (time.time() - t0)); mo = np.array([0 if m in ("b", "b2") else 1 for m, _ in ALL]); dP = Pi[:, None] - Pi[None]; bins = np.arange(-12, 13, 4.)
        for k, kn in enumerate(["real", "mirrored", "hole map shifted 90 px"]):
            out = []
            for t in (0, 1):
                tr, te = np.ix_(np.ones(n, bool), mo == t), np.ix_(np.ones(n, bool), mo != t); best = (-9,)
                for i in range(len(LP)):
                    for j in range(len(HP)):
                        for lo in bins[:-1]:
                            w = (dP >= lo) & (dP < lo + 4); x = M[i, j, k][tr][w[tr]]; y = M[i, j, k][te][w[te]]
                            if len(x) >= 8 and np.isfinite(x).mean() > .7 and len(y) >= 8 and np.isfinite(y).mean() > .7: best = max(best, (float(np.nanmean(x)), float(np.nanmean(y)), list(LP)[i], HP[j], lo + 2))
                out.append(best)
            print(kn, "selected -> held-out clip:", [(tuple(np.round(b[:2], 3)), b[2:]) for b in out if len(b) > 1])
