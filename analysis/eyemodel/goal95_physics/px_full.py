"""WHOLE SHADING AS DATA (Valentin's idea: 'in general use the shadows'). One inverse problem for all moments of the closing clips.
  log darkness of eye pixel p in moment m  =  albedo(p) [fixed to the eye, free per pixel]  +  smooth field_m(p) [36 cosines, half period >= 65 px: broad light, lid shadow, gain]  +  a * S_m(p; light, size, height)
  S = shadow of ALL lashes the camera sees in m: their darkness map, lifted to a height surface over the lid (3 numbers), projected along the light onto the eye. A caster that the camera does not see cannot exist.
  albedo and smooth fields are projected out of data AND predictions (so nothing is filtered away unmodelled); a >= 0 is common to all moments; score = explained share as correlation r.
Prior art used: intrinsic images from sequences (Weiss 2001: static reflectance, moving illumination), coplanar shadowgram geometry (shadow = second view, light + shape recovered together), shadow mapping (camera map -> light view).
modes: moments | dict (all predictions) | synth (known truth: other surface bumps, off-grid light, real texture as noise) | real"""
import warnings; warnings.filterwarnings("ignore")
import sys, json, time; import px_holes as HO; from px_holes import *
KEY = {50009: "b", 50041: "b2", 42616: "d", 42955: "e"}; CLIP = {50009: (49998, 50018), 50041: (50035, 50049), 42616: (42610, 42650), 42955: (42943, 43002)}; ST = 8; BX = np.arange(930, 1331, ST); BY = np.arange(480, 851, ST); PX = np.stack([q.ravel() for q in np.meshgrid(BX, BY)], 1).astype(float)
def moments():
    """still groups: frames of a clip whose lid is within 8 px, registered to < 3 px and averaged; lid pose from the shift of the key frame's lashes"""
    out = []
    for g0, m in KEY.items():
        tp = im2(m, g0, "K1")[-1]; bx = (int(tp[0]) - 60, int(tp[1]) - 80, 260, 90); F = lambda g: np.asarray(A[G.index(g)]).astype(np.float32); D = {g0: np.zeros(2)}; T0 = cv2.GaussianBlur(F(g0), (0, 0), 1.5)
        for d in (-1, 1):
            g, cur, tpl = g0, np.zeros(2), T0[bx[1]:bx[1] + bx[3], bx[0]:bx[0] + bx[2]]
            while CLIP[g0][0] <= g + d <= CLIP[g0][1] and g + d in G:
                g += d; f = cv2.GaussianBlur(F(g), (0, 0), 1.5); x0, y0 = int(max(bx[0] + cur[0] - 14, 0)), int(max(bx[1] + cur[1] - 40, 0)); r = cv2.matchTemplate(f[y0:y0 + bx[3] + 80, x0:x0 + bx[2] + 28], tpl, cv2.TM_CCOEFF_NORMED); _, v, _, q = cv2.minMaxLoc(r); r0 = float(cv2.matchTemplate(f[y0:y0 + bx[3] + 80, x0:x0 + bx[2] + 28], T0[bx[1]:bx[1] + bx[3], bx[0]:bx[0] + bx[2]], cv2.TM_CCOEFF_NORMED).max())
                if v < .75 or r0 < .6: break
                cur = np.array([x0 + q[0] - bx[0], y0 + q[1] - bx[1]], float); D[g] = cur.copy(); yy, xx = int(bx[1] + cur[1]), int(bx[0] + cur[0]); tpl = f[yy:yy + bx[3], xx:xx + bx[2]]
                if tpl.shape != (bx[3], bx[2]): break
        gs = sorted(D); used = set()
        for c in sorted(np.unique([round(D[g][1] / 12) for g in gs])):
            k = [g for g in gs if round(D[g][1] / 12) == c]; md = np.median([D[g] for g in k], 0); k = [g for g in k if np.abs(D[g] - md).max() <= 3]
            if k: out.append(dict(clip=g0, m=m, frames=[int(g) for g in k], shift=md.tolist(), im=np.mean([F(g) for g in k], 0)))
    for o in out:                                             # pose: rotation that carries the 3 mm shell lashes of the key frame onto the shifted key lashes
        m, g0, s = o["m"], o["clip"], np.array(o["shift"]); X = {l: shell(im2("b", 50009, l), 3., TG["b"]) - TG["b"] for l in ("K1", "K2", "N4", "N5")}
        def g(q):
            M = Ro.from_rotvec(q).as_matrix().T; e = [(proj(X["K1"][-1:] @ M + TG[m])[0] - im2(m, g0, "K1")[-1] - s)]
            for l in X: t = im2(m, g0, l) + s; t = np.r_[t[:1] - unit(t[2] - t[0]) * 90, t, t[-1:] + unit(t[-1] - t[-3]) * 90]; e.append(dcurve(proj(X[l] @ M + TG[m]), t) / 4)
            return np.concatenate(e + [q * 10])
        r = least_squares(g, np.zeros(3), x_scale=.1).x; o["pose"] = r.tolist(); o["tip"] = (im2(m, g0, "K1")[-1] + s).tolist()
    return out
class Prob:
    def __init__(s, MO):
        s.MO = MO; s.D = [dark(o["im"]) for o in MO]; s.L = []; s.ok = []
        for o in MO:
            im = o["im"]; L = (-np.log(np.clip((np.minimum(im, 235) - 14) / 241, .01, 1)) / .45).astype(np.float32); hot = cv2.dilate(((im - cv2.medianBlur(im.astype(np.uint8), 9)) > 14).astype(np.uint8) | (im > 200).astype(np.uint8), np.ones((11, 11))) > 0; L = cv2.GaussianBlur(L, (0, 0), 2.5); s.L.append(L); r = PX - np.array(o["tip"]); i = PX.astype(int); s.ok.append((r[:, 1] > 22) & (r[:, 1] > .55 * r[:, 0] + 18) & ~hot[i[:, 1], i[:, 0]] & (im[i[:, 1], i[:, 0]] > 62))
        s.ok = np.array(s.ok); s.ok &= (s.ok.sum(0) >= 3)[None]; u, v = (PX[:, 0] - BX[0]) / np.ptp(BX), (PX[:, 1] - BY[0]) / np.ptp(BY); C = np.stack([np.cos(np.pi * i * u) * np.cos(np.pi * j * v) for i in range(7) for j in range(7) if i + j <= 7], 1); s.Q = [np.linalg.qr(C[k])[0].astype(np.float32) for k in s.ok]; s.obs = np.stack([samp(L, PX) for L in s.L]).astype(np.float32)
    def proj(s, V, n=6):
        """V (..., moments, pixels) -> without smooth fields and eye-fixed albedo"""
        V = np.where(s.ok, V, 0).astype(np.float32); w = np.maximum(s.ok.sum(0), 1)
        for _ in range(n):
            for m, k in enumerate(s.ok): q = V[..., m, :][..., k]; V[..., m, k] = q - (q @ s.Q[m]) @ s.Q[m].T
            V = np.where(s.ok, V - (V.sum(-2) / w)[..., None, :], 0)
        return V
    def shadow(s, L, h, blur=3., bump=None, full=None):
        """predicted lash shadow (log darkness) in every moment; h = 3 numbers of the height surface"""
        out = []
        for o, D in zip(s.MO, s.D):
            P = PX if full is None else full; Y, ok = material2(o, L, h, P, bump); q = proj(Y @ Ro.from_rotvec(o["pose"]).as_matrix().T + TG[o["m"]]); r = q - np.array(o["tip"]); inb = ok & (r[:, 0] > -160) & (r[:, 0] < 330) & (r[:, 1] > -95) & (r[:, 1] < np.minimum(.55 * r[:, 0] + 8, 200)) ; B = s.DB.setdefault((id(D), blur), cv2.GaussianBlur(np.maximum(D, -.2), (0, 0), blur)) if hasattr(s, "DB") else s.__dict__.setdefault("DB", {}).setdefault((id(D), blur), cv2.GaussianBlur(np.maximum(D, -.2), (0, 0), blur)); out.append(np.where(inb, samp(B, q), 0))
        return np.array(out, np.float32)
def material2(o, L, s, P, bump=None):
    Tg = TG[o["m"]]; S = shell(P, 0., Tg) - Tg; e = unit(L - Tg - S); b = (S * e).sum(-1); h = np.full(len(P), 3.); Mb = Ro.from_rotvec(o["pose"]).as_matrix(); hf = lambda Y: np.clip(hmap(Y, s) + (bump(Y) if bump else 0), .2, 10.)
    for _ in range(8): t = -b + np.sqrt(np.maximum(b * b - SCL_R ** 2 + (SCL_R + h) ** 2, 0)); Y = (S + t[:, None] * e) @ Mb; h = .5 * h + .5 * hf(Y)
    return Y, np.abs(np.linalg.norm(Y, axis=1) - SCL_R - hf(Y)) < .25
HG = [(a, b, c) for a in (0., .4, .8, 1.2, 1.7) for b in (-.1, 0., .1) for c in (-.25, 0., .25)]; LGF = {**PHY, **{f"az{a}_el{e}": dirv(a, e, 60.) for a in range(-20, 81, 10) for e in range(-20, 61, 10)}}
def thin(MO):
    out = []
    for o in sorted(MO, key=lambda o: -len(o["frames"])):
        if all(q["clip"] != o["clip"] or abs(q["shift"][1] - o["shift"][1]) >= 18 for q in out): out.append(o)
    return sorted(out, key=lambda o: (o["clip"], o["shift"][1]))
def load(): HO.frame0(); z = np.load(DAT + "full_moments.npz", allow_pickle=True); return Prob(thin(list(z["MO"])))
if __name__ == "__main__":
    mode = sys.argv[1]; t0 = time.time(); HO.frame0()
    if mode == "moments":
        MO = moments(); np.savez(DAT + "full_moments.npz", MO=np.array(MO, object)); p = Prob(MO)
        for o, k in zip(MO, p.ok): print(o["clip"], "frames", len(o["frames"]), o["frames"][0], "-", o["frames"][-1], "lid shift px", np.round(o["shift"]).tolist(), "pitch %.1f" % np.degrees(o["pose"][0]), "eye pixels", int(k.sum()))
        V = p.proj(p.obs); print("rms log: raw %.3f, after albedo + smooth %.3f" % (p.obs[p.ok].std(), V[p.ok].std()))
    if mode == "dict":
        p = load(); keys, V = [], []; f = open(DAT + "full_dict.f16", "wb"); idx = np.where(p.ok.ravel())[0]
        for n, L in LGF.items():
            S = np.stack([p.shadow(L, h) for h in HG]); W_ = p.proj(S).reshape(len(HG), -1)[:, idx]; nr = np.linalg.norm(W_, axis=1); raw = np.linalg.norm(S.reshape(len(HG), -1)[:, idx], axis=1); f.write((W_ / np.maximum(nr, 1e-6)[:, None] * 100).astype(np.float16).tobytes()); keys += [(n, h, float(a), float(b)) for h, a, b in zip(HG, nr, raw)]
        f.close(); json.dump(dict(keys=keys, n=len(idx)), open(DAT + "full_dict.json", "w")); print(len(keys), "predictions x", len(idx), "pixels, %.0fs" % (time.time() - t0)); q = np.array([[k[2], k[3]] for k in keys]); print("share of the shadow signal left after removing albedo + smooth field, median", np.median(q[:, 0] / np.maximum(q[:, 1], 1e-6)).round(2))
    if mode == "synth":
        import px_streak_search as SS; p = load(); J = json.load(open(DAT + "full_dict.json")); keys = J["keys"]; idx = np.where(p.ok.ravel())[0]; Wd = np.memmap(DAT + "full_dict.f16", np.float16, "r", shape=(len(keys), len(idx))); rg = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 1); R0 = p.proj(p.obs); c0, ang = dirs(); TIPS = {l: unit(shell(im2("b", 50009, l)[-1:], 3., TG["b"]) - TG["b"]) for l in ("K1", "K2", "K3", "N4")}
        def ud(R): Q = R.copy(); [Q[m].__setitem__(k, R[m][k][::-1]) for m in range(len(R)) for x in BX for k in [np.where(p.ok[m] & (PX[:, 0] == x))[0]] if len(k)]; return p.proj(Q)
        BG = dict(negated=-R0, updown=ud(R0)); sR = float(np.sqrt((R0[p.ok] ** 2).mean())); LV = (0., .15, .25, .35, .5, .7, 1.); TR, Y, SG = [], [], []; NT = 24
        base = ["LED_N_near", "LED_N_far", "other_unit_N", "T_mirror"]
        for t in range(NT):
            L = PHY[base[t % 4]] + rg.normal(0, 1.5, 3) if t % 2 == 0 else dirv(rg.uniform(15, 75), rg.uniform(-5, 45), 60.); h = (rg.uniform(.3, 1.6), rg.uniform(-.08, .08), rg.uniform(-.2, .2)); w = rg.normal(size=(12, 3)) * 2 * np.pi / 4 / 1.7; ph = rg.uniform(0, 6.3, 12); bump = lambda Y, w=w, ph=ph: .4 * np.sqrt(2 / 12) * np.cos(Y @ w.T + ph).sum(1); bl = rg.uniform(1.5, 6)
            S = p.shadow(L, h, bl, bump); W_ = p.proj(S); sg = float(np.sqrt((W_[p.ok] ** 2).mean())); TR.append(dict(L=L, h=h, bump=bump, blur=bl, amp=sR / max(sg, 1e-6))); SG.append(W_ / max(sg, 1e-6) * sR)
        T_ = [(t, b, s) for t in range(NT) for b in BG for s in LV]; YY = np.stack([(BG[b] + s * SG[t]).ravel()[idx] for t, b, s in T_], 1).astype(np.float32); YY /= np.linalg.norm(YY, axis=0); R = np.concatenate([Wd[i:i + 200].astype(np.float32) / 100 @ YY for i in range(0, len(keys), 200)]); print("%.0fs" % (time.time() - t0), flush=True)
        null = {b: R[:, [i for i, q in enumerate(T_) if q[1] == b and q[2] == 0][0]].max() for b in BG}; print("rms of the real leftover %.3f log; best r without any planted shadow" % sR, {k: round(float(v), 3) for k, v in null.items()})
        rows = []
        for i, (t, b, s) in enumerate(T_):
            j = int(R[:, i].argmax()); n, h, *_ = keys[j]; a1, a2 = unit(TR[t]["L"] - c0), unit(LGF[n] - c0); he = [float(hmap(u, h)[0] - np.clip(hmap(u, TR[t]["h"]) + TR[t]["bump"](u * 13), .2, 10)[0]) for u in TIPS.values()]; rows.append((s, b == "updown", float(R[j, i]) - null[b], float(np.degrees(np.arccos(np.clip(a1 @ a2, -1, 1)))), float(np.median(np.abs(he))), float(R[j, i])))
        rows = np.array(rows)
        # the raters' contrast / noise of the planted streaks at each level
        CN = {s: [] for s in LV}; yy, xx = np.mgrid[480:851, 930:1331]; FP = np.stack([xx.ravel(), yy.ravel()], 1).astype(float)
        for t in range(0, NT, 3):
            for mi_ in [int(np.argmin([abs(o['clip'] - c) + abs(o['shift'][1]) for o in p.MO])) for c in (50009, 42955)]:
                q = Prob.__new__(Prob); q.MO, q.D = [p.MO[mi_]], [p.D[mi_]]; Sf = q.shadow(TR[t]["L"], TR[t]["h"], TR[t]["blur"], TR[t]["bump"], FP)[0].reshape(xx.shape) * TR[t]["amp"]; o = p.MO[mi_]; r = FP - np.array(o["tip"]); ok = ((r[:, 1] > 40) & (r[:, 1] > .55 * r[:, 0] + 35)).reshape(xx.shape); L = p.L[mi_]; Lb = cv2.GaussianBlur(L, (0, 0), 25); N_ = 2 * Lb - L; pic = np.full((1080, 1451), 120, np.float32); pic[480:851, 930:1331] = np.where(ok, 120 * np.exp(-.45 * Sf / max(np.abs(Sf).max(), 1e-6)), 120); ln = SS.lines(pic.astype(np.uint8), 2)
                for s in LV:
                    N2 = N_.copy(); N2[480:851, 930:1331] += s * Sf; im = np.clip(14 + 241 * np.exp(-.45 * N2), 0, 255).astype(np.uint8)
                    for P, sg in ln: CN[s].append(SS.PM.cn(im, P, max(9, 2.4 * sg), np.random.default_rng(1)))
        print("strength s = planted shadow rms / real leftover rms (both after removing albedo + smooth field); %d truths x 2 backgrounds; truth has 0.4 mm bumps and lights off the grid" % NT); print("  s    c/n of planted streaks (median, 10-90 %)   r above empty   detected   light error deg (median, 80 %)   <15 deg   height error at tips mm (median)   <1 mm")
        out = []
        for s in LV: q = rows[rows[:, 0] == s]; c = np.array(CN[s]); o = dict(s=s, cn=np.percentile(c, [50, 10, 90]).round(2).tolist(), dr=round(float(np.median(q[:, 2])), 3), detected=float((q[:, 2] > .02).mean()), light=np.percentile(q[:, 3], [50, 80]).round(0).tolist(), l15=float((q[:, 3] < 15).mean()), height=round(float(np.median(q[:, 4])), 2), h1=float((q[:, 4] < 1).mean())); out.append(o); print("  %.2f  %s  %.3f  %.0f%%  %s  %.0f%%  %.2f  %.0f%%" % (s, o["cn"], o["dr"], 100 * o["detected"], o["light"], 100 * o["l15"], o["height"], 100 * o["h1"]))
        json.dump(out, open(OUT + "full_synth.json", "w"), indent=1); np.savez(DAT + "full_synth_rows.npz", rows=rows)
